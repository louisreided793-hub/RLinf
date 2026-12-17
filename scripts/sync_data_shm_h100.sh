#!/usr/bin/env bash
# Sync an active LeRobot v3.0 dataset (MP4 + Parquet + meta/ + norm_stats.json) from /vePFS
# into node-local RAM (/dev/shm/gary_h100/data/<name>) across H100 nodes, verify file counts
# and byte sizes, and warm node-local Arrow/Parquet caches.
#
# Modes:
#   1. Local node (default / --local): syncs or cleans on the current host.
#   2. SSH multi-node (--hosts "h100-0 h100-1"): dispatches --local across hosts in parallel.
#   3. Ray multi-node (--ray [--expected-nodes N]): dispatches --local across all alive nodes
#      in the active isolated Ray cluster (works inside H100 containers without inter-node SSH).
#
# Examples:
#   # From workstation across 2 nodes via SSH:
#   bash scripts/rlinf_dagger_patch/sync_data_shm_h100.sh \
#     --hosts "h100-0 h100-1" \
#     --src /vePFS/gary/data/toy_car_all4_stage1_v4_s_order_408_lerobot_v30/pi05_subtask_fine30_v30
#
#   # On each H100 node directly:
#   bash /vePFS/gary/code/RLinf/scripts/sync_data_shm_h100.sh \
#     --local \
#     --src /vePFS/gary/data/toy_car_all4_stage1_v4_s_order_408_lerobot_v30/pi05_subtask_fine30_v30
#
#   # Release /dev/shm/gary_h100/data after runs:
#   bash /vePFS/gary/code/RLinf/scripts/sync_data_shm_h100.sh --clean --hosts "h100-0 h100-1"

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_PATH="${SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")"

SHM_ROOT="${SHM_GARY_ROOT:-/dev/shm/gary_h100}"
SRC=""
NAME=""
HOSTS=""
MODE="local"
EXPECTED_NODES=""
MIN_FREE_GB="${SHM_MIN_FREE_GB:-64}"
DO_PREWARM="1"
DO_CLEAN="0"
PRINT_DST_ONLY="0"
REMOTE_SCRIPT_PATH="${SHM_SYNC_REMOTE_SCRIPT:-/vePFS/gary/code/RLinf/scripts/sync_data_shm_h100.sh}"

usage() {
    cat <<EOF
Usage:
  $(basename "$0") --src <DATASET_DIR> [options]
  $(basename "$0") --clean [--name <SHM_NAME> | --src <DATASET_DIR>] [options]

Options:
  --src <DIR>             Source LeRobot v3.0 dataset directory (e.g. /vePFS/gary/data/.../pi05_subtask_fine30_v30)
  --name <NAME>           Destination folder name under <shm-root>/data/ (default: auto-derived from --src)
  --shm-root <DIR>        Node-local SHM root (default: ${SHM_ROOT})
  --min-free-gb <N>       Minimum free /dev/shm GiB required after copy (default: ${MIN_FREE_GB})
  --local                 Operate on the current node only (default)
  --hosts "<h1 h2 ...>"   Run in parallel across SSH hosts (space- or comma-separated)
  --ray                   Run in parallel across all alive nodes in the active Ray cluster
  --expected-nodes <N>    Verify at least N alive nodes when using --ray
  --no-prewarm            Skip Arrow/Parquet cache warming after copy
  --clean                 Remove <shm-root>/data/<name> (or all of <shm-root>/data/ if no --name/--src)
  --print-dst             Print resolved <shm-root>/data/<name> path and exit 0
  -h, --help              Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --src|--data) SRC="$2"; shift 2 ;;
        --name) NAME="$2"; shift 2 ;;
        --shm-root) SHM_ROOT="$2"; shift 2 ;;
        --min-free-gb) MIN_FREE_GB="$2"; shift 2 ;;
        --local) MODE="local"; shift ;;
        --hosts) HOSTS="$2"; MODE="ssh"; shift 2 ;;
        --ray) MODE="ray"; shift ;;
        --expected-nodes) EXPECTED_NODES="$2"; shift 2 ;;
        --no-prewarm) DO_PREWARM="0"; shift ;;
        --clean) DO_CLEAN="1"; shift ;;
        --print-dst) PRINT_DST_ONLY="1"; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "[sync_data_shm] ERROR: Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

derive_shm_name() {
    local src_clean="${1%/}"
    local leaf parent
    leaf="$(basename "${src_clean}")"
    parent="$(basename "$(dirname "${src_clean}")")"
    if [[ "${leaf}" == pi05_* || "${leaf}" == lerobot* ]] && [[ -n "${parent}" && "${parent}" != "/" && "${parent}" != "." ]]; then
        printf '%s__%s\n' "${parent}" "${leaf}"
    else
        printf '%s\n' "${leaf}"
    fi
}

SHM_DATA_ROOT="${SHM_ROOT}/data"
if [[ -z "${NAME}" && -n "${SRC}" ]]; then
    NAME="$(derive_shm_name "${SRC}")"
fi
DST=""
if [[ -n "${NAME}" ]]; then
    DST="${SHM_DATA_ROOT}/${NAME}"
fi

if [[ "${PRINT_DST_ONLY}" == "1" ]]; then
    if [[ -z "${DST}" ]]; then
        echo "[sync_data_shm] ERROR: --print-dst requires --src or --name" >&2
        exit 2
    fi
    printf '%s\n' "${DST}"
    exit 0
fi

if [[ "${DO_CLEAN}" == "0" && -z "${SRC}" ]]; then
    echo "[sync_data_shm] ERROR: --src <DATASET_DIR> is required (or pass --clean)." >&2
    usage >&2
    exit 2
fi

count_files_and_bytes() {
    local dir="$1"
    local deref="${2:-0}"
    if [[ "${deref}" == "1" ]]; then
        find -L "${dir}" -type f -printf "%s\n" | awk '{n+=1; s+=$1} END {printf "%d %d\n", n+0, s+0}'
    else
        find "${dir}" -type f -printf "%s\n" | awk '{n+=1; s+=$1} END {printf "%d %d\n", n+0, s+0}'
    fi
}

_clean_local() {
    local host_tag
    host_tag="$(hostname)"
    if [[ -n "${DST}" ]]; then
        if [[ -e "${DST}" || -e "${DST}.tmp" ]]; then
            echo "[sync_data_shm][${host_tag}] Removing ${DST} (and any .tmp)..."
            rm -rf "${DST}" "${DST}.tmp"
        else
            echo "[sync_data_shm][${host_tag}] Nothing to clean at ${DST}"
        fi
    else
        if [[ -d "${SHM_DATA_ROOT}" ]]; then
            echo "[sync_data_shm][${host_tag}] Removing entire ${SHM_DATA_ROOT}..."
            rm -rf "${SHM_DATA_ROOT}"
        else
            echo "[sync_data_shm][${host_tag}] Nothing to clean at ${SHM_DATA_ROOT}"
        fi
    fi
    df -h "${SHM_ROOT%/gary_h100}" /dev/shm 2>/dev/null | head -n 2 || true
}

_prewarm_local() {
    local dst_dir="$1"
    local host_tag
    host_tag="$(hostname)"

    if [[ -f "${SCRIPT_DIR}/ray_node_h100.sh" ]]; then
        # shellcheck disable=SC1091
        source "${SCRIPT_DIR}/ray_node_h100.sh" env >/dev/null 2>&1 || true
    fi
    local py_bin
    py_bin="$(command -v python || command -v python3 || true)"
    if [[ -z "${py_bin}" ]]; then
        echo "[sync_data_shm][${host_tag}] WARNING: python not found; skipping Arrow/Parquet prewarm." >&2
        return 0
    fi

    local hf_cache="${HF_DATASETS_CACHE:-${SHM_ROOT}/hf_datasets}"
    mkdir -p "${hf_cache}"
    echo "[sync_data_shm][${host_tag}] Prewarming Arrow/Parquet caches under ${hf_cache} for ${dst_dir}..."
    CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS="cpu" \
        HF_DATASETS_CACHE="${hf_cache}" \
        RLINF_HF_PARQUET_CACHE_DIR="${hf_cache}" \
        nice -n 10 "${py_bin}" - "${dst_dir}" "${hf_cache}" <<'PYWARM'
import json
import os
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq

root = Path(sys.argv[1])
hf_cache = sys.argv[2]
t0 = time.perf_counter()

info_path = root / "meta" / "info.json"
if not info_path.is_file():
    print(f"[sync_data_shm] Prewarm skipped: missing {info_path}", flush=True)
    raise SystemExit(0)

info = json.loads(info_path.read_text(encoding="utf-8"))
features = info.get("features", {})
if "observation.state" in features:
    state_key, action_key = "observation.state", "action"
else:
    state_key, action_key = "state", "actions"

data_files = sorted(str(p) for p in (root / "data").glob("*/*.parquet"))
ep_files = sorted((root / "meta" / "episodes").glob("*/*.parquet"))
for ef in ep_files:
    _ = pq.read_table(ef)
tasks_pq = root / "meta" / "tasks.parquet"
if tasks_pq.is_file():
    _ = pq.read_table(tasks_pq)
norm_json = root / "norm_stats.json"
if norm_json.is_file():
    _ = json.loads(norm_json.read_text(encoding="utf-8"))

n_rows = 0
mode = "pyarrow"
if data_files:
    pq_schema = set(pq.read_schema(data_files[0]).names)
    read_cols = [state_key, action_key, "task_index"]
    if "timestamp" in pq_schema:
        read_cols.append("timestamp")
    elif "frame_index" in pq_schema:
        read_cols.append("frame_index")
    if "action_valid_steps" in pq_schema:
        read_cols.append("action_valid_steps")
    if "frame_source" in pq_schema:
        read_cols.append("frame_source")
    try:
        from datasets import Dataset as HFDataset

        ds = HFDataset.from_parquet(data_files, columns=read_cols, cache_dir=hf_cache).with_format("arrow")
        n_rows = len(ds)
        mode = "hf_arrow_mmap"
    except ImportError:
        for df in data_files:
            n_rows += pq.read_table(df, columns=read_cols).num_rows

dt = time.perf_counter() - t0
print(
    f"[sync_data_shm] Prewarm OK ({mode}): {len(data_files)} parquet files, "
    f"{n_rows} rows, {len(ep_files)} episode meta files in {dt:.2f}s",
    flush=True,
)
PYWARM
}

_sync_local() {
    local host_tag
    host_tag="$(hostname)"
    if [[ ! -d "${SRC}" ]]; then
        echo "[sync_data_shm][${host_tag}] ERROR: Source dataset directory does not exist: ${SRC}" >&2
        exit 1
    fi

    mkdir -p "${SHM_DATA_ROOT}"
    local src_stats src_files src_bytes
    src_stats="$(count_files_and_bytes "${SRC}" 1)"
    read -r src_files src_bytes <<<"${src_stats}"
    if (( src_files <= 0 || src_bytes <= 0 )); then
        echo "[sync_data_shm][${host_tag}] ERROR: Source directory appears empty: ${SRC} (files=${src_files}, bytes=${src_bytes})" >&2
        exit 1
    fi

    local src_gib
    src_gib="$(awk -v b="${src_bytes}" 'BEGIN {printf "%.2f", b / 1073741824.0}')"

    local need_copy="1"
    if [[ -d "${DST}" ]]; then
        local dst_stats dst_files dst_bytes
        dst_stats="$(count_files_and_bytes "${DST}" 0)"
        read -r dst_files dst_bytes <<<"${dst_stats}"
        if [[ "${src_files}" == "${dst_files}" && "${src_bytes}" == "${dst_bytes}" ]]; then
            echo "[sync_data_shm][${host_tag}] Verified existing SHM copy ${DST} (files=${dst_files}, ${src_gib} GiB)"
            need_copy="0"
        else
            echo "[sync_data_shm][${host_tag}] Existing ${DST} mismatch (files ${dst_files}/${src_files}, bytes ${dst_bytes}/${src_bytes}); re-syncing..."
            rm -rf "${DST}"
        fi
    fi

    if [[ "${need_copy}" == "1" ]]; then
        local avail_bytes req_bytes avail_gib req_gib
        avail_bytes="$(df -PB1 "${SHM_DATA_ROOT}" | awk 'NR==2 {print $4}')"
        req_bytes=$(( src_bytes + MIN_FREE_GB * 1073741824 ))
        avail_gib="$(awk -v b="${avail_bytes}" 'BEGIN {printf "%.2f", b / 1073741824.0}')"
        req_gib="$(awk -v b="${req_bytes}" 'BEGIN {printf "%.2f", b / 1073741824.0}')"
        if (( avail_bytes < req_bytes )); then
            echo "[sync_data_shm][${host_tag}] ERROR: Insufficient /dev/shm headroom: avail=${avail_gib} GiB < needed=${req_gib} GiB (dataset=${src_gib} GiB + min_free=${MIN_FREE_GB} GiB)" >&2
            exit 1
        fi

        local t0
        t0="$(date +%s)"
        rm -rf "${DST}.tmp"
        echo "[sync_data_shm][${host_tag}] Copying ${SRC} -> ${DST} (${src_files} files, ${src_gib} GiB, shm_avail=${avail_gib} GiB)..."
        cp -rL "${SRC}" "${DST}.tmp"
        mv "${DST}.tmp" "${DST}"

        local dst_stats dst_files dst_bytes dt
        dst_stats="$(count_files_and_bytes "${DST}" 0)"
        read -r dst_files dst_bytes <<<"${dst_stats}"
        dt=$(( $(date +%s) - t0 ))
        echo "[sync_data_shm][${host_tag}] Copy finished in ${dt}s: files=${dst_files}/${src_files}, bytes=${dst_bytes}/${src_bytes}"
        if [[ "${src_files}" != "${dst_files}" || "${src_bytes}" != "${dst_bytes}" ]]; then
            echo "[sync_data_shm][${host_tag}] ERROR: Copy verification MISMATCH; removing ${DST}" >&2
            rm -rf "${DST}"
            exit 1
        fi
    fi

    local mp4_n pq_n has_ns
    mp4_n="$(find "${DST}" -name "*.mp4" | wc -l)"
    pq_n="$(find "${DST}" -name "*.parquet" | wc -l)"
    has_ns="no"
    [[ -f "${DST}/norm_stats.json" ]] && has_ns="yes"
    echo "[sync_data_shm][${host_tag}] READY ${DST} | mp4=${mp4_n} parquet=${pq_n} norm_stats=${has_ns}"

    if [[ "${DO_PREWARM}" == "1" ]]; then
        _prewarm_local "${DST}"
    fi
}

build_local_args() {
    LOCAL_ARGS=(--local --shm-root "${SHM_ROOT}" --min-free-gb "${MIN_FREE_GB}")
    if [[ "${DO_CLEAN}" == "1" ]]; then
        LOCAL_ARGS+=(--clean)
    fi
    if [[ -n "${SRC}" ]]; then
        LOCAL_ARGS+=(--src "${SRC}")
    fi
    if [[ -n "${NAME}" ]]; then
        LOCAL_ARGS+=(--name "${NAME}")
    fi
    if [[ "${DO_PREWARM}" == "0" ]]; then
        LOCAL_ARGS+=(--no-prewarm)
    fi
}

_run_ssh_multinode() {
    build_local_args
    local hosts_norm
    hosts_norm="${HOSTS//,/ }"
    local -a host_arr=()
    # shellcheck disable=SC2206
    host_arr=(${hosts_norm})
    if [[ ${#host_arr[@]} -eq 0 ]]; then
        echo "[sync_data_shm] ERROR: Empty --hosts list" >&2
        exit 2
    fi

    local quoted_args=""
    local a
    for a in "${LOCAL_ARGS[@]}"; do
        quoted_args+=" $(printf '%q' "${a}")"
    done
    local remote_cmd="bash $(printf '%q' "${REMOTE_SCRIPT_PATH}")${quoted_args}"

    local -a pids=()
    local h
    echo "[sync_data_shm] Dispatching via SSH to ${#host_arr[@]} host(s): ${host_arr[*]}"
    for h in "${host_arr[@]}"; do
        ssh -o BatchMode=yes "${h}" "${remote_cmd}" &
        pids+=("$!")
    done

    local fail="0"
    local i
    for i in "${!host_arr[@]}"; do
        if ! wait "${pids[$i]}"; then
            echo "[sync_data_shm] ERROR: Host ${host_arr[$i]} failed!" >&2
            fail="1"
        fi
    done
    if [[ "${fail}" != "0" ]]; then
        exit 1
    fi
    echo "[sync_data_shm] All ${#host_arr[@]} SSH host(s) succeeded."
}

_run_ray_multinode() {
    build_local_args
    if [[ -f "${SCRIPT_DIR}/ray_node_h100.sh" ]]; then
        # shellcheck disable=SC1091
        source "${SCRIPT_DIR}/ray_node_h100.sh" env >/dev/null 2>&1 || true
    fi
    local py_bin
    py_bin="$(command -v python || command -v python3)"
    "${py_bin}" - "${SCRIPT_PATH}" "${EXPECTED_NODES:-0}" "${LOCAL_ARGS[@]}" <<'PYRAY'
import os
import subprocess
import sys

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

script_path = sys.argv[1]
expected_nodes = int(sys.argv[2])
local_args = sys.argv[3:]

addr = os.environ.get("RAY_ADDRESS", "auto")
ray.init(address=addr, ignore_reinit_error=True, log_to_driver=True)

alive = [n for n in ray.nodes() if n.get("Alive")]
if expected_nodes > 0 and len(alive) < expected_nodes:
    raise RuntimeError(
        f"Ray cluster has {len(alive)} alive node(s), expected >= {expected_nodes}"
    )

@ray.remote(num_cpus=1, num_gpus=0)
def _run_on_node(cmd):
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return os.uname().nodename, proc.returncode, proc.stdout, proc.stderr

cmd = ["bash", script_path] + local_args
refs = [
    _run_on_node.options(
        scheduling_strategy=NodeAffinitySchedulingStrategy(
            node_id=n["NodeID"], soft=False
        )
    ).remote(cmd)
    for n in alive
]

failed = False
for host, rc, out, err in ray.get(refs):
    if out:
        print(out, end="", flush=True)
    if err:
        print(err, end="", file=sys.stderr, flush=True)
    if rc != 0:
        print(f"[sync_data_shm] ERROR: Ray node {host} exited with rc={rc}", file=sys.stderr, flush=True)
        failed = True

ray.shutdown()
if failed:
    raise SystemExit(1)
print(f"[sync_data_shm] All {len(alive)} Ray node(s) succeeded.", flush=True)
PYRAY
}

case "${MODE}" in
    local)
        if [[ "${DO_CLEAN}" == "1" ]]; then
            _clean_local
        else
            _sync_local
        fi
        ;;
    ssh)
        _run_ssh_multinode
        ;;
    ray)
        _run_ray_multinode
        ;;
    *)
        echo "[sync_data_shm] ERROR: Unknown mode: ${MODE}" >&2
        exit 2
        ;;
esac
