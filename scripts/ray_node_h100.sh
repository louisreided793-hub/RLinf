#!/usr/bin/env bash
# Multi-tenant safe H100 Ray node environment & head/worker lifecycle helper (1n8g / 2n16g / 3n24g).
#
# Key guarantees:
#   1. NEVER invokes global `ray stop` (which kills other tenants' Ray clusters in shared containers).
#      Stops ONLY processes bound to ${RAY_TEMP_DIR} (/tmp/gary_h100/ray).
#   2. Uses dedicated conflict-free Ray ports (28700-28708, worker range 21000-21999) and /dev/shm
#      for object store, spilling, and Arrow/Triton/Torch caches so small /tmp overlays never fill up.
#   3. Enables 8x 400Gb/s NDR InfiniBand GPUDirect RDMA via scripts/h100_ib_topo.xml + bundled NCCL 2.26+.
#
# Usage on each H100 node:
#   # Head node (e.g. h100-0, node rank 0):
#   bash /vePFS/gary/code/RLinf/scripts/ray_node_h100.sh head --rank 0
#
#   # Worker nodes (e.g. h100-1 rank 1, h100-2 rank 2):
#   bash /vePFS/gary/code/RLinf/scripts/ray_node_h100.sh worker --head-ip 192.18.7.139 --rank 1
#   bash /vePFS/gary/code/RLinf/scripts/ray_node_h100.sh worker --head-ip 192.18.7.139 --rank 2
#
#   # Source environment before running train_vla_sft.py on head node:
#   source /vePFS/gary/code/RLinf/scripts/ray_node_h100.sh env

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export RLINF_ROOT="${RLINF_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
export CONDA_SH="${CONDA_SH:-/vePFS/gary/miniconda3/etc/profile.d/conda.sh}"
export CONDA_ENV_NAME="${CONDA_ENV_NAME:-rlinf-pi05}"
export ENV_DIR="${ENV_DIR:-/vePFS/gary/miniconda3/envs/${CONDA_ENV_NAME}}"

if [[ -f "${CONDA_SH}" ]]; then
    # shellcheck disable=SC1090
    source "${CONDA_SH}"
    conda activate "${CONDA_ENV_NAME}"
else
    export PATH="${ENV_DIR}/bin:${PATH}"
fi

export PYTHONPATH="${RLINF_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export LD_LIBRARY_PATH="${ENV_DIR}/lib/python3.11/site-packages/nvidia/nccl/lib:${ENV_DIR}/lib/python3.11/site-packages/torch/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

# Shared read-only model/tokenizer caches on /vePFS; fast scratch caches on node-local /dev/shm (1.3 TB RAM)
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-/vePFS/gary/.cache/openpi}"
export HF_HOME="${HF_HOME:-/vePFS/gary/.cache/huggingface}"
export SHM_GARY_ROOT="${SHM_GARY_ROOT:-/dev/shm/gary_h100}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${SHM_GARY_ROOT}/hf_datasets}"
export RLINF_HF_PARQUET_CACHE_DIR="${RLINF_HF_PARQUET_CACHE_DIR:-${SHM_GARY_ROOT}/hf_datasets}"
export TORCH_HOME="${TORCH_HOME:-${SHM_GARY_ROOT}/torch}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${SHM_GARY_ROOT}/triton}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${SHM_GARY_ROOT}/inductor}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1

# 8x 400Gb/s NDR InfiniBand GPUDirect RDMA + eth0 socket bootstrap
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-0}"
export NCCL_TOPO_FILE="${NCCL_TOPO_FILE:-${SCRIPT_DIR}/h100_ib_topo.xml}"
export NCCL_IB_HCA="${NCCL_IB_HCA:-mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-eth0}"
export TP_SOCKET_IFNAME="${TP_SOCKET_IFNAME:-eth0}"
export NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

# Isolated Ray cluster ports & temp directory (coexists cleanly with ports 29500/8265/52365/10002-19999)
export HEAD_IP="${HEAD_IP:-192.18.7.139}"
export RAY_PORT="${RAY_PORT:-28700}"
export RAY_CLIENT_PORT="${RAY_CLIENT_PORT:-28701}"
export RAY_DASHBOARD_PORT="${RAY_DASHBOARD_PORT:-28702}"
export RAY_DASHBOARD_AGENT_HTTP_PORT="${RAY_DASHBOARD_AGENT_HTTP_PORT:-28703}"
export RAY_DASHBOARD_AGENT_GRPC_PORT="${RAY_DASHBOARD_AGENT_GRPC_PORT:-28704}"
export RAY_RUNTIME_ENV_AGENT_PORT="${RAY_RUNTIME_ENV_AGENT_PORT:-28705}"
export RAY_METRICS_EXPORT_PORT="${RAY_METRICS_EXPORT_PORT:-28706}"
export RAY_NODE_MANAGER_PORT="${RAY_NODE_MANAGER_PORT:-28707}"
export RAY_OBJECT_MANAGER_PORT="${RAY_OBJECT_MANAGER_PORT:-28708}"
export RAY_MIN_WORKER_PORT="${RAY_MIN_WORKER_PORT:-21000}"
export RAY_MAX_WORKER_PORT="${RAY_MAX_WORKER_PORT:-21999}"
export RAY_TEMP_DIR="${RAY_TEMP_DIR:-/tmp/gary_h100/ray}"
export RAY_SPILL_DIR="${RAY_SPILL_DIR:-${SHM_GARY_ROOT}/ray_spill}"
export RAY_OBJECT_STORE_BYTES="${RAY_OBJECT_STORE_BYTES:-8589934592}"
export RAY_ADDRESS="${HEAD_IP}:${RAY_PORT}"

mkdir -p \
    "${HF_DATASETS_CACHE}" \
    "${TORCH_HOME}" \
    "${TRITON_CACHE_DIR}" \
    "${TORCHINDUCTOR_CACHE_DIR}" \
    "${RAY_TEMP_DIR}" \
    "${RAY_SPILL_DIR}"

stop_isolated_ray() {
    # Safely stop ONLY processes belonging to ${RAY_TEMP_DIR}, never touching other tenants' Ray daemons.
    local pids
    pids="$(pgrep -f "${RAY_TEMP_DIR}" 2>/dev/null | awk -v self="$$" '$1 != self' || true)"
    if [[ -n "${pids}" ]]; then
        echo "[ray_node_h100] Stopping isolated Ray processes (${RAY_TEMP_DIR}): ${pids//$'\n'/ }"
        # shellcheck disable=SC2086
        kill -TERM ${pids} 2>/dev/null || true
        sleep 2
        pids="$(pgrep -f "${RAY_TEMP_DIR}" 2>/dev/null | awk -v self="$$" '$1 != self' || true)"
        if [[ -n "${pids}" ]]; then
            # shellcheck disable=SC2086
            kill -KILL ${pids} 2>/dev/null || true
            sleep 1
        fi
    fi
}

ACTION="${1:-env}"
if [[ $# -gt 0 ]]; then
    shift
fi

NODE_RANK=""
NUM_GPUS="8"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --head-ip) HEAD_IP="$2"; export HEAD_IP RAY_ADDRESS="${HEAD_IP}:${RAY_PORT}"; shift 2 ;;
        --port) RAY_PORT="$2"; export RAY_PORT RAY_ADDRESS="${HEAD_IP}:${RAY_PORT}"; shift 2 ;;
        --rank|--node-rank) NODE_RANK="$2"; shift 2 ;;
        --num-gpus) NUM_GPUS="$2"; shift 2 ;;
        *) echo "[ray_node_h100] Unknown option: $1" >&2; return 2 2>/dev/null || exit 2 ;;
    esac
done

COMMON_RAY_ARGS=(
    --num-gpus="${NUM_GPUS}"
    --temp-dir="${RAY_TEMP_DIR}"
    --plasma-directory=/dev/shm
    --object-store-memory="${RAY_OBJECT_STORE_BYTES}"
    --dashboard-agent-listen-port="${RAY_DASHBOARD_AGENT_HTTP_PORT}"
    --dashboard-agent-grpc-port="${RAY_DASHBOARD_AGENT_GRPC_PORT}"
    --runtime-env-agent-port="${RAY_RUNTIME_ENV_AGENT_PORT}"
    --metrics-export-port="${RAY_METRICS_EXPORT_PORT}"
    --node-manager-port="${RAY_NODE_MANAGER_PORT}"
    --object-manager-port="${RAY_OBJECT_MANAGER_PORT}"
    --min-worker-port="${RAY_MIN_WORKER_PORT}"
    --max-worker-port="${RAY_MAX_WORKER_PORT}"
)

case "${ACTION}" in
    env)
        return 0 2>/dev/null || exit 0
        ;;
    head)
        stop_isolated_ray
        NODE_IP="$(hostname -I | awk '{print $1}')"
        export HEAD_IP="${NODE_IP}"
        export RAY_ADDRESS="${HEAD_IP}:${RAY_PORT}"
        export RLINF_NODE_RANK="${NODE_RANK:-0}"
        echo "[ray_node_h100] Starting HEAD on ${NODE_IP}:${RAY_PORT} (RLINF_NODE_RANK=${RLINF_NODE_RANK}, GPUs=${NUM_GPUS})"
        ray start --head \
            --node-ip-address="${NODE_IP}" \
            --system-config="{\"object_spilling_config\":\"{\\\"type\\\":\\\"filesystem\\\",\\\"params\\\":{\\\"directory_path\\\":\\\"${RAY_SPILL_DIR}\\\"}}\"}" \
            --port="${RAY_PORT}" \
            --ray-client-server-port="${RAY_CLIENT_PORT}" \
            --include-dashboard=true \
            --dashboard-host=127.0.0.1 \
            --dashboard-port="${RAY_DASHBOARD_PORT}" \
            "${COMMON_RAY_ARGS[@]}"
        ;;
    worker)
        stop_isolated_ray
        NODE_IP="$(hostname -I | awk '{print $1}')"
        if [[ -z "${NODE_RANK}" ]]; then
            echo "ERROR: worker mode requires --rank <1|2|...> so RLINF_NODE_RANK is deterministic across all nodes." >&2
            exit 2
        fi
        export RLINF_NODE_RANK="${NODE_RANK}"
        echo "[ray_node_h100] Starting WORKER on ${NODE_IP} -> ${HEAD_IP}:${RAY_PORT} (RLINF_NODE_RANK=${RLINF_NODE_RANK}, GPUs=${NUM_GPUS})"
        ray start \
            --address="${HEAD_IP}:${RAY_PORT}" \
            --node-ip-address="${NODE_IP}" \
            "${COMMON_RAY_ARGS[@]}"
        ;;
    stop)
        stop_isolated_ray
        ;;
    status)
        ray status --address="${RAY_ADDRESS}"
        ;;
    *)
        echo "Usage: $(basename "$0") {env|head|worker|stop|status} [--head-ip IP] [--rank N] [--num-gpus G]" >&2
        return 2 2>/dev/null || exit 2
        ;;
esac
