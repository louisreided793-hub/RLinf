#!/usr/bin/env bash
# Single-node (8 GPUs) / 2-node (16 GPUs) / 3-node (24 GPUs) H100 Tianji Pi0.5 SFT launcher.
#
# Automatically sources scripts/ray_node_h100.sh (InfiniBand 8x400Gb/s NDR + /dev/shm caches +
# isolated Ray address), selects HSDP-optimal batch sizes divisible by (num_nodes * 8 * mbs):
#   - 1 node  (8 GPUs) : mbs=8, gbs=128 (grad_accum=2), shard_grad_op
#   - 2 nodes (16 GPUs): mbs=8, gbs=256 (grad_accum=2), hybrid_shard_zero2
#   - 3 nodes (24 GPUs): mbs=8, gbs=384 (grad_accum=2), hybrid_shard_zero2
#
# Speed & Phase 2 environment / CLI toggles:
#   - USE_SHM_DATA=1 (--use-shm-data)       : sync dataset to /dev/shm/gary_h100/data/<name> on all nodes
#   - FSDP_SHARDING=<strat>                 : override sharding_strategy (default: hybrid_shard_zero2 for >=2n)
#   - TORCH_COMPILE=1 (--torch-compile)     : enable per-block torch.compile (RLINF_COMPILE_BLOCKS=1)
#   - BLOCK_COMPILE_MODE=reduce-overhead    : Block CUDA Graphs + auto RLINF_CG_FSDP_FIX=wait & NO_CUDNN_SDP=1
#   - NO_CUDNN_SDP=1 (--no-cudnn-sdp)       : disable cuDNN SDPA (keep RLINF_SDPA=0) + isolate Inductor cache
#
# Examples:
#   # 2-node 16-GPU SFT on L0_v2 dataset:
#   bash scripts/train_h100_multinode.sh --nodes 2 \
#     --data /vePFS/gary/data/toy_car_bulldozer_sub18_L0_anchor_v2_200_lerobot_v30/pi05_subtask_v30
#
#   # 3-node 24-GPU SFT on Stage 1 960 dataset:
#   bash scripts/train_h100_multinode.sh --nodes 3 \
#     --data /vePFS/gary/data/toy_car_all4_sub18_stage1_s_order_960_lerobot_v30/pi05_subtask_v30

#   # 3-node 24-GPU SFT on Stage-1 v2 1,200-episode fine30 dataset (200k steps, weighted_frame_indices.npy):
#   TIANJI_VIDEO_DECODER_CACHE_SIZE=3600 bash scripts/train_h100_multinode.sh --nodes 3 \
#     --config tianji_stage1_v2_fine30_200k_sft_openpi_pi05 \
#     --data /vePFS/gary/data/toy_car_all4_stage1_v2_1200_lerobot_v30/pi05_subtask_fine30_v30
#
#   # 2-node 16-GPU SFT on Stage-1 v3 408-episode NYX fine30 dataset (120k steps, weighted_frame_indices.npy):
#   TIANJI_VIDEO_DECODER_CACHE_SIZE=1500 bash scripts/train_h100_multinode.sh --nodes 2 \
#     --config tianji_stage1_v3_fine30_120k_sft_openpi_pi05 \
#     --data /vePFS/gary/data/toy_car_all4_stage1_v3_s_order_408_lerobot_v30/pi05_subtask_fine30_v30
#
#   # 2-node 16-GPU SFT on Stage-1 v4 408-episode NYX fine30 dataset (§8.3 loss slicing/weighting/vel/calibrated aug):
#   TIANJI_VIDEO_DECODER_CACHE_SIZE=1500 bash scripts/train_h100_multinode.sh --nodes 2 \
#     --config tianji_stage1_v4_fine30_120k_sft_openpi_pi05 \
#     --data /vePFS/gary/data/toy_car_all4_stage1_v4_s_order_408_lerobot_v30/pi05_subtask_fine30_v30

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RLINF_ROOT="${RLINF_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"

NUM_NODES="3"
CONFIG_NAME="tianji_joint_sft_openpi_pi05"
DATA_PATH="${TIANJI_SFT_DATA_PATH:-}"
NORM_STATS_PATH="${TIANJI_SFT_NORM_STATS_PATH:-}"
PRETRAINED_MODEL=""
RUN_DIR=""
# Leave schedule/LR overrides empty unless explicitly passed on CLI so Hydra inherits the
# selected YAML's native values (e.g. 200k/25k/3.0e-5/2000 in tianji_stage1_v2_fine30_200k_sft_openpi_pi05).
MAX_STEPS=""
SAVE_INTERVAL=""
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-8}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-}"
GRAD_ACCUM="${GRAD_ACCUM:-}"
FSDP_SHARDING="${FSDP_SHARDING:-}"
USE_SHM_DATA="${USE_SHM_DATA:-0}"
SHM_SYNC_HOSTS="${SHM_SYNC_HOSTS:-}"
TORCH_COMPILE="${TORCH_COMPILE:-}"
BLOCK_COMPILE_MODE="${BLOCK_COMPILE_MODE:-}"
NO_CUDNN_SDP="${NO_CUDNN_SDP:-}"
INDUCTOR_CACHE_TAG="${INDUCTOR_CACHE_TAG:-}"
USER_CUSTOM_INDUCTOR_DIR="${TORCHINDUCTOR_CACHE_DIR:-}"
LR=""
MIN_LR=""
WARMUP_STEPS=""
HEAD_IP_OVERRIDE=""
EXTRA_HYDRA_ARGS=()

usage() {
    cat <<EOF
Usage:
  $(basename "$0") --nodes <1|2|3> --data <LEROBOT_V30_DIR> [options] [-- hydra_overrides...]

Options:
  -n, --nodes, --num-nodes <N>  Number of 8xH100 nodes in Ray cluster: 1 (8g), 2 (16g), or 3 (24g) (default: ${NUM_NODES})
  --config <NAME>               Hydra config under examples/sft/config (default: ${CONFIG_NAME})
  --data <DIR>                  LeRobot v3.0 dataset directory (e.g. .../pi05_subtask_fine30_v30)
  --norm-stats <JSON>           Explicit norm_stats.json (default: auto-detected under <DIR>/norm_stats.json)
  --pretrained <DIR>            Base checkpoint path (default: \$TIANJI_PI05_BASE_PATH = /vePFS/gary/checkpoints/pi05_base_openpi)
  --head-ip <IP>                Ray head IP override (default: \$HEAD_IP or current node IP)
  --mbs <N>                     Per-GPU micro_batch_size (default: ${MICRO_BATCH_SIZE})
  --gbs <N>                     Global batch size (default: auto -> 128 for 1n, 256 for 2n, 384 for 3n at mbs=8, ga=2)
  --grad-accum <K>              Gradient accumulation steps when --gbs is unset (default: 2)
  --sharding-strategy <STRAT>   FSDP sharding strategy (default: hybrid_shard_zero2 for >=2n, shard_grad_op for 1n)
  --use-shm-data                Sync dataset to /dev/shm/gary_h100/data/<name> across participating nodes (or USE_SHM_DATA=1)
  --shm-hosts "<h1 h2>"         Optional SSH host list for sync_data_shm_h100.sh (default: --ray for >=2n, --local for 1n)
  --torch-compile               Enable Phase-2 per-block torch.compile (or TORCH_COMPILE=1)
  --compile-mode <MODE>         torch.compile mode, e.g. reduce-overhead (or BLOCK_COMPILE_MODE=<MODE>)
  --no-cudnn-sdp                Disable cuDNN SDPA backend & isolate Inductor cache (or NO_CUDNN_SDP=1)
  --inductor-cache-tag <TAG>    Explicit suffix for /dev/shm/gary_h100/inductor_cache_<TAG>
  --lr <FLOAT>                  Override peak learning rate (default: inherit from --config YAML)
  --min-lr <FLOAT>              Override cosine floor learning rate (default: inherit from --config YAML)
  --warmup-steps <N>            Override LR warmup steps (default: inherit from --config YAML)
  --max-steps <N>               Override total training steps (default: inherit from --config YAML)
  --save-interval <N>           Override checkpoint save interval (default: inherit from --config YAML)
  --run-dir <DIR>               Output run directory (default: /vePFS/gary/runs/<timestamp>-<N>n<G>g-<config>)
  -h, --help                    Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -n|--nodes|--num-nodes) NUM_NODES="$2"; shift 2 ;;
        --config|--config-name) CONFIG_NAME="${2%.yaml}"; shift 2 ;;
        --data) DATA_PATH="$2"; shift 2 ;;
        --norm-stats) NORM_STATS_PATH="$2"; shift 2 ;;
        --pretrained) PRETRAINED_MODEL="$2"; shift 2 ;;
        --head-ip) HEAD_IP_OVERRIDE="$2"; shift 2 ;;
        --mbs|--micro-batch-size) MICRO_BATCH_SIZE="$2"; shift 2 ;;
        --gbs|--global-batch-size) GLOBAL_BATCH_SIZE="$2"; shift 2 ;;
        --grad-accum) GRAD_ACCUM="$2"; shift 2 ;;
        --sharding-strategy) FSDP_SHARDING="$2"; shift 2 ;;
        --use-shm-data) USE_SHM_DATA="1"; shift ;;
        --shm-hosts) SHM_SYNC_HOSTS="$2"; shift 2 ;;
        --torch-compile) TORCH_COMPILE="1"; shift ;;
        --no-torch-compile) TORCH_COMPILE="0"; shift ;;
        --compile-mode) BLOCK_COMPILE_MODE="$2"; shift 2 ;;
        --no-cudnn-sdp) NO_CUDNN_SDP="1"; shift ;;
        --inductor-cache-tag) INDUCTOR_CACHE_TAG="$2"; shift 2 ;;
        --lr) LR="$2"; shift 2 ;;
        --min-lr) MIN_LR="$2"; shift 2 ;;
        --warmup-steps) WARMUP_STEPS="$2"; shift 2 ;;
        --max-steps) MAX_STEPS="$2"; shift 2 ;;
        --save-interval) SAVE_INTERVAL="$2"; shift 2 ;;
        --run-dir) RUN_DIR="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        --) shift; EXTRA_HYDRA_ARGS+=("$@"); break ;;
        *) EXTRA_HYDRA_ARGS+=("$1"); shift ;;
    esac
done

if [[ -n "${HEAD_IP_OVERRIDE}" ]]; then
    export HEAD_IP="${HEAD_IP_OVERRIDE}"
else
    export HEAD_IP="${HEAD_IP:-$({ hostname -I 2>/dev/null || echo "127.0.0.1"; } | awk '{print $1}')}"
fi

# shellcheck disable=SC1091
source "${SCRIPT_DIR}/ray_node_h100.sh" env

WORLD_SIZE=$(( NUM_NODES * 8 ))
if [[ -z "${GLOBAL_BATCH_SIZE}" ]]; then
    EFF_GRAD_ACCUM="${GRAD_ACCUM:-2}"
    GLOBAL_BATCH_SIZE=$(( WORLD_SIZE * MICRO_BATCH_SIZE * EFF_GRAD_ACCUM ))
fi

if (( GLOBAL_BATCH_SIZE % (WORLD_SIZE * MICRO_BATCH_SIZE) != 0 )); then
    echo "ERROR: global_batch_size (${GLOBAL_BATCH_SIZE}) must be divisible by world_size*mbs (${WORLD_SIZE}*${MICRO_BATCH_SIZE}=$((WORLD_SIZE * MICRO_BATCH_SIZE)))" >&2
    exit 2
fi

if [[ -z "${FSDP_SHARDING}" ]]; then
    if (( NUM_NODES > 1 )); then
        FSDP_SHARDING="hybrid_shard_zero2"
    else
        FSDP_SHARDING="shard_grad_op"
    fi
fi

# Phase 2 compile / CUDA Graphs / cuDNN SDPA & isolated TorchInductor cache (Pitfall #1)
if [[ "${TORCH_COMPILE}" == "1" ]]; then
    export RLINF_COMPILE_BLOCKS=1
    if [[ -n "${BLOCK_COMPILE_MODE}" ]]; then
        export RLINF_COMPILE_MODE="${BLOCK_COMPILE_MODE}"
        if [[ "${BLOCK_COMPILE_MODE}" == "reduce-overhead" ]]; then
            export RLINF_CG_FSDP_FIX="${RLINF_CG_FSDP_FIX:-wait}"
            if [[ -z "${NO_CUDNN_SDP}" ]]; then
                NO_CUDNN_SDP="1"
            fi
        fi
    fi
elif [[ "${TORCH_COMPILE}" == "0" ]]; then
    export RLINF_COMPILE_BLOCKS=0
fi

if [[ "${NO_CUDNN_SDP}" == "1" ]]; then
    export RLINF_NO_CUDNN_SDP=1
    # Pitfall #2: keep Gemma on explicit GQA einsum when cuDNN SDPA is disabled
    export RLINF_SDPA="${RLINF_SDPA:-0}"
fi

if [[ "${TORCH_COMPILE}" == "1" || "${NO_CUDNN_SDP}" == "1" || -n "${BLOCK_COMPILE_MODE}" || -n "${INDUCTOR_CACHE_TAG}" ]]; then
    if [[ -z "${USER_CUSTOM_INDUCTOR_DIR}" ]]; then
        _raw_tag="${INDUCTOR_CACHE_TAG:-${BLOCK_COMPILE_MODE:-default}_nocudnn${NO_CUDNN_SDP:-0}}"
        _safe_tag="${_raw_tag//[^a-zA-Z0-9_-]/_}"
        export TORCHINDUCTOR_CACHE_DIR="${SHM_GARY_ROOT:-/dev/shm/gary_h100}/inductor_cache_${_safe_tag}"
        mkdir -p "${TORCHINDUCTOR_CACHE_DIR}"
        unset _raw_tag _safe_tag
    fi
fi

export TIANJI_PI05_BASE_PATH="${PRETRAINED_MODEL:-${TIANJI_PI05_BASE_PATH:-/vePFS/gary/checkpoints/pi05_base_openpi}}"
export EMBODIED_PATH="${RLINF_ROOT}/examples/sft"

if [[ -z "${DATA_PATH}" ]]; then
    echo "ERROR: --data <LEROBOT_V30_DIR> is required." >&2
    usage >&2
    exit 2
fi

ORIG_DATA_PATH="${DATA_PATH}"
if [[ "${USE_SHM_DATA}" == "1" ]]; then
    SYNC_SCRIPT="${SCRIPT_DIR}/sync_data_shm_h100.sh"
    if [[ ! -f "${SYNC_SCRIPT}" ]]; then
        SYNC_SCRIPT="${RLINF_ROOT}/scripts/sync_data_shm_h100.sh"
    fi
    if [[ ! -f "${SYNC_SCRIPT}" ]]; then
        echo "ERROR: USE_SHM_DATA=1 requested, but sync_data_shm_h100.sh was not found." >&2
        exit 2
    fi
    SHM_SYNC_ARGS=(--src "${ORIG_DATA_PATH}")
    if [[ -n "${SHM_SYNC_HOSTS}" ]]; then
        SHM_SYNC_ARGS+=(--hosts "${SHM_SYNC_HOSTS}")
    elif (( NUM_NODES > 1 )); then
        SHM_SYNC_ARGS+=(--ray --expected-nodes "${NUM_NODES}")
    else
        SHM_SYNC_ARGS+=(--local)
    fi
    echo "[train_h100_multinode] USE_SHM_DATA=1 -> syncing dataset to node-local /dev/shm..."
    bash "${SYNC_SCRIPT}" "${SHM_SYNC_ARGS[@]}"
    DATA_PATH="$(bash "${SYNC_SCRIPT}" --src "${ORIG_DATA_PATH}" --print-dst)"
    if [[ -n "${NORM_STATS_PATH}" && "${NORM_STATS_PATH}" == "${ORIG_DATA_PATH%/}"/* ]]; then
        NORM_STATS_PATH="${DATA_PATH}${NORM_STATS_PATH#"${ORIG_DATA_PATH%/}"}"
    fi
fi

if [[ -z "${NORM_STATS_PATH}" ]]; then
    if [[ -f "${DATA_PATH}/norm_stats.json" ]]; then
        NORM_STATS_PATH="${DATA_PATH}/norm_stats.json"
    else
        cand="$(find "${DATA_PATH}/norm_stats" -name "norm_stats.json" 2>/dev/null | head -n 1 || true)"
        if [[ -n "${cand}" ]]; then
            NORM_STATS_PATH="${cand}"
        else
            echo "ERROR: Could not locate norm_stats.json under ${DATA_PATH}; pass --norm-stats <JSON>" >&2
            exit 2
        fi
    fi
fi

if [[ -z "${RUN_DIR}" ]]; then
    RUN_DIR="/vePFS/gary/runs/$(date +%Y%m%d-%H%M%S)-h100_${NUM_NODES}n${WORLD_SIZE}g_${CONFIG_NAME}"
fi
mkdir -p "${RUN_DIR}"

export TIANJI_SFT_DATA_PATH="${DATA_PATH}"
export TIANJI_SFT_NORM_STATS_PATH="${NORM_STATS_PATH}"
export TIANJI_RUN_DIR="${RUN_DIR}"

HYDRA_OVERRIDES=(
    "cluster.num_nodes=${NUM_NODES}"
    "data.train_data_paths=${DATA_PATH}"
    "actor.model.openpi_data.norm_stats_path=${NORM_STATS_PATH}"
    "actor.model.model_path=${TIANJI_PI05_BASE_PATH}"
    "actor.micro_batch_size=${MICRO_BATCH_SIZE}"
    "actor.global_batch_size=${GLOBAL_BATCH_SIZE}"
    "actor.fsdp_config.sharding_strategy=${FSDP_SHARDING}"
    "runner.logger.log_path=${RUN_DIR}"
)
if [[ "${TORCH_COMPILE}" == "1" ]]; then
    HYDRA_OVERRIDES+=("actor.model.openpi.torch_compile=true")
elif [[ "${TORCH_COMPILE}" == "0" ]]; then
    HYDRA_OVERRIDES+=("actor.model.openpi.torch_compile=false")
fi
if [[ -n "${LR}" ]]; then
    HYDRA_OVERRIDES+=("actor.optim.lr=${LR}")
fi
if [[ -n "${MIN_LR}" ]]; then
    HYDRA_OVERRIDES+=("actor.optim.min_lr=${MIN_LR}")
fi
if [[ -n "${WARMUP_STEPS}" ]]; then
    HYDRA_OVERRIDES+=("actor.optim.lr_warmup_steps=${WARMUP_STEPS}")
fi
if [[ -n "${MAX_STEPS}" ]]; then
    HYDRA_OVERRIDES+=("runner.max_steps=${MAX_STEPS}")
fi
if [[ -n "${SAVE_INTERVAL}" ]]; then
    HYDRA_OVERRIDES+=("runner.save_interval=${SAVE_INTERVAL}")
fi

echo "============================================================"
echo "RLinf Multi-Node H100 VLA SFT (${NUM_NODES} node(s) / ${WORLD_SIZE} GPUs)"
echo "  RAY_ADDRESS  : ${RAY_ADDRESS}"
echo "  Config       : ${CONFIG_NAME}"
echo "  Dataset      : ${DATA_PATH}"
echo "  NormStats    : ${NORM_STATS_PATH}"
echo "  Base Model   : ${TIANJI_PI05_BASE_PATH}"
echo "  Batch Size   : mbs=${MICRO_BATCH_SIZE}, gbs=${GLOBAL_BATCH_SIZE} (grad_accum=$(( GLOBAL_BATCH_SIZE / (WORLD_SIZE * MICRO_BATCH_SIZE) )))"
echo "  FSDP Shard   : ${FSDP_SHARDING} | USE_SHM_DATA=${USE_SHM_DATA}"
echo "  Compile/SDP  : TORCH_COMPILE=${TORCH_COMPILE:-<yaml>} | RLINF_COMPILE_MODE=${RLINF_COMPILE_MODE:-none} | RLINF_CG_FSDP_FIX=${RLINF_CG_FSDP_FIX:-off} | RLINF_NO_CUDNN_SDP=${RLINF_NO_CUDNN_SDP:-0}"
echo "  Inductor Dir : ${TORCHINDUCTOR_CACHE_DIR:-default}"
echo "  Schedule/LR  : max_steps=${MAX_STEPS:-<yaml>}, save_interval=${SAVE_INTERVAL:-<yaml>}, lr=${LR:-<yaml>}, warmup=${WARMUP_STEPS:-<yaml>}"
echo "  Weighted Idx : TIANJI_USE_WEIGHTED_INDICES=${TIANJI_USE_WEIGHTED_INDICES:-auto} | TIANJI_VIDEO_DECODER_CACHE_SIZE=${TIANJI_VIDEO_DECODER_CACHE_SIZE:-64}"
echo "  Scratch Dirs : TMPDIR=${TMPDIR:-/tmp} | HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-default} | RAY_TEMP_DIR=${RAY_TEMP_DIR:-default}"
echo "  Run Dir      : ${RUN_DIR}"
echo "============================================================"

cd "${RLINF_ROOT}"
set +e
python "${RLINF_ROOT}/examples/sft/train_vla_sft.py" \
    --config-path "${RLINF_ROOT}/examples/sft/config" \
    --config-name "${CONFIG_NAME}" \
    "${HYDRA_OVERRIDES[@]}" \
    "${EXTRA_HYDRA_ARGS[@]}" \
    2>&1 | tee "${RUN_DIR}/run_embodiment.log"
rc=${PIPESTATUS[0]}
set -e
echo "[train_h100_multinode] Exit code=${rc} at $(date -Is) | Log=${RUN_DIR}/run_embodiment.log"
exit "${rc}"
