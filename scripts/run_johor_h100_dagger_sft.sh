#!/usr/bin/env bash
# End-to-end Johor H100 (1n8g / 2n16g / 3n24g) RLinf Pi0.5 Mixed L0_v2 + DAgger Co-Training & Export.
#
# Confirmed Default Recipe:
#   1. Initialize fresh from $TIANJI_PI05_BASE_PATH (/vePFS/gary/checkpoints/pi05_base_openpi).
#   2. Compute unified weighted 5000-bin norm_stats.json + merged prompts.json across
#      0.65 L0_v2 + 0.35 DAgger (unless --freeze-norm-stats is explicitly passed for warm-start).
#   3. Run 1n8g (gbs=64, shard_grad_op), 2n16g (gbs=256, grad_accum=2, hybrid_shard_zero2),
#      or 3n24g (gbs=384, grad_accum=2, hybrid_shard_zero2) via examples/sft/train_vla_sft.py
#      over 8x400Gb/s NDR InfiniBand (supports USE_SHM_DATA=1 and Phase-2 compile toggles).
#   4. Export saved global_step_* checkpoints via sft_to_openpi AND attach norm_stats.json +
#      prompts.json so LoopSim tools/sim_inference.py loads them with zero extra setup.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -z "${RLINF_ROOT:-}" ]]; then
    if [[ -d "${SCRIPT_DIR}/../rlinf" ]]; then
        RLINF_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
    else
        RLINF_ROOT="/vePFS/gary/code/RLinf"
    fi
fi
LOOPSIM_ROOT="${LOOPSIM_ROOT:-/vePFS/gary/code/LoopSim}"
CONDA_SH="${CONDA_SH:-/vePFS/gary/miniconda3/etc/profile.d/conda.sh}"

NUM_NODES="1"
HEAD_IP_OVERRIDE=""
CONFIG_NAME="${CONFIG_NAME:-tianji_stage1_v4_dagger_sft_openpi_pi05}"
L0_DATA_PATH="${TIANJI_L0_DATA_PATH:-}"
L0_WEIGHT="0.65"
DAGGER_DATA_PATHS=()
DAGGER_WEIGHT="0.35"
ANCHOR_GRIPPER_QUANTILES="${ANCHOR_GRIPPER_QUANTILES:-}"
USE_WEIGHTED_FRAME_INDICES="${USE_WEIGHTED_FRAME_INDICES:-}"
FREEZE_NORM_STATS=""
PRETRAINED_MODEL=""
RUN_DIR=""
MAX_STEPS="60000"
SAVE_INTERVAL="15000"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-8}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-}"
GRAD_ACCUM="${GRAD_ACCUM:-}"
FSDP_SHARDING="${FSDP_SHARDING:-}"
USE_SHM_DATA="${USE_SHM_DATA:-0}"
SHM_SYNC_HOSTS="${SHM_SYNC_HOSTS:-}"
TORCH_COMPILE="${TORCH_COMPILE:-0}"
BLOCK_COMPILE_MODE="${BLOCK_COMPILE_MODE:-}"
NO_CUDNN_SDP="${NO_CUDNN_SDP:-}"
INDUCTOR_CACHE_TAG="${INDUCTOR_CACHE_TAG:-}"
USER_CUSTOM_INDUCTOR_DIR="${TORCHINDUCTOR_CACHE_DIR:-}"
LR="2.5e-5"
WARMUP_STEPS="1000"
EXPORT_ONLY_STEP=""
SKIP_AUDIT="0"
EXTRA_HYDRA_ARGS=()

usage() {
    cat <<EOF
Usage:
  $(basename "$0") --l0 <L0_PI05_V30_DIR> --dagger <DAGGER_PI05_V30_DIR> [options] [-- hydra_overrides...]

Options:
  -n, --nodes, --num-nodes <N> Number of 8xH100 nodes: 1 (8g), 2 (16g), or 3 (24g) (default: ${NUM_NODES})
  --head-ip <IP>               Ray head IP when --nodes > 1 (default: \$HEAD_IP or current node IP)
  --config <CONFIG_NAME>       Hydra SFT config name under examples/sft/config (default: ${CONFIG_NAME})
  --l0 <DIR>                   Nominal L0 pi05_subtask_*_v30 directory on /vePFS/gary/data
  --l0-weight <FLOAT>          L0 sampling weight (default: ${L0_WEIGHT})
  --dagger <DIR>               DAgger pi05_*_v30 directory (repeatable; splits --dagger-weight)
  --dagger-weight <FLOAT>      Total DAgger sampling weight (default: ${DAGGER_WEIGHT})
  --anchor-gripper-quantiles   Anchor gripper dims (7, 15) q01=0.0, q99=1.0 in mixture norm_stats (default: on for *stage1_v4*)
  --no-anchor-gripper-quantiles Disable gripper quantile anchoring in mixture norm_stats
  --use-weighted-frame-indices Weight per-shard norm_stats by meta/weighted_frame_indices.npy when present (default: on for *stage1_v4*)
  --no-use-weighted-frame-indices Disable meta/weighted_frame_indices.npy weighting in mixture norm_stats
  --pretrained <DIR>           Override model_path (default: \$TIANJI_PI05_BASE_PATH = pi05_base_openpi)
  --freeze-norm-stats <JSON>   Freeze an existing norm_stats.json instead of recomputing mixture stats
  --run-dir <DIR>              Run output root (default: /vePFS/gary/runs/<timestamp>-tianji-pi05-dagger)
  --mbs <N>                    Per-GPU micro_batch_size (default: ${MICRO_BATCH_SIZE})
  --gbs <N>                    Global batch size (default: auto -> 64 on 1n, 256 on 2n, 384 on 3n for mbs=8)
  --grad-accum <K>             Gradient accumulation steps when --gbs is unset (default: 1 on 1n, 2 on >=2n)
  --sharding-strategy <STRAT>  FSDP sharding strategy (default: hybrid_shard_zero2 for >=2n, shard_grad_op for 1n)
  --use-shm-data               Sync L0 + DAgger datasets to /dev/shm/gary_h100/data/ on all nodes (or USE_SHM_DATA=1)
  --shm-hosts "<h1 h2>"        Optional SSH host list for sync_data_shm_h100.sh (default: --ray for >=2n, --local for 1n)
  --torch-compile              Enable Phase-2 per-block torch.compile (or TORCH_COMPILE=1)
  --compile-mode <MODE>        torch.compile mode, e.g. reduce-overhead (or BLOCK_COMPILE_MODE=<MODE>)
  --no-cudnn-sdp               Disable cuDNN SDPA backend & isolate Inductor cache (or NO_CUDNN_SDP=1)
  --inductor-cache-tag <TAG>   Explicit suffix for /dev/shm/gary_h100/inductor_cache_<TAG>
  --max-steps <N>              Total training steps (default: ${MAX_STEPS})
  --save-interval <N>          Save interval steps (default: ${SAVE_INTERVAL})
  --lr <FLOAT>                 Peak learning rate (default: ${LR})
  --warmup-steps <N>           Warmup steps (default: ${WARMUP_STEPS})
  --skip-audit                 Skip pre-flight static contamination audit
  --export-step <N>            Skip training and only run sft_to_openpi export for global_step_<N>
  -h, --help                   Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -n|--nodes|--num-nodes) NUM_NODES="$2"; shift 2 ;;
        --head-ip) HEAD_IP_OVERRIDE="$2"; shift 2 ;;
        --config) CONFIG_NAME="$2"; shift 2 ;;
        --l0) L0_DATA_PATH="$2"; shift 2 ;;
        --l0-weight) L0_WEIGHT="$2"; shift 2 ;;
        --dagger) DAGGER_DATA_PATHS+=("$2"); shift 2 ;;
        --dagger-weight) DAGGER_WEIGHT="$2"; shift 2 ;;
        --anchor-gripper-quantiles) ANCHOR_GRIPPER_QUANTILES="1"; shift ;;
        --no-anchor-gripper-quantiles) ANCHOR_GRIPPER_QUANTILES="0"; shift ;;
        --use-weighted-frame-indices) USE_WEIGHTED_FRAME_INDICES="1"; shift ;;
        --no-use-weighted-frame-indices) USE_WEIGHTED_FRAME_INDICES="0"; shift ;;
        --pretrained) PRETRAINED_MODEL="$2"; shift 2 ;;
        --freeze-norm-stats) FREEZE_NORM_STATS="$2"; shift 2 ;;
        --run-dir) RUN_DIR="$2"; shift 2 ;;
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
        --max-steps) MAX_STEPS="$2"; shift 2 ;;
        --save-interval) SAVE_INTERVAL="$2"; shift 2 ;;
        --lr) LR="$2"; shift 2 ;;
        --warmup-steps) WARMUP_STEPS="$2"; shift 2 ;;
        --skip-audit) SKIP_AUDIT="1"; shift ;;
        --export-step) EXPORT_ONLY_STEP="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        --) shift; EXTRA_HYDRA_ARGS+=("$@"); break ;;
        *) EXTRA_HYDRA_ARGS+=("$1"); shift ;;
    esac
done

CONFIG_NAME="${CONFIG_NAME%.yaml}"
if [[ -z "${ANCHOR_GRIPPER_QUANTILES}" ]]; then
    if [[ "${CONFIG_NAME}" == *stage1_v4* ]]; then
        ANCHOR_GRIPPER_QUANTILES="1"
    else
        ANCHOR_GRIPPER_QUANTILES="0"
    fi
fi
if [[ -z "${USE_WEIGHTED_FRAME_INDICES}" ]]; then
    if [[ "${CONFIG_NAME}" == *stage1_v4* ]]; then
        USE_WEIGHTED_FRAME_INDICES="1"
    else
        USE_WEIGHTED_FRAME_INDICES="0"
    fi
fi

if [[ -n "${HEAD_IP_OVERRIDE}" ]]; then
    export HEAD_IP="${HEAD_IP_OVERRIDE}"
elif [[ -z "${HEAD_IP:-}" ]]; then
    export HEAD_IP="$(hostname -I | awk '{print $1}')"
fi

if [[ -f "${SCRIPT_DIR}/ray_node_h100.sh" ]]; then
    # shellcheck disable=SC1091
    source "${SCRIPT_DIR}/ray_node_h100.sh" env
elif [[ -f "${RLINF_ROOT}/scripts/ray_node_h100.sh" ]]; then
    # shellcheck disable=SC1091
    source "${RLINF_ROOT}/scripts/ray_node_h100.sh" env
elif [[ -f "${CONDA_SH}" ]]; then
    # shellcheck disable=SC1090
    source "${CONDA_SH}"
    conda activate rlinf-pi05
fi

# For single-node runs when no isolated Ray cluster is running on ${RAY_ADDRESS}, allow auto-local Ray
AUTO_LOCAL_RAY="0"
if (( NUM_NODES == 1 )) && ! ss -tln 2>/dev/null | grep -q ":${RAY_PORT:-28700} "; then
    unset RAY_ADDRESS
    AUTO_LOCAL_RAY="1"
    trap 'type prune_dead_ray_sessions >/dev/null 2>&1 && prune_dead_ray_sessions || true' EXIT
fi

WORLD_SIZE=$(( NUM_NODES * 8 ))
if [[ -z "${GLOBAL_BATCH_SIZE}" ]]; then
    if [[ -n "${GRAD_ACCUM}" ]]; then
        EFF_GRAD_ACCUM="${GRAD_ACCUM}"
    elif (( NUM_NODES > 1 )); then
        EFF_GRAD_ACCUM="2"
    else
        EFF_GRAD_ACCUM="1"
    fi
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
TORCH_COMPILE_HYDRA="false"
if [[ "${TORCH_COMPILE}" == "1" ]]; then
    export RLINF_COMPILE_BLOCKS=1
    TORCH_COMPILE_HYDRA="true"
    if [[ -n "${BLOCK_COMPILE_MODE}" ]]; then
        export RLINF_COMPILE_MODE="${BLOCK_COMPILE_MODE}"
        if [[ "${BLOCK_COMPILE_MODE}" == "reduce-overhead" ]]; then
            export RLINF_CG_FSDP_FIX="${RLINF_CG_FSDP_FIX:-wait}"
            if [[ -z "${NO_CUDNN_SDP}" ]]; then
                NO_CUDNN_SDP="1"
            fi
        fi
    fi
else
    export RLINF_COMPILE_BLOCKS=0
fi

if [[ "${NO_CUDNN_SDP}" == "1" ]]; then
    export RLINF_NO_CUDNN_SDP=1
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

if [[ -z "${RUN_DIR}" ]]; then
    RUN_DIR="/vePFS/gary/runs/$(date +%Y%m%d-%H%M%S)-h100_${NUM_NODES}n${WORLD_SIZE}g-tianji-pi05-dagger"
fi
mkdir -p "${RUN_DIR}"

NORM_STATS_FILE="${RUN_DIR}/norm_stats.json"
PROMPTS_FILE="${RUN_DIR}/prompts.json"

export_checkpoint_step() {
    local step_num="$1"
    local required="${2:-0}"
    local step_dir=""
    local cand
    for cand in \
        "${RUN_DIR}/tianji_joint_sft_openpi_pi05/checkpoints/global_step_${step_num}" \
        "${RUN_DIR}/tianji_joint_dagger_sft_openpi_pi05/checkpoints/global_step_${step_num}" \
        "${RUN_DIR}/checkpoints/global_step_${step_num}" \
        "${RUN_DIR}"/*/checkpoints/global_step_"${step_num}"
    do
        if [[ -d "${cand}" ]]; then
            step_dir="${cand}"
            break
        fi
    done
    if [[ -z "${step_dir}" ]]; then
        echo "[warn] Checkpoint directory not found for step ${step_num} under ${RUN_DIR}" >&2
        if [[ "${required}" == "1" ]]; then
            return 1
        fi
        return 0
    fi
    local export_dir="${RUN_DIR}/openpi_step_${step_num}"
    echo "[export] Converting ${step_dir} -> ${export_dir}"
    (
        cd "${RLINF_ROOT}"
        python -m rlinf.utils.ckpt_convertor.openpi.convert \
            --mode sft_to_openpi \
            --ckpt "${step_dir}" \
            --config-name tianji_stage1_joint_h60 \
            --dtype fp32 \
            --reference-model "${TIANJI_PI05_BASE_PATH}" \
            --input-norm-stats "${NORM_STATS_FILE}" \
            --output-model "${export_dir}" \
            --output-norm-stats "${export_dir}/norm_stats.json"
    )
    if [[ -f "${PROMPTS_FILE}" ]]; then
        cp -f "${PROMPTS_FILE}" "${export_dir}/prompts.json"
    fi
    echo "[export] Ready for LoopSim evaluation: ${export_dir}"
}

if [[ -n "${EXPORT_ONLY_STEP}" ]]; then
    export_checkpoint_step "${EXPORT_ONLY_STEP}" 1
    exit 0
fi

if [[ -z "${L0_DATA_PATH}" || ${#DAGGER_DATA_PATHS[@]} -eq 0 ]]; then
    echo "ERROR: Both --l0 <DIR> and at least one --dagger <DIR> are required." >&2
    usage >&2
    exit 2
fi

if [[ "${SKIP_AUDIT}" == "0" && -f "${LOOPSIM_ROOT}/tools/audit_pi05_sft_dataset.py" ]]; then
    echo "[audit] Auditing L0 & DAgger datasets via LoopSim audit_pi05_sft_dataset.py..."
    PYTHONPATH="${LOOPSIM_ROOT}" python "${LOOPSIM_ROOT}/tools/audit_pi05_sft_dataset.py" "${L0_DATA_PATH}"
    for d_dir in "${DAGGER_DATA_PATHS[@]}"; do
        PYTHONPATH="${LOOPSIM_ROOT}" python "${LOOPSIM_ROOT}/tools/audit_pi05_sft_dataset.py" "${d_dir}" --expect-mode expert_only
    done
fi

if [[ "${USE_SHM_DATA}" == "1" ]]; then
    SYNC_SCRIPT="${SCRIPT_DIR}/sync_data_shm_h100.sh"
    if [[ ! -f "${SYNC_SCRIPT}" ]]; then
        SYNC_SCRIPT="${RLINF_ROOT}/scripts/sync_data_shm_h100.sh"
    fi
    if [[ ! -f "${SYNC_SCRIPT}" ]]; then
        echo "ERROR: USE_SHM_DATA=1 requested, but sync_data_shm_h100.sh was not found." >&2
        exit 2
    fi
    _sync_one_dir() {
        local src_dir="$1"
        local -a sync_args=(--src "${src_dir}")
        if [[ -n "${SHM_SYNC_HOSTS}" ]]; then
            sync_args+=(--hosts "${SHM_SYNC_HOSTS}")
        elif (( NUM_NODES > 1 )); then
            sync_args+=(--ray --expected-nodes "${NUM_NODES}")
        else
            sync_args+=(--local)
        fi
        bash "${SYNC_SCRIPT}" "${sync_args[@]}" >&2
        bash "${SYNC_SCRIPT}" --src "${src_dir}" --print-dst
    }
    echo "[run_johor_h100_dagger_sft] USE_SHM_DATA=1 -> syncing L0 + DAgger datasets to node-local /dev/shm..."
    L0_DATA_PATH="$(_sync_one_dir "${L0_DATA_PATH}")"
    SYNCED_DAGGER_PATHS=()
    for d_dir in "${DAGGER_DATA_PATHS[@]}"; do
        SYNCED_DAGGER_PATHS+=("$(_sync_one_dir "${d_dir}")")
    done
    DAGGER_DATA_PATHS=("${SYNCED_DAGGER_PATHS[@]}")
fi

ALL_DIRS=("${L0_DATA_PATH}" "${DAGGER_DATA_PATHS[@]}")
N_DAG="${#DAGGER_DATA_PATHS[@]}"
PER_DAG_W="$(python -c "print(f'{float(${DAGGER_WEIGHT}) / int(${N_DAG}):.8f}')")"
ALL_WEIGHTS=("${L0_WEIGHT}")
REQ_EXPERT_FLAGS=("false")
for _ in "${DAGGER_DATA_PATHS[@]}"; do
    ALL_WEIGHTS+=("${PER_DAG_W}")
    REQ_EXPERT_FLAGS+=("true")
done

NORM_STATS_CLI_ARGS=(
    --dataset-dirs "${ALL_DIRS[@]}"
    --dataset-weights "${ALL_WEIGHTS[@]}"
    --require-expert-only-flags "${REQ_EXPERT_FLAGS[@]}"
    --out-norm-stats "${NORM_STATS_FILE}"
    --out-prompts "${PROMPTS_FILE}"
)
if [[ "${ANCHOR_GRIPPER_QUANTILES}" == "1" ]]; then
    NORM_STATS_CLI_ARGS+=(--anchor-gripper-quantiles)
fi
if [[ "${USE_WEIGHTED_FRAME_INDICES}" == "1" ]]; then
    NORM_STATS_CLI_ARGS+=(--use-weighted-frame-indices)
fi

if [[ -n "${FREEZE_NORM_STATS}" ]]; then
    python "${RLINF_ROOT}/rlinf/data/datasets/multi_source_lerobot_v3.py" "${NORM_STATS_CLI_ARGS[@]}"
    cp -f "${FREEZE_NORM_STATS}" "${NORM_STATS_FILE}"
    echo "[norm_stats] Frozen norm_stats copied from ${FREEZE_NORM_STATS} -> ${NORM_STATS_FILE}"
else
    python "${RLINF_ROOT}/rlinf/data/datasets/multi_source_lerobot_v3.py" "${NORM_STATS_CLI_ARGS[@]}"
fi

HYDRA_DIRS="$(python -c "import json, sys; print(json.dumps(sys.argv[1:]))" "${ALL_DIRS[@]}")"
HYDRA_WEIGHTS="[$(IFS=,; echo "${ALL_WEIGHTS[*]}")]"
HYDRA_EXPERT="[$(IFS=,; echo "${REQ_EXPERT_FLAGS[*]}")]"

export EMBODIED_PATH="${RLINF_ROOT}/examples/sft"
export TIANJI_RUN_DIR="${RUN_DIR}"
export TIANJI_L0_DATA_PATH="${L0_DATA_PATH}"
export TIANJI_DAGGER_DATA_PATH="${DAGGER_DATA_PATHS[0]}"
export TIANJI_SFT_DATA_PATH="${L0_DATA_PATH}"
export TIANJI_SFT_NORM_STATS_PATH="${NORM_STATS_FILE}"

echo "============================================================"
echo "RLinf H100 Pi0.5 L0+DAgger Co-Training (${NUM_NODES} node(s) / ${WORLD_SIZE} GPUs)"
echo "  Config       : ${CONFIG_NAME}"
echo "  RAY_ADDRESS  : ${RAY_ADDRESS:-local}"
echo "  Batch Size   : mbs=${MICRO_BATCH_SIZE}, gbs=${GLOBAL_BATCH_SIZE} (grad_accum=$(( GLOBAL_BATCH_SIZE / (WORLD_SIZE * MICRO_BATCH_SIZE) )))"
echo "  FSDP Shard   : ${FSDP_SHARDING} | USE_SHM_DATA=${USE_SHM_DATA}"
echo "  NormStats    : ${NORM_STATS_FILE} | anchor_gripper=${ANCHOR_GRIPPER_QUANTILES} | weighted_indices=${USE_WEIGHTED_FRAME_INDICES}"
echo "  Compile/SDP  : TORCH_COMPILE=${TORCH_COMPILE} | RLINF_COMPILE_MODE=${RLINF_COMPILE_MODE:-none} | RLINF_CG_FSDP_FIX=${RLINF_CG_FSDP_FIX:-off} | RLINF_NO_CUDNN_SDP=${RLINF_NO_CUDNN_SDP:-0}"
echo "  Inductor Dir : ${TORCHINDUCTOR_CACHE_DIR:-default}"
echo "  Run Dir      : ${RUN_DIR}"
echo "============================================================"

cd "${RLINF_ROOT}"
python examples/sft/train_vla_sft.py \
    --config-name "${CONFIG_NAME}" \
    "cluster.num_nodes=${NUM_NODES}" \
    "data.train_data_paths=${L0_DATA_PATH}" \
    "data.dataset_dirs=${HYDRA_DIRS}" \
    "data.dataset_weights=${HYDRA_WEIGHTS}" \
    "data.require_expert_only_flags=${HYDRA_EXPERT}" \
    "actor.model.openpi_data.norm_stats_path=${NORM_STATS_FILE}" \
    "actor.model.model_path=${TIANJI_PI05_BASE_PATH}" \
    "actor.micro_batch_size=${MICRO_BATCH_SIZE}" \
    "actor.global_batch_size=${GLOBAL_BATCH_SIZE}" \
    "actor.optim.lr=${LR}" \
    "actor.optim.lr_warmup_steps=${WARMUP_STEPS}" \
    "actor.fsdp_config.sharding_strategy=${FSDP_SHARDING}" \
    "actor.model.openpi.torch_compile=${TORCH_COMPILE_HYDRA}" \
    "runner.max_steps=${MAX_STEPS}" \
    "runner.save_interval=${SAVE_INTERVAL}" \
    "runner.logger.log_path=${RUN_DIR}" \
    ${EXTRA_HYDRA_ARGS[@]+"${EXTRA_HYDRA_ARGS[@]}"} \
    2>&1 | tee "${RUN_DIR}/run_embodiment.log"

export_checkpoint_step "${MAX_STEPS}" 0
