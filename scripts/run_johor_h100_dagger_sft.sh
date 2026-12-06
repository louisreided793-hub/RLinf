#!/usr/bin/env bash
# End-to-end Johor 8xH100 RLinf Pi0.5 Mixed L0_v2 + DAgger Co-Training & Checkpoint Export.
#
# Confirmed Default Recipe:
#   1. Initialize fresh from $TIANJI_PI05_BASE_PATH (/vePFS/gary/checkpoints/pi05_base_openpi).
#   2. Compute unified weighted 5000-bin norm_stats.json + merged prompts.json across
#      0.65 L0_v2 + 0.35 DAgger (unless --freeze-norm-stats is explicitly passed for warm-start).
#   3. Run 8xH100 FSDP (shard_grad_op, gbs=64, 60k steps) via examples/sft/train_vla_sft.py.
#   4. Export saved global_step_* checkpoints via sft_to_openpi AND attach norm_stats.json +
#      prompts.json so LoopSim tools/sim_inference.py loads them with zero extra setup.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RLINF_ROOT="${RLINF_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
LOOPSIM_ROOT="${LOOPSIM_ROOT:-/vePFS/gary/code/LoopSim}"
CONDA_SH="${CONDA_SH:-/vePFS/gary/miniconda3/etc/profile.d/conda.sh}"

L0_DATA_PATH="${TIANJI_L0_DATA_PATH:-}"
L0_WEIGHT="0.65"
DAGGER_DATA_PATHS=()
DAGGER_WEIGHT="0.35"
FREEZE_NORM_STATS=""
PRETRAINED_MODEL=""
RUN_DIR=""
MAX_STEPS="60000"
SAVE_INTERVAL="15000"
MICRO_BATCH_SIZE="8"
GLOBAL_BATCH_SIZE="64"
LR="2.5e-5"
WARMUP_STEPS="1000"
EXPORT_ONLY_STEP=""
EXTRA_HYDRA_ARGS=()

usage() {
    cat <<EOF
Usage:
  $(basename "$0") --l0 <L0_PI05_V30_DIR> --dagger <DAGGER_PI05_V30_DIR> [options] [-- hydra_overrides...]

Options:
  --l0 <DIR>                   Nominal L0_v2 pi05_subtask_v30 directory on /vePFS/gary/data
  --l0-weight <FLOAT>          L0 sampling weight (default: ${L0_WEIGHT})
  --dagger <DIR>               DAgger pi05_subtask_v30 directory (repeatable; splits --dagger-weight)
  --dagger-weight <FLOAT>      Total DAgger sampling weight (default: ${DAGGER_WEIGHT})
  --pretrained <DIR>           Override model_path (default: \$TIANJI_PI05_BASE_PATH = pi05_base_openpi)
  --freeze-norm-stats <JSON>   Freeze an existing norm_stats.json instead of recomputing mixture stats
  --run-dir <DIR>              Run output root (default: /vePFS/gary/runs/<timestamp>-tianji-pi05-dagger)
  --max-steps <N>              Total training steps (default: ${MAX_STEPS})
  --save-interval <N>          Save interval steps (default: ${SAVE_INTERVAL})
  --lr <FLOAT>                 Peak learning rate (default: ${LR})
  --warmup-steps <N>           Warmup steps (default: ${WARMUP_STEPS})
  --export-step <N>            Skip training and only run sft_to_openpi export for global_step_<N>
  -h, --help                   Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --l0) L0_DATA_PATH="$2"; shift 2 ;;
        --l0-weight) L0_WEIGHT="$2"; shift 2 ;;
        --dagger) DAGGER_DATA_PATHS+=("$2"); shift 2 ;;
        --dagger-weight) DAGGER_WEIGHT="$2"; shift 2 ;;
        --pretrained) PRETRAINED_MODEL="$2"; shift 2 ;;
        --freeze-norm-stats) FREEZE_NORM_STATS="$2"; shift 2 ;;
        --run-dir) RUN_DIR="$2"; shift 2 ;;
        --max-steps) MAX_STEPS="$2"; shift 2 ;;
        --save-interval) SAVE_INTERVAL="$2"; shift 2 ;;
        --lr) LR="$2"; shift 2 ;;
        --warmup-steps) WARMUP_STEPS="$2"; shift 2 ;;
        --export-step) EXPORT_ONLY_STEP="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        --) shift; EXTRA_HYDRA_ARGS+=("$@"); break ;;
        *) EXTRA_HYDRA_ARGS+=("$1"); shift ;;
    esac
done

if [[ -f "${CONDA_SH}" ]]; then
    # shellcheck disable=SC1090
    source "${CONDA_SH}"
    conda activate rlinf-pi05
fi

export TIANJI_PI05_BASE_PATH="${PRETRAINED_MODEL:-${TIANJI_PI05_BASE_PATH:-/vePFS/gary/checkpoints/pi05_base_openpi}}"

if [[ -z "${RUN_DIR}" ]]; then
    RUN_DIR="/vePFS/gary/runs/$(date +%Y%m%d-%H%M%S)-tianji-pi05-dagger"
fi
mkdir -p "${RUN_DIR}"

NORM_STATS_FILE="${RUN_DIR}/norm_stats.json"
PROMPTS_FILE="${RUN_DIR}/prompts.json"

export_checkpoint_step() {
    local step_num="$1"
    local exp_name="tianji_joint_dagger_sft_openpi_pi05"
    local step_dir="${RUN_DIR}/${exp_name}/checkpoints/global_step_${step_num}"
    if [[ ! -d "${step_dir}" ]]; then
        step_dir="${RUN_DIR}/checkpoints/global_step_${step_num}"
    fi
    if [[ ! -d "${step_dir}" ]]; then
        echo "[warn] Checkpoint directory not found for step ${step_num}: ${step_dir}" >&2
        return 1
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
    export_checkpoint_step "${EXPORT_ONLY_STEP}"
    exit 0
fi

if [[ -z "${L0_DATA_PATH}" || ${#DAGGER_DATA_PATHS[@]} -eq 0 ]]; then
    echo "ERROR: Both --l0 <DIR> and at least one --dagger <DIR> are required." >&2
    usage >&2
    exit 2
fi

if [[ -f "${LOOPSIM_ROOT}/tools/audit_pi05_sft_dataset.py" ]]; then
    echo "[audit] Auditing L0 & DAgger datasets via LoopSim audit_pi05_sft_dataset.py..."
    PYTHONPATH="${LOOPSIM_ROOT}" python "${LOOPSIM_ROOT}/tools/audit_pi05_sft_dataset.py" "${L0_DATA_PATH}"
    for d_dir in "${DAGGER_DATA_PATHS[@]}"; do
        PYTHONPATH="${LOOPSIM_ROOT}" python "${LOOPSIM_ROOT}/tools/audit_pi05_sft_dataset.py" "${d_dir}" --expect-mode expert_only
    done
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

python "${RLINF_ROOT}/rlinf/data/datasets/multi_source_lerobot_v3.py" \
    --dataset-dirs "${ALL_DIRS[@]}" \
    --dataset-weights "${ALL_WEIGHTS[@]}" \
    --out-norm-stats "${NORM_STATS_FILE}" \
    --out-prompts "${PROMPTS_FILE}"

if [[ -n "${FREEZE_NORM_STATS}" ]]; then
    cp -f "${FREEZE_NORM_STATS}" "${NORM_STATS_FILE}"
    echo "[norm_stats] Frozen norm_stats copied from ${FREEZE_NORM_STATS} -> ${NORM_STATS_FILE}"
fi

HYDRA_DIRS="$(python -c "import json, sys; print(json.dumps(sys.argv[1:]))" "${ALL_DIRS[@]}")"
HYDRA_WEIGHTS="[$(IFS=,; echo "${ALL_WEIGHTS[*]}")]"
HYDRA_EXPERT="[$(IFS=,; echo "${REQ_EXPERT_FLAGS[*]}")]"

export EMBODIED_PATH="${RLINF_ROOT}/examples/sft"
export TIANJI_RUN_DIR="${RUN_DIR}"
export TIANJI_L0_DATA_PATH="${L0_DATA_PATH}"
export TIANJI_SFT_NORM_STATS_PATH="${NORM_STATS_FILE}"

cd "${RLINF_ROOT}"
python examples/sft/train_vla_sft.py \
    --config-name tianji_joint_dagger_sft_openpi_pi05 \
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
    actor.fsdp_config.sharding_strategy=shard_grad_op \
    actor.model.openpi.torch_compile=false \
    "runner.max_steps=${MAX_STEPS}" \
    "runner.save_interval=${SAVE_INTERVAL}" \
    "runner.logger.log_path=${RUN_DIR}" \
    "${EXTRA_HYDRA_ARGS[@]}"

export_checkpoint_step "${MAX_STEPS}"
