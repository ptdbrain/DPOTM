#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON_BIN="/mnt/d/App/Anaconda/Miniconda/envs/dpotm/python.exe"

# Each model will run with ALL num_topics below.
MODELS=( NSTM )
NUM_TOPICS_LIST=(25 50 75 100)

# =========================
# Common arguments (edit here)
# =========================
DATASET="20NG"
PLM_MODEL="all-mpnet-base-v2"
WANDB_PRJ="baselines"

NUM_GROUPS=20
DROPOUT=0.2
HIDDEN_DIM_1=384
HIDDEN_DIM_2=384
THETA_TEMP=1.0
DT_ALPHA=3.0
TW_ALPHA=2.0
WEIGHT_GR=1.0
ALPHA_GR=5.0
WEIGHT_INFONCE=50.0
BETA_TEMP=0.2
WEIGHT_ECR=150.0

EPOCHS=500
BATCH_SIZE=200
LR=0.002
DEVICE="cpu"
SEED=0
LR_SCHEDULER="StepLR"
LR_STEP_SIZE=125

DPO_LLM_MODEL="gpt-4o"

# Optional flags: 0 = off, 1 = on
USE_PRETRAIN_WE=1
TUNE_SVM=1
ENABLE_LLM_EVAL=1

COMMON_ARGS=(
  --dataset "${DATASET}"
  --plm_model "${PLM_MODEL}"
  --wandb_prj "${WANDB_PRJ}"
  --num_groups "${NUM_GROUPS}"
  --dropout "${DROPOUT}"
  --hidden_dim_1 "${HIDDEN_DIM_1}"
  --hidden_dim_2 "${HIDDEN_DIM_2}"
  --theta_temp "${THETA_TEMP}"
  --DT_alpha "${DT_ALPHA}"
  --TW_alpha "${TW_ALPHA}"
  --weight_GR "${WEIGHT_GR}"
  --alpha_GR "${ALPHA_GR}"
  --weight_InfoNCE "${WEIGHT_INFONCE}"
  --beta_temp "${BETA_TEMP}"
  --weight_ECR "${WEIGHT_ECR}"
  --epochs "${EPOCHS}"
  --batch_size "${BATCH_SIZE}"
  --lr "${LR}"
  --device "${DEVICE}"
  --seed "${SEED}"
  --lr_scheduler "${LR_SCHEDULER}"
  --lr_step_size "${LR_STEP_SIZE}"
  --dpo_llm_model "${DPO_LLM_MODEL}"
)

if [[ "${USE_PRETRAIN_WE}" -eq 1 ]]; then
  COMMON_ARGS+=(--use_pretrainWE)
fi
if [[ "${TUNE_SVM}" -eq 1 ]]; then
  COMMON_ARGS+=(--tune_SVM)
fi
if [[ "${ENABLE_LLM_EVAL}" -eq 1 ]]; then
  COMMON_ARGS+=(--enable_llm_eval)
fi

for model in "${MODELS[@]}"; do
  for k in "${NUM_TOPICS_LIST[@]}"; do
    cmd=("${PYTHON_BIN}" "main.py" "--model" "${model}" "--num_topics" "${k}" "${COMMON_ARGS[@]}")
    echo ">>> Running: model=${model}, num_topics=${k}"
    echo ">>> Command: ${cmd[*]}"
    "${cmd[@]}"
  done
done
