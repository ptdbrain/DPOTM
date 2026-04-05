@echo off
setlocal EnableDelayedExpansion

set "DATASET=20NG"
set "TOPICS=50"
set "WEIGHT_ECR=120.0"
set "ARTIFACT_DIR=results\ECRTM\20NG\50\120.0-500-2026-02-24_00-51-31\base_content"

set "SWEEP_WEIGHTS=10 20 30 40 50"
set "FIXED_DPO_WEIGHT=30"
set "FIXED_CONTRASTIVE_WEIGHT=20"
set "DPO_ALPHAS=1.0"
set "TOPIC_FILTERS=none"

for %%F in (%TOPIC_FILTERS%) do (
  for %%A in (%DPO_ALPHAS%) do (
    rem Group 1: DPO fixed + Contrastive sweep
    for %%C in (%SWEEP_WEIGHTS%) do (
      call :run_case "%%F" "%FIXED_DPO_WEIGHT%" "%%A" "%%C"
      if errorlevel 1 exit /b 1
    )
    rem Group 2: Contrastive fixed + DPO sweep
    for %%W in (%SWEEP_WEIGHTS%) do (
      call :run_case "%%F" "%%W" "%%A" "%FIXED_CONTRASTIVE_WEIGHT%"
      if errorlevel 1 exit /b 1
    )
  )
)

echo Grid search completed.
endlocal
exit /b 0

:run_case
set "FILTER=%~1"
set "DPO_WEIGHT=%~2"
set "DPO_ALPHA=%~3"
set "CONTRASTIVE_WEIGHT=%~4"

if "!DPO_WEIGHT!"=="30" if "!CONTRASTIVE_WEIGHT!"=="20" (
  echo [SKIP] Existing run: filter=!FILTER! dpo_weight=!DPO_WEIGHT! dpo_alpha=!DPO_ALPHA! contrastive_weight=!CONTRASTIVE_WEIGHT!
  goto :eof
)

echo [RUN] filter=!FILTER! dpo_weight=!DPO_WEIGHT! dpo_alpha=!DPO_ALPHA! contrastive_weight=!CONTRASTIVE_WEIGHT!

python main.py ^
  --dataset %DATASET% ^
  --model ECRTM ^
  --num_topics %TOPICS% ^
  --dropout 0.2 ^
  --weight_ECR %WEIGHT_ECR% ^
  --use_pretrainWE ^
  --wandb_prj ntm-dpo-con ^
  --epochs 500 ^
  --batch_size 200 ^
  --lr 0.002 ^
  --device cpu ^
  --seed 0 ^
  --lr_scheduler StepLR ^
  --lr_step_size 125 ^
  --enable_update ^
  --update_only ^
  --update_dir "%ARTIFACT_DIR%" ^
  --update_start_epoch 350 ^
  --update_llm_model gpt-4o ^
  --dpo_topic_filter !FILTER! ^
  --dpo_weight !DPO_WEIGHT! ^
  --dpo_alpha !DPO_ALPHA! ^
  --contrastive_weight !CONTRASTIVE_WEIGHT! ^
  --contrastive_ramp_epochs 0 ^
  --contrastive_topk 2 ^
  --contrastive_temperature 0.5 ^
  --contrastive_queue_size 0 ^
  --contrastive_doc_encoder BAAI/bge-small-en-v1.5 ^
  --contrastive_loss_type supcon ^
  --doc_embedding_source rebuild_from_text ^
  --enable_llm_eval

if errorlevel 1 (
  echo [ERROR] Failed at filter=!FILTER! dpo_weight=!DPO_WEIGHT! dpo_alpha=!DPO_ALPHA! contrastive_weight=!CONTRASTIVE_WEIGHT!
  exit /b 1
)

goto :eof
