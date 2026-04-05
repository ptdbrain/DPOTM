@echo off
setlocal EnableDelayedExpansion

call :run_case "WOS_vocab_10k" "ntm-dpo-con" "100.0" "results\ECRTM\WOS_vocab_10k\100.0-500-2026-02-26_11-30-31\base_content" "0.0" "20.0"
call :run_case "WOS_vocab_10k" "ntm-dpo-con" "100.0" "results\ECRTM\WOS_vocab_10k\100.0-500-2026-02-26_11-30-31\base_content" "40.0" "0.0"

echo All 4 runs completed.
endlocal
exit /b 0

:run_case
set "DATASET=%~1"
set "WANDB_PRJ=%~2"
set "WEIGHT_ECR=%~3"
set "ARTIFACT_DIR=%~4"
set "DPO_WEIGHT=%~5"
set "CONTRASTIVE_WEIGHT=%~6"

echo [RUN] dataset=!DATASET! dpo_weight=!DPO_WEIGHT! contrastive_weight=!CONTRASTIVE_WEIGHT!

python main.py ^
  --dataset !DATASET! ^
  --model ECRTM ^
  --num_topics 50 ^
  --dropout 0.2 ^
  --weight_ECR !WEIGHT_ECR! ^
  --use_pretrainWE ^
  --wandb_prj !WANDB_PRJ! ^
  --epochs 500 ^
  --batch_size 200 ^
  --lr 0.002 ^
  --device cpu ^
  --seed 0 ^
  --lr_scheduler StepLR ^
  --lr_step_size 125 ^
  --freeze_we_epoch -1 ^
  --enable_update ^
  --update_start_epoch 350 ^
  --update_only ^
  --update_dir "!ARTIFACT_DIR!" ^
  --update_llm_model gpt-4o ^
  --dpo_topic_filter none ^
  --dpo_weight !DPO_WEIGHT! ^
  --dpo_alpha 1.0 ^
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
  echo [ERROR] Failed dataset=!DATASET! dpo_weight=!DPO_WEIGHT! contrastive_weight=!CONTRASTIVE_WEIGHT!
  exit /b 1
)

goto :eof
