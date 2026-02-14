@echo off
setlocal EnableExtensions EnableDelayedExpansion

cd /d "%~dp0"

REM ========= Config =========
set "PYTHON=python"
set "DRY_RUN=0"
set "STOP_ON_ERROR=0"

set "DATASET_LIST=BBC_new WOS_vocab_5k "
set "NUM_TOPICS_LIST= 50 75"
set "WEIGHT_ECR_LIST=120.0 150.0 200.0"
set "DPO_START_LIST=250 300 350 400"
set "DPO_ALPHA_LIST=0.5 1 1.5 2 "
set "DPO_WEIGHT_LIST= 5 10.0 15.0 20"

set "EPOCHS=500"
set "DPO_TOPIC_FILTER=cv_below_avg"
set "DPO_LLM_MODEL=gpt-4o"
set "DEVICE=cpu"
set "ENABLE_WANDB=1"
set "WANDB_PRJ=SAE_TM"
REM ==========================

set "WANDB_ARGS="
if "%ENABLE_WANDB%"=="1" (
  set "WANDB_ARGS=--wandb_prj %WANDB_PRJ%"
)

set /a TOTAL=0
for %%D in (%DATASET_LIST%) do (
  for %%T in (%NUM_TOPICS_LIST%) do (
    for %%W in (%WEIGHT_ECR_LIST%) do (
      for %%S in (%DPO_START_LIST%) do (
        for %%A in (%DPO_ALPHA_LIST%) do (
          for %%P in (%DPO_WEIGHT_LIST%) do (
            set /a TOTAL+=1
          )
        )
      )
    )
  )
)

echo Total runs: %TOTAL%
echo.

set /a IDX=0
set /a FAIL=0

for %%D in (%DATASET_LIST%) do (
  for %%T in (%NUM_TOPICS_LIST%) do (
    for %%W in (%WEIGHT_ECR_LIST%) do (
      for %%S in (%DPO_START_LIST%) do (
        for %%A in (%DPO_ALPHA_LIST%) do (
          for %%P in (%DPO_WEIGHT_LIST%) do (
            set /a IDX+=1

            echo [!IDX!/%TOTAL%] dataset=%%D num_topics=%%T weight_ECR=%%W dpo_start=%%S dpo_alpha=%%A dpo_weight=%%P

            if "%DRY_RUN%"=="1" (
              echo python main.py --model ECRTM --dataset %%D --num_topics %%T --epochs %EPOCHS% --weight_ECR %%W --use_pretrainWE --enable_dpo --dpo_start_epoch %%S --dpo_weight %%P --dpo_alpha %%A --dpo_topic_filter %DPO_TOPIC_FILTER% --dpo_llm_model %DPO_LLM_MODEL% --device %DEVICE% %WANDB_ARGS%
            ) else (
              call %PYTHON% main.py --model ECRTM --dataset %%D --num_topics %%T --epochs %EPOCHS% --weight_ECR %%W --use_pretrainWE --enable_dpo --dpo_start_epoch %%S --dpo_weight %%P --dpo_alpha %%A --dpo_topic_filter %DPO_TOPIC_FILTER% --dpo_llm_model %DPO_LLM_MODEL% --device %DEVICE% %WANDB_ARGS%
              set "RC=!ERRORLEVEL!"
              if not "!RC!"=="0" (
                set /a FAIL+=1
                echo FAILED with exit code !RC!
                if "%STOP_ON_ERROR%"=="1" (
                  echo Stop on first error.
                  goto :done
                )
              )
            )

            echo.
          )
        )
      )
    )
  )
)

:done
echo Finished. Failed runs: %FAIL% / %TOTAL%
if not "%FAIL%"=="0" exit /b 1
exit /b 0
