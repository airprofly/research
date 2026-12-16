#!/usr/bin/env bash
# Run all TSDBench PatchTST forecasting tasks across two GPUs in parallel.
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

TIMESTAMP="$(date '+%Y-%m-%d %H:%M:%S')"
echo "[suite] start $TIMESTAMP"

run_task() {
  local gpu="$1"
  local exp="$2"
  local dataset="$3"
  local task="$4"
  local max_train="$5"
  local max_val="$6"
  local batch_size="$7"

  echo "[suite] GPU${gpu} START ${exp} $(date '+%Y-%m-%d %H:%M:%S')"
  CUDA_VISIBLE_DEVICES="$gpu" uv run python run.py mode=train \
    data=tsdbench \
    "data.dataset=${dataset}" \
    "data.task=${task}" \
    "data.max_train_samples=${max_train}" \
    "data.max_val_samples=${max_val}" \
    "data.batch_size=${batch_size}" \
    trainer.epochs=100 \
    trainer.patience=10 \
    trainer.use_amp=false \
    "exp_name=${exp}"

  local ckpt
  ckpt="$(ls -t "outputs/${exp}"/*/checkpoints/*_best.pt | head -n 1)"
  echo "[suite] GPU${gpu} CKPT ${ckpt}"

  CUDA_VISIBLE_DEVICES="$gpu" uv run python run.py mode=eval \
    "load_checkpoint_path=${ckpt}" \
    data=tsdbench \
    "data.dataset=${dataset}" \
    "data.task=${task}" \
    "data.batch_size=${batch_size}" \
    trainer.use_amp=false \
    "exp_name=${exp}_eval"
  echo "[suite] GPU${gpu} DONE ${exp} $(date '+%Y-%m-%d %H:%M:%S')"
}

run_gpu0() {
  run_task 0 tsdbench_LargeST LargeST traffic_flow_forecasting 100000 100000 128
  run_task 0 tsdbench_M5 M5 episode_unit_sales_forecasting 100000 100000 128
  run_task 0 tsdbench_Store_Sales Store_Sales sales_flow_forecasting 100000 0 128
  run_task 0 tsdbench_METR-LA METR-LA traffic_speed_forecasting 20000 6000 32
  run_task 0 tsdbench_Mosqlimate_Dengue Mosqlimate_Dengue cases_log_forecasting 0 0 128
}

run_gpu1() {
  run_task 1 tsdbench_SDWPF SDWPF sdwpf_power_forecasting 15000 8000 32
  run_task 1 tsdbench_Terra Terra precipitation_forecasting 100000 100000 128
  run_task 1 tsdbench_Climateset_500km Climateset_500km climate_response_forecasting 150000 0 128
  run_task 1 tsdbench_TaxiBJ TaxiBJ multi_step_traffic_forecasting 40000 30000 64
  run_task 1 tsdbench_US_Covid_Google US_Covid_Google weekly_cases_forecasting 0 0 128
}

run_gpu0 > outputs/tsdbench_suite_gpu0.log 2>&1 &
pid0=$!
run_gpu1 > outputs/tsdbench_suite_gpu1.log 2>&1 &
pid1=$!

status=0
wait "$pid0" || status=1
wait "$pid1" || status=1
echo "[suite] finished status=${status} $(date '+%Y-%m-%d %H:%M:%S')"
exit "$status"
