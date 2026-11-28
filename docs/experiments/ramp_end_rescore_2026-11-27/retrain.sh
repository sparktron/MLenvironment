#!/usr/bin/env bash
# Retrain v10_stance_duty and walker_low_velocity_candidate from scratch
# (seeds 21-25, 10M steps, 24 envs, one seed at a time), then evaluate them on
# the registered v14 conditions at the ramp's end target (1 m/s).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=scripts
D=docs/experiments/ramp_end_rescore_2026-11-27

# Wait for the v9 rescore batch so training gets the cores.
while pgrep -f "walker_v14_evaluation.py --seed|walker_forced_lift.py --seed" >/dev/null; do
  sleep 60
done

echo "retrain start $(date -Is) commit $(git rev-parse --short HEAD)" >> "$D/run.txt"
for config in walker_reward_v10_stance_duty walker_low_velocity_candidate; do
  python -m rl_framework.cli.main multi-seed --config-name "$config" \
    --seeds 21,22,23,24,25 --max-workers 1 > "$D/train_$config.log" 2>&1
  echo "trained $config $(date -Is)" >> "$D/run.txt"
done

pids=()
for s in 21 22 23 24 25; do
  python scripts/walker_v14_evaluation.py --seed "$s" --episodes 100 \
    --policies v10,lowvel --out "$D/v14eval_retrain_seed_$s.json" \
    > "$D/v14eval_retrain_seed_$s.log" 2>&1 &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
echo "retrain eval done $(date -Is)" >> "$D/run.txt"
