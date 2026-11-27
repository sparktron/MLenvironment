# v14 Step 0 repeated-push telemetry

Each `seed_*.json` retains the effective configuration, evaluation code
revision, checkpoint hash, software versions and 100 episode records.
`summary.json` contains counts, pooled bootstrap intervals and the registered
classification. The experiment ledger records the interpretation.

From the repository root, activate `.venv/` and run the following with the
v9 final checkpoints and their VecNormalize sidecars in `outputs/`:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=outputs/_reports/v14_step0_2026-11-27
for seed in 21 22 23 24 25; do
    python scripts/walker_push_step0.py --seed "$seed" --out "$out"
done
python scripts/walker_push_step0.py --out "$out"
```

The recorded run used five CPU processes, one per checkpoint. Each process
uses one local evaluation worker and the same set of environment seeds as the
transfer suite, checkpoint seed through checkpoint seed plus 99. The policy's
stochastic sampling stream is seeded once using the checkpoint seed. Batch
size and episode order can change stochastic actions relative to a historical
parallel transfer-suite run.

Steps are one-based. The push at step 121 has lag zero on step 121. The timing
test uses falls on steps 121–720. The primary direction score uses all falls
after a push began and compares the negative sign of terminal body roll with
the world-y sign of the last push. Positive roll tilts the torso toward
body −y. Two sensitivity summaries use the eligible-cycle subset and the
world-y component of the torso's up vector, respectively. Yaw change is the
wrapped terminal-minus-reset difference in radians. Bootstrap intervals use
10,000 draws of whole episodes pooled across checkpoints, with RNG seed 0.
