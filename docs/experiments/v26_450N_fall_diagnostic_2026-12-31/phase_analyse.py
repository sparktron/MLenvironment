"""Pool phase.py chunks. argv: chunk directories -> phase_rows.json.gz; no argv re-reads it."""
import gzip, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
store = HERE / "phase_rows.json.gz"
if len(sys.argv) > 1:
    rows = []
    for d in sys.argv[1:]:
        for f in sorted(Path(d).glob("*v2*.json.gz")):
            x = json.loads(gzip.decompress(f.read_bytes()))
            mode = f.name.split("_")[0] if f.name[0] != "v" else "own"
            rows += [dict(r, policy=x["policy"], seed=x["seed"], mode=mode) for r in x["rows"]]
    store.write_bytes(gzip.compress(json.dumps(rows).encode(), mtime=0))
rows = json.loads(gzip.decompress(store.read_bytes()))
ref = json.loads(gzip.decompress((HERE / "rows.json.gz").read_bytes()))
own = {(k, r["ep"]): r["own"] for k, v in ref.items() for r in v if "own" in r}
same = [r["survived"] == own[f"{r['policy']}_{r['seed']}", r["ep"]]["survived"] for r in rows
        if r["mode"] == "own" and r["offset"] == 0 and r["side"] == own[f"{r['policy']}_{r['seed']}", r["ep"]]["side"]]
assert all(same), "offset 0 must reproduce the registered push"


def rate(**where):
    q = [r["survived"] for r in rows if all(r[k] == v for k, v in where.items())]
    return [round(100 * float(np.mean(q)), 1), len(q)] if q else None


early = range(40001, 40011)
out = {"offset0_reproduced": len(same), "by_offset": {}, "by_policy": {}, "pooled": {}}
for o in sorted({r["offset"] for r in rows}):
    out["by_offset"][o] = {f"{m}_{s:+d}": rate(mode=m, offset=o, side=s) for m in ("own", "switch", "mirror") for s in (1, -1)}
for p in ("v25", "v26"):
    for seed in range(21, 26):
        out["by_policy"][f"{p}_{seed}"] = {f"{m}_{s:+d}": rate(mode=m, policy=p, seed=seed, side=s) for m in ("own", "mirror", "switch") for s in (1, -1)}
    out["pooled"][p] = {f"{m}_{s:+d}": rate(mode=m, policy=p, side=s) for m in ("own", "mirror", "switch") for s in (1, -1)}
# Paired bound: pick own or mirrored controller per push side, same 10 episodes.
rows = [r for r in rows if r["ep"] in early]
for p in ("v25", "v26"):
    for seed in range(21, 26):
        b = {m: {s: rate(mode=m, policy=p, seed=seed, side=s)[0] for s in (1, -1)} for m in ("own", "switch")}
        out["by_policy"][f"{p}_{seed}"]["first10_own"] = round((b["own"][1] + b["own"][-1]) / 2, 1)
        out["by_policy"][f"{p}_{seed}"]["first10_own_good_side_mirrored_bad_side"] = (
            round(max((b["own"][-1] + b["switch"][1]) / 2, (b["own"][1] + b["switch"][-1]) / 2), 1))
(HERE / "phase_summary.json").write_text(json.dumps(out, indent=1) + "\n")
for k, v in out.items():
    print(k); [print(" ", a, json.dumps(b)) for a, b in v.items()] if isinstance(v, dict) else print(" ", v)
