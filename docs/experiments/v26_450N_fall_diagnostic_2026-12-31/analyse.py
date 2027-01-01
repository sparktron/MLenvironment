"""Summarise rows.json.gz (or the raw chunk directory given as argv[1])."""
import gzip, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
if len(sys.argv) > 1:
    data = defaultdict(list)
    for f in sorted(Path(sys.argv[1]).glob("v2*.json.gz")):
        d = json.loads(gzip.decompress(f.read_bytes()))
        data[f"{d['policy']}_{d['seed']}"] += d["rows"]
else:
    data = json.loads(gzip.decompress((HERE / "rows.json.gz").read_bytes()))
pct = lambda x: round(100 * float(np.mean(x)), 1)
out = {}

for key, rows in data.items():
    policy, seed = key.split("_")
    assert len({r["ep"] for r in rows}) == 100
    # Agreement with the registered evaluation of the same episodes.
    reg = json.loads(gzip.decompress((HERE.parent / "v26_strong_push" / f"seed_{seed}_{policy}_450N.json.gz").read_bytes()))
    reg = {r["seed"]: r["push"]["survived_window"] for r in reg["rows"]}
    ok = [r for r in rows if "excluded" not in r]
    assert all(reg[r["ep"]] == r["own"]["survived"] for r in ok), key
    fell = [r for r in ok if not r["own"]["survived"]]
    out[key] = dict(
        episodes=len(ok), own=pct([r["own"]["survived"] for r in ok]),
        sagittal=pct([r["sagittal"]["survived"] for r in ok]),
        **{f"force_{f}": pct([r[f"force_{f}"] for r in ok]) for f in (225, 300, 375)},
        noisy_mean=pct([np.mean(r["noisy"]) for r in ok]),
        handover={s: pct([r["handover"][s] for r in ok]) for s in ok[0]["handover"]},
        falls=len(fell),
        falls_saved_by_noise=sum(any(r["noisy"]) for r in fell),
        falls_saved_by_handover=sum(any(r["handover"].values()) for r in fell),
        falls_saved_by_either=sum(any(r["noisy"]) or any(r["handover"].values()) for r in fell),
    )

# Mechanics, v25+v26 pooled. Distances are along the push (+ = push direction).
def feats(r):
    d, t = r["own"]["side"], r["own"]["trace"]
    a, b = t[0], t[6]  # before the push; first state after it ends
    touch = [max(d * y for y in x) for x in a["touch_y"] if x]
    near = max(d * y for y in b["feet_y"])
    w = np.sqrt(9.81 / b["com"][2])
    c = d * b["com"][1]
    return dict(
        v_end=d * b["vel"][1], dv=d * (b["vel"][1] - a["vel"][1]), v_before=d * a["vel"][1],
        capture_past_near_foot=c + d * b["vel"][1] / w - near - 0.05,
        foot_reach=near - c, tilt_end=d * b["up_y"], mass=b["mass"],
        support={(True, True): "double", (False, False): "flight"}.get(
            tuple(x is not None for x in a["touch_y"]),
            # right foot sits at -y, so it is the near foot for a -y push
            "near" if (a["touch_y"][0] is not None) == (d < 0) else "far"),
        yaw_30=abs(t[30]["yaw"] - a["yaw"]) if len(t) > 30 else None,
        tilt_30=d * t[30]["up_y"] if len(t) > 30 else None,
        side=d, survived=r["own"]["survived"],
        foot_step=max(d * y for y in t[30]["feet_y"]) - near if len(t) > 30 else None,
        spread_30=abs(t[30]["feet_y"][0] - t[30]["feet_y"][1]) if len(t) > 30 else None,
        fell_toward=(d * t[-1]["up_y"] > 0) if not r["own"]["survived"] else None)

F = [(k, feats(r)) for k, rows in data.items() for r in rows if "excluded" not in r]
mech = {}
for name in ("v_before", "dv", "v_end", "capture_past_near_foot", "foot_reach", "tilt_end", "mass", "yaw_30", "tilt_30", "foot_step", "spread_30"):
    groups = {s: [f[name] for _, f in F if f["survived"] == s and f[name] is not None] for s in (True, False)}
    # Within-run AUC: chance a survivor's value exceeds a faller's, same policy and seed.
    wins = total = 0
    for k in data:
        x = np.array([f[name] for j, f in F if j == k and f["survived"] and f[name] is not None])
        y = np.array([f[name] for j, f in F if j == k and not f["survived"] and f[name] is not None])
        wins += (x[:, None] > y).sum() + 0.5 * (x[:, None] == y).sum(); total += len(x) * len(y)
    mech[name] = dict(survived=round(float(np.mean(groups[True])), 3), fell=round(float(np.mean(groups[False])), 3), auc=round(wins / total, 2))
mech["support"] = {s: [sum(f["survived"] for _, f in F if f["support"] == s), sum(f["support"] == s for _, f in F)] for s in ("double", "flight", "near", "far")}
mech["side"] = {k: {s: [sum(f["survived"] for j, f in F if j == k and f["side"] == s), sum(f["side"] == s for j, f in F if j == k)] for s in (1, -1)} for k in data}
mech["fell_toward_push"] = pct([f["fell_toward"] for _, f in F if f["fell_toward"] is not None])
mech["capture_past_near_foot_share"] = pct([f["capture_past_near_foot"] > 0 for _, f in F])
out["mechanics"] = mech
ok = [r for rows in data.values() for r in rows if "excluded" not in r]
out["by_side"] = {}
for side in (1, -1):
    q = [r for r in ok if r["own"]["side"] == side]
    out["by_side"][side] = dict(
        episodes=len(q), own=pct([r["own"]["survived"] for r in q]), sagittal=pct([r["sagittal"]["survived"] for r in q]),
        **{f"force_{f}": pct([r[f"force_{f}"] for r in q]) for f in (225, 300, 375)},
        handover=pct([v for r in q for v in r["handover"].values()]),
        own_or_any_rescue=pct([r["own"]["survived"] or any(r["noisy"]) or any(r["handover"].values()) for r in q]))
(HERE / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
if len(sys.argv) > 1:
    for rows in data.values():  # keep only the trace samples used above
        for r in rows:
            if "excluded" not in r:
                n = len(r["own"]["trace"])
                r["own"]["trace"] = [x if i in (0, 6, 30, n - 1) else None for i, x in enumerate(r["own"]["trace"])]
                r["sagittal"].pop("trace", None)
    (HERE / "rows.json.gz").write_bytes(gzip.compress(json.dumps(data).encode(), mtime=0))
for k, v in out.items():
    print(k, json.dumps(v))
