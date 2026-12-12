import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

def load(path):
    df = pd.read_csv(path)
    return (df.white_elo - df.black_elo).values.astype(float), df.score.values

d_tr, y_tr = load("train_blitz.csv")
d_te, y_te = load("LOCKED/test_blitz.csv")      # the locked January file

elo_slope = np.log(10) / 400

def score(p, y):
    """log10 likelihood per game (higher is better)"""
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(np.mean(y * np.log10(p) + (1 - y) * np.log10(1 - p)))

# Refit Model B on DECEMBER ONLY (same as before). January is never used for fitting.
res = minimize(lambda t: -score(expit(t[0] + t[1] * d_tr), y_tr), [0.0, elo_slope])
a, b = float(res.x[0]), float(res.x[1])

def reliability(p, y):
    edges = np.arange(0, 1.0001, 0.05)
    t = pd.DataFrame({"p": p, "y": y, "bin": pd.cut(p, edges, include_lowest=True)})
    t = t.groupby("bin", observed=True).agg(
        n=("y", "size"), predicted=("p", "mean"),
        observed=("y", "mean"), sd=("y", "std")).reset_index()
    t["ci95"] = 1.96 * t.sd / np.sqrt(t.n)
    t = t[t.n >= 100]
    gaps = (t.observed - t.predicted).abs()
    avg = float((t.n * gaps).sum() / t.n.sum())
    rows = [{"n": int(r.n), "predicted": round(float(r.predicted), 4),
             "observed": round(float(r.observed), 4),
             "ci95": round(float(r.ci95), 4)} for r in t.itertuples()]
    return rows, avg, float(gaps.max())

out = {"meta": {"fit_a": a, "fit_b": b, "games_test": int(len(y_te))}}
summary = {}
for split, d, y in [("december", d_tr, y_tr), ("january", d_te, y_te)]:
    for name, p in [("elo", expit(elo_slope * d)), ("fit", expit(a + b * d))]:
        rows, avg, big = reliability(p, y)
        summary[(split, name)] = {"score": score(p, y), "avg_gap": avg, "largest_gap": big}
        if split == "january":
            out["jan_" + name + "_reliability"] = rows

out["summary"] = {f"{s}_{m}": {k: round(v, 5) for k, v in vals.items()}
                  for (s, m), vals in summary.items()}

jan_fit, jan_elo = summary[("january", "fit")], summary[("january", "elo")]
dec_fit = summary[("december", "fit")]
out["predictions"] = {
    "model_B_beats_model_A_on_score": jan_fit["score"] > jan_elo["score"],
    "model_B_avg_gap_under_1_point": jan_fit["avg_gap"] < 0.01,
    "model_B_avg_gap_bigger_than_december": jan_fit["avg_gap"] > dec_fit["avg_gap"],
}

with open("test_results.json", "w") as f:
    json.dump(out, f)

print("Fitted on December: a =", round(a, 4), " b =", round(b, 5))
print("January games:", len(y_te))
print()
for split in ["december", "january"]:
    for name in ["elo", "fit"]:
        s = summary[(split, name)]
        print(f"{split:9s} {'Model A' if name == 'elo' else 'Model B'}:",
              f"score {s['score']:.5f}",
              f"avg gap {100 * s['avg_gap']:.2f} pts",
              f"largest gap {100 * s['largest_gap']:.2f} pts")
print()
for k, v in out["predictions"].items():
    print(k, "->", v)