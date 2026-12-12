import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

df = pd.read_csv("train_blitz.csv")
d = (df.white_elo - df.black_elo).values.astype(float)
y = df.score.values

def log_loss(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

def brier(p):
    return float(np.mean((p - y) ** 2))

elo_slope = np.log(10) / 400
elo_p = expit(elo_slope * d)            # same as 1 / (1 + 10^(-d/400))

res = minimize(lambda t: log_loss(expit(t[0] + t[1] * d)), [0.0, elo_slope])
a, b = float(res.x[0]), float(res.x[1])
fit_p = expit(a + b * d)

def reliability(p):
    edges = np.arange(0, 1.0001, 0.05)
    t = pd.DataFrame({"p": p, "y": y, "bin": pd.cut(p, edges, include_lowest=True)})
    t = t.groupby("bin", observed=True).agg(
        n=("y", "size"), predicted=("p", "mean"),
        observed=("y", "mean"), sd=("y", "std")).reset_index()
    t["ci95"] = 1.96 * t.sd / np.sqrt(t.n)
    t = t[t.n >= 100]
    return [{"n": int(r.n), "predicted": round(float(r.predicted), 4),
             "observed": round(float(r.observed), 4),
             "ci95": round(float(r.ci95), 4)} for r in t.itertuples()]

# Observed score by rating gap (for the website slider)
g = pd.DataFrame({"gap": np.clip(np.round(d / 50) * 50, -600, 600),
                  "y": y, "elo": elo_p, "fit": fit_p})
g = g.groupby("gap").agg(n=("y", "size"), observed=("y", "mean"),
                         elo=("elo", "mean"), fit=("fit", "mean")).reset_index()
g = g[g.n >= 100]
by_gap = [{"gap": int(r.gap), "n": int(r.n), "observed": round(float(r.observed), 4),
           "elo": round(float(r.elo), 4), "fit": round(float(r.fit), 4)}
          for r in g.itertuples()]

out = {
    "meta": {
        "games": int(len(df)),
        "avg_white_score": round(float(y.mean()), 4),
        "elo_slope": round(float(elo_slope), 5),
        "fit_a": round(a, 4),
        "fit_b": round(b, 5),
        "logloss_elo": round(log_loss(elo_p), 5),
        "logloss_fit": round(log_loss(fit_p), 5),
        "brier_elo": round(brier(elo_p), 5),
        "brier_fit": round(brier(fit_p), 5),
    },
    "elo_reliability": reliability(elo_p),
    "fit_reliability": reliability(fit_p),
    "by_gap": by_gap,
}

with open("data.json", "w") as f:
    json.dump(out, f)

print(out["meta"])
print()
print("Model B reliability (predicted vs observed):")
for r in out["fit_reliability"]:
    print(r)
print()
print("data.json size:", len(json.dumps(out)), "bytes")