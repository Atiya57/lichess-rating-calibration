import numpy as np
import pandas as pd
from scipy.optimize import minimize

df = pd.read_csv("train_blitz.csv")
df["d"] = df.white_elo - df.black_elo            # White's rating minus Black's
df["elo_p"] = 1 / (1 + 10 ** (-df.d / 400))      # Model A: standard Elo formula
y = df.score.values

def log_loss(p, y):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

def brier(p, y):
    return np.mean((p - y) ** 2)

# Model B: logistic with a White-advantage offset (a) and a fitted slope (b)
def nll(params):
    a, b = params
    return log_loss(1 / (1 + np.exp(-(a + b * df.d.values))), y)

res = minimize(nll, [0.0, np.log(10) / 400])
a, b = res.x
df["fit_p"] = 1 / (1 + np.exp(-(a + b * df.d)))

print("Games:", len(df))
print("Average White score:", round(y.mean(), 4))
print("Elo slope would be:", round(np.log(10) / 400, 5), " fitted b:", round(b, 5))
print("Fitted a (White advantage, log-odds):", round(a, 4))
print()
print("Model A (Elo)    log loss", round(log_loss(df.elo_p.values, y), 5),
      " Brier", round(brier(df.elo_p.values, y), 5))
print("Model B (fitted) log loss", round(log_loss(df.fit_p.values, y), 5),
      " Brier", round(brier(df.fit_p.values, y), 5))

# Reliability table: bin by predicted probability, compare to observed score
edges = np.arange(0, 1.0001, 0.05)
df["bin"] = pd.cut(df.elo_p, edges, include_lowest=True)
g = df.groupby("bin", observed=True).agg(
    n=("score", "size"),
    predicted=("elo_p", "mean"),
    observed=("score", "mean"),
    sd=("score", "std"),
).reset_index()
g["ci95"] = 1.96 * g.sd / np.sqrt(g.n)
g = g[g.n >= 100].drop(columns=["sd", "bin"]).round(4)   # skip tiny bins
print()
print(g.to_string(index=False))
g.to_csv("bins_train.csv", index=False)