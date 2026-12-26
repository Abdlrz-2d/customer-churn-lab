"""Cost-sensitive churn prediction on a chronological holdout."""
import argparse
import csv
import json
import numpy as np


def sample():
    rng = np.random.default_rng(17)
    x = rng.uniform([0, 0, 10], [60, 8, 120], (1500, 3))
    score = -.05*x[:, 0] + .47*x[:, 1] + .015*x[:, 2] - 2.6
    return x, (rng.random(len(x)) < 1/(1+np.exp(-score))).astype(int)


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    x = np.array([[float(r[k]) for k in ("months", "tickets", "bill")] for r in rows])
    return x, np.array([int(r["churn"]) for r in rows])


def metrics(y, p, threshold):
    positive = p >= threshold
    tp = int(sum(positive & (y == 1)))
    fp = int(sum(positive & (y == 0)))
    fn = int(sum(~positive & (y == 1)))
    return dict(tp=tp, fp=fp, fn=fn, tn=len(y)-tp-fp-fn,
                precision=tp/max(1, tp+fp), recall=tp/max(1, tp+fn), cost=fp+4*fn)


def evaluate(x, y):
    if len(y) < 10 or not np.isfinite(x).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Need 10+ complete rows with binary labels")
    n, v = int(.6*len(y)), int(.8*len(y))
    if len(np.unique(y[:n])) < 2:
        raise ValueError("Both classes required for training")
    scale = x[:n].std(0)
    z = (x-x[:n].mean(0))/np.where(scale == 0, 1, scale)
    z = np.column_stack((np.ones(len(x)), z))
    w = np.zeros(z.shape[1])
    for _ in range(400):
        p = 1/(1+np.exp(-np.clip(z[:n] @ w, -50, 50)))
        w -= .15 * (z[:n].T @ (p-y[:n])/n + .002*np.r_[0, w[1:]])
    scores = 1/(1+np.exp(-np.clip(z @ w, -50, 50)))
    threshold = min(np.linspace(0, 1, 101),
                    key=lambda t: metrics(y[n:v], scores[n:v], t)["cost"])
    return dict(threshold=float(threshold), test=metrics(y[v:], scores[v:], threshold),
                default=metrics(y[v:], scores[v:], .5),
                always_positive=metrics(y[v:], scores[v:], 0.))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", help="Oldest observations first")
    args = parser.parse_args()
    print(json.dumps(evaluate(*(read(args.csv) if args.csv else sample())), indent=2))
