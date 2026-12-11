"""Paired bootstrap on the same test companies: change in AUC, average precision and top-10% capture between two models,
with 95% intervals. Writes results/paired_contrasts.csv."""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
R = Path(__file__).resolve().parent.parent / "results"
NB = 2000
def capture(y, p, frac=0.10):
    k = int(np.ceil(frac * len(y))); return y[np.argsort(-p, kind="mergesort")[:k]].sum() / max(y.sum(), 1)
def contrast(design, a, b, label):
    pa, pb = pd.read_csv(R / f"{design}__{a}_test_predictions.csv"), pd.read_csv(R / f"{design}__{b}_test_predictions.csv")
    assert (pa.permalink.values == pb.permalink.values).all()
    y = pa.label.values; rng = np.random.default_rng(0)
    idx = [i for i in (rng.integers(0, len(y), len(y)) for _ in range(NB)) if len(set(y[i])) == 2]
    rows = []
    for L in ["logistic", "xgboost"]:
        sa, sb = pa[f"p_{L}"].values, pb[f"p_{L}"].values
        row = {"design": design, "contrast": label, "learner": L, "n_test": len(y), "pos_test": int(y.sum())}
        for nm, f in [("auc", roc_auc_score), ("ap", average_precision_score), ("top10", capture)]:
            pt = f(y, sb) - f(y, sa); d = [f(y[i], sb[i]) - f(y[i], sa[i]) for i in idx]
            lo, hi = np.percentile(d, [2.5, 97.5])
            row.update({f"d_{nm}": pt, f"{nm}_lo": lo, f"{nm}_hi": hi, f"{nm}_a": f(y, sa), f"{nm}_b": f(y, sb)})
        rows.append(row)
    return rows
jobs = []
for d in ["h3", "h5", "fo24", "old2011", "old2009"]:
    jobs += [(d, "model1", "ctrl", "1_model1->control"), (d, "ctrl", "model2", "2_control->model2 [PRIMARY]"),
             (d, "model2", "model3", "3_model2->model3 [PRIMARY]"), (d, "model1", "model3", "4_model1->model3")]
jobs += [("h3", "model2", "model3_weighted", "3v_model2->model3 weighted PR"), ("h3", "model2", "model3_trail5", "3v_model2->model3 trailing-5y"),
         ("h3", "model2", "model3_cb", "3v_model2->closeness+betweenness"),
         ("h3_records", "model1", "model2", "R_model1->model2 records-only"), ("h3_records", "model2", "model3", "R_model2->model3 records-only")]
from multiprocessing import Pool
if __name__ == '__main__':
    with Pool(min(8, __import__('os').cpu_count() or 2)) as pool:
        res = pool.starmap(contrast, jobs)
    out = pd.DataFrame([r for rs in res for r in rs])
    out.to_csv(R / "paired_contrasts.csv", index=False)
    pd.set_option("display.width", 250)
    f = lambda r, k: f"{r['d_'+k]:+.3f} [{r[k+'_lo']:+.3f},{r[k+'_hi']:+.3f}]"
    for _, r in out.iterrows():
        print(f"{r.design:10s} {r.contrast:38s} {r.learner:9s} n={r.n_test:<5d} pos={r.pos_test:<4d} dAUC {f(r,'auc')} | dAP {f(r,'ap')} | dTop10 {f(r,'top10')}")
