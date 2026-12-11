"""Train and evaluate one model on one design with a temporal split (learners from 03_train_eval.py).
Reports ROC-AUC, average precision and top-10% capture with bootstrap CIs.
  python src/08_eval_design.py --design h3 --name model2 --features features_m1.csv features_m2.csv --train-max 2008 --test-years 2009 2010
Optional: --max-year Y, --records-only, --validate (trains on earlier years, evaluates on the last training year; test years are never loaded)."""
import argparse, importlib.util, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
PROC, RESULTS = ROOT / "data" / "processed", ROOT / "results"
spec = importlib.util.spec_from_file_location("te", ROOT / "src" / "03_train_eval.py")
te = importlib.util.module_from_spec(spec); spec.loader.exec_module(te)
SEED, N_BOOT = 0, 1000


def capture(y, p, frac=0.10):
    k = int(np.ceil(frac * len(y)))
    return float(y[np.argsort(-p, kind="mergesort")[:k]].sum() / max(y.sum(), 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--features", nargs="+", required=True)
    ap.add_argument("--label-file", default=None)
    ap.add_argument("--train-max", type=int, required=True); ap.add_argument("--test-years", type=int, nargs="+", required=True)
    ap.add_argument("--max-year", type=int, default=None)
    ap.add_argument("--records-only", action="store_true"); ap.add_argument("--validate", action="store_true")
    a = ap.parse_args()

    lab = pd.read_csv(PROC / (a.label_file or f"labels_{a.design}.csv"))
    if a.max_year: lab = lab[lab.cutoff_year <= a.max_year]
    train_max, test_years, tag = a.train_max, a.test_years, ""
    if a.validate:                                   # never touch the held-out cohorts
        lab = lab[~lab.cutoff_year.isin(a.test_years) & (lab.cutoff_year <= a.train_max)]
        train_max, test_years, tag = a.train_max - 1, [a.train_max], "_val"
        assert not set(lab.cutoff_year) & set(a.test_years)
    df, feat = lab[["permalink", "cutoff_year", "label"]].copy(), []
    for f in a.features:
        ff = pd.read_csv(PROC / f); new = [c for c in ff.columns if c not in te.ID_COLS and c not in feat]
        feat += new; df = df.merge(ff[["permalink"] + new], on="permalink", how="inner")
    assert not set(feat) & te.FORBIDDEN, "forbidden column in features"
    if a.records_only:
        rec = pd.read_csv(PROC / "features_m2.csv")[["permalink", "inv_has_records"]].rename(columns={"inv_has_records": "_rec"})
        df = df.merge(rec, on="permalink"); df = df[df._rec == 1].drop(columns="_rec")
    tr, ts = df[df.cutoff_year <= train_max], df[df.cutoff_year.isin(test_years)]
    ytr, yte = tr.label.values, ts.label.values
    print(f"[{a.design}{tag}] {a.name}: train n={len(tr):,} pos={ytr.sum()} ({ytr.mean():.3f}) | test n={len(ts):,} pos={yte.sum()} ({yte.mean():.3f}) | {len(feat)} features")
    rng = np.random.default_rng(SEED); idx = [i for i in (rng.integers(0, len(yte), len(yte)) for _ in range(N_BOOT)) if len(set(yte[i])) == 2]
    out, preds = {}, ts[["permalink", "label"]].copy()
    for mname, pipe in te.make_models(tr[feat]).items():
        pipe.fit(tr[feat], ytr); p = pipe.predict_proba(ts[feat])[:, 1]; preds[f"p_{mname}"] = p
        auc_b = [roc_auc_score(yte[i], p[i]) for i in idx]; ap_b = [average_precision_score(yte[i], p[i]) for i in idx]
        out[mname] = {"roc_auc": float(roc_auc_score(yte, p)), "auc_ci95": [float(np.percentile(auc_b, 2.5)), float(np.percentile(auc_b, 97.5))],
                      "avg_precision": float(average_precision_score(yte, p)), "ap_ci95": [float(np.percentile(ap_b, 2.5)), float(np.percentile(ap_b, 97.5))],
                      "capture_top10": capture(yte, p), "base_rate": float(yte.mean())}
        print(f"   {mname:9s} AUC {out[mname]['roc_auc']:.3f} {np.round(out[mname]['auc_ci95'],3)} | AP {out[mname]['avg_precision']:.3f} (base {yte.mean():.3f}) | top-10% capture {out[mname]['capture_top10']:.1%}")
    key = f"{a.design}{tag}__{a.name}"
    preds.to_csv(RESULTS / f"{key}_test_predictions.csv", index=False)
    (RESULTS / f"{key}_metrics.json").write_text(json.dumps({"design": a.design, "name": a.name, "validate": a.validate, "features": feat,
        "train_max": train_max, "test_years": test_years, "n_train": len(tr), "n_test": len(ts), "pos_train": int(ytr.sum()), "pos_test": int(yte.sum()), "results": out}, indent=2))


if __name__ == "__main__":
    main()
