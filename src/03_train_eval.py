"""Learners, preprocessing and the original-design evaluation (imported by 08 and 10).
Usage: python src/03_train_eval.py --name model2 --features features_m1.csv features_m2.csv
Feature files are joined on permalink. Threshold is picked on out-of-fold train predictions (macro-F1); bootstrap CIs on test."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
TRAIN_MAX_YEAR = 2009      # train: cutoff_year <= 2009; test: 2010-2011
SEED = 0
N_BOOT = 1000
ID_COLS = {"permalink", "cutoff_date", "cutoff_year"}
FORBIDDEN = {"funding_total_usd", "funding_rounds", "last_funding_at",
             "last_milestone_at", "status", "label", "acquired_at",
             "acquirer_name", "price_amount"}

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def load_modeling_set(feature_files: list[str],
                      subset: tuple[str, str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    comp = pd.read_csv(PROC / "companies_clean.csv",
                       parse_dates=["cutoff_date", "acquired_at"])
    comp = comp[comp["is_labeled_example"]].copy()

    # Outcome before prediction time: not a valid prediction problem.
    before = comp["acquired_at"] < comp["cutoff_date"]
    print(f"Dropping {before.sum()} labeled companies acquired before their cutoff date")
    comp = comp[~before]

    df = comp[["permalink", "label"]]
    feat_cols: list[str] = []
    for f in feature_files:
        ff = pd.read_csv(PROC / f)
        new = [c for c in ff.columns if c not in ID_COLS and c not in feat_cols]
        feat_cols += new
        keep = ["permalink"] + new + [c for c in ["cutoff_year"] if c not in df.columns]
        df = df.merge(ff[keep], on="permalink", how="inner")

    if subset is not None:
        # Keep only rows where `col` == 1 in the given file; col is NOT a feature.
        sub_file, sub_col = subset
        sf = pd.read_csv(PROC / sub_file)[["permalink", sub_col]]
        df = df.merge(sf, on="permalink", how="left", suffixes=("", "__subset"))
        keep_col = sub_col if sub_col not in feat_cols else sub_col + "__subset"
        n0 = len(df)
        df = df[df[keep_col] == 1].drop(columns=[keep_col], errors="ignore")
        print(f"Subset {sub_col}==1 in {sub_file}: kept {len(df):,} of {n0:,}")

    leaked = set(feat_cols) & FORBIDDEN
    assert not leaked, f"forbidden (post-cutoff) columns in features: {leaked}"
    df["label"] = df["label"].astype(int)
    return df, feat_cols


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat = [c for c in X.columns if c not in num]
    # Skewed, non-negative quantities (dollar amounts, counts) get log1p.
    money = [c for c in num if c.endswith(("_usd", "_n"))]
    other = [c for c in num if c not in money]

    steps = []
    if money:
        steps.append(("money", Pipeline([
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("sc", StandardScaler()),
        ]), money))
    if other:
        steps.append(("num", Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("sc", StandardScaler()),
        ]), other))
    if cat:
        steps.append(("cat", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="missing")),
            ("oh", OneHotEncoder(min_frequency=15, handle_unknown="infrequent_if_exist",
                                 sparse_output=False)),
        ]), cat))
    return ColumnTransformer(steps)


def make_models(X: pd.DataFrame) -> dict[str, Pipeline]:
    return {
        "logistic": Pipeline([
            ("prep", build_preprocessor(X)),
            ("clf", LogisticRegression(C=0.5, max_iter=2000)),
        ]),
        "xgboost": Pipeline([
            ("prep", build_preprocessor(X)),
            ("clf", XGBClassifier(
                n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                colsample_bytree=0.8, min_child_weight=5, reg_lambda=5.0,
                eval_metric="logloss", random_state=SEED, n_jobs=4)),
        ]),
    }


def macro_f1(y, pred):
    return f1_score(y, pred, average="macro")


def best_threshold(y, p) -> float:
    grid = np.linspace(0.05, 0.95, 91)
    scores = [macro_f1(y, (p >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmax(scores))])


def metrics(y, p, thr) -> dict:
    pred = (p >= thr).astype(int)
    return {
        "roc_auc": roc_auc_score(y, p) if len(set(y)) > 1 else float("nan"),
        "macro_f1": macro_f1(y, pred),
        "f1_success": f1_score(y, pred, pos_label=1),
        "f1_failure": f1_score(y, pred, pos_label=0, zero_division=0),
    }


def bootstrap_ci(y, p, thr, rng) -> dict:
    y = np.asarray(y); p = np.asarray(p)
    out = {"roc_auc": [], "macro_f1": []}
    n = len(y)
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        if len(set(y[idx])) < 2:
            continue
        out["roc_auc"].append(roc_auc_score(y[idx], p[idx]))
        out["macro_f1"].append(macro_f1(y[idx], (p[idx] >= thr).astype(int)))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
            for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--features", nargs="+", required=True)
    ap.add_argument("--subset", nargs=2, metavar=("FILE", "COL"),
                    help="restrict to companies with COL == 1 in FILE (not used as a feature)")
    args = ap.parse_args()

    df, feat_cols = load_modeling_set(args.features, tuple(args.subset) if args.subset else None)
    print(f"\nModeling set: {len(df):,} companies | features: {feat_cols}")

    train = df[df["cutoff_year"] <= TRAIN_MAX_YEAR]
    test = df[df["cutoff_year"] > TRAIN_MAX_YEAR]
    print(f"Train (<= {TRAIN_MAX_YEAR}): n={len(train):,}, success rate={train['label'].mean():.3f}")
    print(f"Test  (>  {TRAIN_MAX_YEAR}): n={len(test):,}, success rate={test['label'].mean():.3f}")
    print("Success rate by cutoff year (>=2005):")
    print(df[df.cutoff_year >= 2005].groupby("cutoff_year")["label"].agg(["size", "mean"]).round(3).to_string())

    Xtr, ytr = train[feat_cols], train["label"].values
    Xte, yte = test[feat_cols], test["label"].values
    rng = np.random.default_rng(SEED)

    results = {}

    # Majority-class baseline: always predict the training majority class.
    maj = int(ytr.mean() >= 0.5)
    pred = np.full(len(yte), maj)
    results["majority_baseline"] = {
        "roc_auc": 0.5,
        "macro_f1": macro_f1(yte, pred),
        "f1_success": f1_score(yte, pred, pos_label=1, zero_division=0),
        "f1_failure": f1_score(yte, pred, pos_label=0, zero_division=0),
        "threshold": None,
    }

    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    test_preds = test[["permalink", "label"]].copy()
    for mname, pipe in make_models(Xtr).items():
        oof = cross_val_predict(pipe, Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
        thr = best_threshold(ytr, oof)
        pipe.fit(Xtr, ytr)
        p = pipe.predict_proba(Xte)[:, 1]
        m = metrics(yte, p, thr)
        m["threshold"] = thr
        m["train_oof_roc_auc"] = float(roc_auc_score(ytr, oof))
        m["ci95"] = bootstrap_ci(yte, p, thr, rng)
        results[mname] = m
        test_preds[f"p_{mname}"] = p

        if mname == "xgboost":
            names = pipe.named_steps["prep"].get_feature_names_out()
            imp = pd.Series(pipe.named_steps["clf"].feature_importances_, index=names)
            print("\nTop XGBoost features by importance:")
            print(imp.sort_values(ascending=False).head(10).round(3).to_string())

    out = {"name": args.name, "features": feat_cols, "n_train": len(train),
           "n_test": len(test), "train_success_rate": float(ytr.mean()),
           "test_success_rate": float(yte.mean()), "results": results}
    (RESULTS / f"{args.name}_metrics.json").write_text(json.dumps(out, indent=2))
    test_preds.to_csv(RESULTS / f"{args.name}_test_predictions.csv", index=False)

    print(f"\n=== {args.name}: test results ===")
    rows = []
    for k, v in results.items():
        ci = v.get("ci95", {})
        rows.append({
            "model": k,
            "roc_auc": round(v["roc_auc"], 3),
            "auc_95ci": f"[{ci['roc_auc'][0]:.3f}, {ci['roc_auc'][1]:.3f}]" if ci else "-",
            "macro_f1": round(v["macro_f1"], 3),
            "f1_success": round(v["f1_success"], 3),
            "f1_failure": round(v["f1_failure"], 3),
        })
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
