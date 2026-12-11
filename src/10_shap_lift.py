"""SHAP for the XGBoost models and lift curves (design h3). Retrains as in 08 and explains the 2009-2010 test companies in log-odds.
Group SHAP = mean absolute value of each company's summed SHAP over a feature group's columns.
Writes results/shap_*.csv and lift_curves_h3.csv."""
import importlib.util
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parent.parent; PROC, RES = ROOT / "data" / "processed", ROOT / "results"
spec = importlib.util.spec_from_file_location("te", ROOT / "src" / "03_train_eval.py"); te = importlib.util.module_from_spec(spec); spec.loader.exec_module(te)
SETS = {"model2": ["features_m1.csv", "features_m2.csv"], "model3": ["features_m1.csv", "features_m2.csv", "features_m3_unw.csv"]}

def group(col):
    n = col.split("__", 1)[1].replace("missingindicator_", "")
    if n.startswith("cent_"): return "Network centrality"
    if n == "inv_has_records": return "Investor presence"
    if n.startswith("inv_"): return "Investor history"
    if n.startswith(("first_round_amount", "n_rounds", "first_round_type")): return "First round"
    if n.startswith("category_code"): return "Industry"
    if n.startswith(("state_code", "region")): return "Location"
    if n.startswith("age_at_cutoff"): return "Company age"
    return "Other"

lab = pd.read_csv(PROC / "labels_h3.csv")
for name, files in SETS.items():
    df, feat = lab.copy(), []
    for f in files:
        ff = pd.read_csv(PROC / f); new = [c for c in ff.columns if c not in te.ID_COLS and c not in feat]; feat += new
        df = df.merge(ff[["permalink"] + new], on="permalink")
    tr, ts = df[df.cutoff_year <= 2008], df[df.cutoff_year.isin([2009, 2010])]
    pipe = te.make_models(tr[feat])["xgboost"]; pipe.fit(tr[feat], tr.label.values)
    Xt = pipe.named_steps["prep"].transform(ts[feat]); cols = pipe.named_steps["prep"].get_feature_names_out()
    # native TreeSHAP via pred_contribs (the shap package cannot read xgboost 3's base_score)
    import xgboost as xgb
    sv = pipe.named_steps["clf"].get_booster().predict(xgb.DMatrix(Xt), pred_contribs=True)[:, :-1]
    sv_df = pd.DataFrame(sv, columns=cols)
    groups = pd.Series({c: group(c) for c in cols})
    gs = pd.DataFrame({g: sv_df[groups.index[groups == g]].sum(axis=1) for g in groups.unique()})
    gimp = gs.abs().mean().sort_values(ascending=False); gimp.to_csv(RES / f"shap_groups_{name}.csv", header=["mean_abs_shap_logodds"])
    fimp = sv_df.abs().mean().sort_values(ascending=False); fimp.to_csv(RES / f"shap_features_{name}.csv", header=["mean_abs_shap_logodds"])
    print(f"\n=== {name} XGBoost: test n={len(ts)}, features={len(cols)}\nGroup importance (mean |SHAP|, log-odds; share of total):")
    print(pd.DataFrame({"mean_abs": gimp.round(4), "share": (gimp / gimp.sum()).round(3)}).to_string())
    print("Top 12 features:"); print(fimp.head(12).round(4).to_string())
    if name == "model3":
        rows = []
        for c in fimp.head(12).index:
            x = Xt[:, list(cols).index(c)]
            r = spearmanr(x, sv_df[c])[0] if np.std(x) > 0 else np.nan
            rows.append({"feature": c, "mean_abs_shap": fimp[c], "spearman(value, shap)": r})
        d = pd.DataFrame(rows); d.to_csv(RES / "shap_direction_model3.csv", index=False)
        print("Direction (Spearman of standardized feature value vs SHAP; + = higher value raises predicted odds of acquisition):")
        print(d.round(3).to_string(index=False))
        print("centrality share of total |SHAP|:", round(float(gimp.get("Network centrality", 0) / gimp.sum()), 3))

# ---- lift / capture curves from the saved primary-design predictions
rows = []
for n, lab_ in [("model1", "Model 1"), ("ctrl", "Control"), ("model2", "Model 2"), ("model3", "Model 3")]:
    p = pd.read_csv(RES / f"h3__{n}_test_predictions.csv"); y = p.label.values
    for L in ["logistic", "xgboost"]:
        order = np.argsort(-p[f"p_{L}"].values, kind="mergesort")
        for k in list(range(1, 11)) + list(range(15, 101, 5)):
            top = order[: int(np.ceil(k / 100 * len(y)))]; rows.append({"model": lab_, "learner": L, "top_pct": k, "capture_pct": 100 * y[top].sum() / y.sum()})
lc = pd.DataFrame(rows); lc.to_csv(RES / "lift_curves_h3.csv", index=False)
print("\nCapture of acquisitions within 3y at top 10/20/30% (XGBoost):")
print(lc[(lc.learner == "xgboost") & lc.top_pct.isin([5, 10, 20, 30])].pivot(index="model", columns="top_pct", values="capture_pct").round(1).to_string())
