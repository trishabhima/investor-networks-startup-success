# Exploratory error analysis of the primary design (h3, XGBoost Model 3), from saved test predictions. Run from the repo root: python followups/error_analysis.py
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
R="results/"; P="data/processed/"
m3=pd.read_csv(R+"h3__model3_test_predictions.csv"); m1=pd.read_csv(R+"h3__model1_test_predictions.csv")
f1=pd.read_csv(P+"features_m1.csv"); f2=pd.read_csv(P+"features_m2.csv")
d=m3.merge(f1,on="permalink").merge(f2,on="permalink",suffixes=("","_m2"))
d["p1"]=m1.set_index("permalink").loc[d.permalink,"p_xgboost"].values
N=len(d); k=int(np.ceil(0.10*N)); y=d.label.values
d["rank"]=d.p_xgboost.rank(ascending=False,method="first"); d["top10"]=d["rank"]<=k
d["top10_m1"]=d.p1.rank(ascending=False,method="first")<=k
pos=d[d.label==1]
print(f"N={N} pos={y.sum()} top10 size={k}  caught={pos.top10.sum()} ({pos.top10.mean():.1%}) missed={(~pos.top10).sum()}")
def prof(g,name):
    print(f"\n-- {name}: n={len(g)}")
    print(" has investor records: %.0f%% | median inv_count %.0f | median first round $%.2fM | median age %.1f | median P(xgb) %.3f"%(100*g.inv_has_records.mean(),g.inv_count_n.median(),g.first_round_amount_usd.median()/1e6 if g.first_round_amount_usd.notna().any() else np.nan,g.age_at_cutoff_yrs.median(),g.p_xgboost.median()))
prof(pos[pos.top10],"positives CAUGHT (in top 10%)"); prof(pos[~pos.top10],"positives MISSED"); prof(d[d.top10&(d.label==0)],"FALSE ALARMS in top 10%")
print("\nrecall in top10 by has-records:")
for v,g in pos.groupby("inv_has_records"): print(f"  records={v}: positives={len(g)} caught={g.top10.mean():.0%}  (all companies in group: {(d.inv_has_records==v).sum()}, pos rate {d[d.inv_has_records==v].label.mean():.1%})")
print("\nby test year:")
for v,g in d.groupby("cutoff_year"):
    print(f"  {v}: n={len(g)} pos={g.label.sum()} rate={g.label.mean():.1%} AUC={roc_auc_score(g.label,g.p_xgboost):.3f} caught={g[g.label==1].top10.mean():.0%}")
print("\nby industry (n>=60): n, pos, rate, AUC(M3 xgb), AUC(M1 xgb), caught in top10")
rows=[]
for v,g in d.groupby("category_code"):
    if len(g)>=60 and g.label.sum()>=8:
        rows.append((v,len(g),int(g.label.sum()),g.label.mean(),roc_auc_score(g.label,g.p_xgboost),roc_auc_score(g.label,g.p1),g[g.label==1].top10.mean()))
for r in sorted(rows,key=lambda r:-r[1]): print("  %-14s n=%4d pos=%3d rate=%4.1f%% AUC=%.3f  M1AUC=%.3f caught=%.0f%%"%(r[0],r[1],r[2],100*r[3],r[4],r[5],100*r[6]))
print("\nby first round type (n>=60):")
for v,g in d.groupby("first_round_type"):
    if len(g)>=60 and g.label.sum()>=8: print(f"  {v:12s} n={len(g):4d} pos={g.label.sum():3d} rate={g.label.mean():.1%} AUC={roc_auc_score(g.label,g.p_xgboost):.3f} caught={g[g.label==1].top10.mean():.0%}")
d["state_grp"]=np.where(d.state_code=="CA","CA",np.where(d.state_code.isin(["NY","MA"]),"NY/MA","other"))
print("\nby state group:")
for v,g in d.groupby("state_grp"): print(f"  {v:6s} n={len(g):4d} pos={g.label.sum():3d} rate={g.label.mean():.1%} AUC={roc_auc_score(g.label,g.p_xgboost):.3f} caught={g[g.label==1].top10.mean():.0%}")
d["age_grp"]=pd.cut(d.age_at_cutoff_yrs,[-1,0.5,2,5,100],labels=["<0.5y","0.5-2y","2-5y",">5y"]).astype(str).replace("nan","unknown")
print("\nby company age at first funding:")
for v,g in d.groupby("age_grp"): print(f"  {v:8s} n={len(g):4d} pos={g.label.sum():3d} rate={g.label.mean():.1%} AUC={roc_auc_score(g.label,g.p_xgboost):.3f} caught={g[g.label==1].top10.mean():.0%}")
d["inv_grp"]=pd.cut(d.inv_count_n.fillna(0),[-1,0,1,3,100],labels=["none","1","2-3","4+"]).astype(str)
print("\nby number of investors at first funding:")
for v,g in d.groupby("inv_grp"): print(f"  {v:5s} n={len(g):4d} pos={g.label.sum():3d} rate={g.label.mean():.1%} AUC={roc_auc_score(g.label,g.p_xgboost):.3f} caught={g[g.label==1].top10.mean():.0%}")
# calibration
d["dec"]=pd.qcut(d.p_xgboost.rank(method="first"),10,labels=False)
print("\ncalibration by score decile (0=lowest): mean predicted vs actual rate")
for v,g in d.groupby("dec"): print(f"  {v}: pred={g.p_xgboost.mean():.3f} actual={g.label.mean():.3f}")
# biggest misses/false alarms (names)
print("\nTop-scored false alarms:"); print(d[d.label==0].nlargest(8,"p_xgboost")[["permalink","category_code","inv_count_n","p_xgboost"]].to_string(index=False))
print("\nLowest-scored acquired:"); print(pos.nsmallest(8,"p_xgboost")[["permalink","category_code","inv_count_n","inv_has_records","p_xgboost"]].to_string(index=False))
