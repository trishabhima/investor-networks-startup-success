"""Extract real data for the poster's network and two-learners figures (primary design h3, Model 3 unweighted)."""
import importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd, networkx as nx
ROOT = Path(__file__).resolve().parent.parent; PROC = ROOT/"data"/"processed"; OUT = ROOT/"followups"/"poster_data"
def load(name, p):
    s = importlib.util.spec_from_file_location(name, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
te = load("te", ROOT/"src"/"03_train_eval.py"); m3 = load("m3", ROOT/"src"/"06_features_model3.py")
# ---- learners
lab = pd.read_csv(PROC/"labels_h3.csv"); df, feat = lab.copy(), []
for f in ["features_m1.csv","features_m2.csv","features_m3_unw.csv"]:
    ff = pd.read_csv(PROC/f); new=[c for c in ff.columns if c not in te.ID_COLS and c not in feat]; feat+=new
    df = df.merge(ff[["permalink"]+new], on="permalink")
tr = df[df.cutoff_year<=2008]
mods = te.make_models(tr[feat])
lg = mods["logistic"]; lg.fit(tr[feat], tr.label.values)
cols = lg.named_steps["prep"].get_feature_names_out()
pd.DataFrame({"feature":cols,"coef":lg.named_steps["clf"].coef_[0]}).to_csv(OUT/"logit_coefs.csv", index=False)
print("intercept", lg.named_steps["clf"].intercept_)
xg = mods["xgboost"]; xg.fit(tr[feat], tr.label.values)
cols = list(xg.named_steps["prep"].get_feature_names_out()); bst = xg.named_steps["clf"].get_booster()
td = bst.trees_to_dataframe(); td["Feature"] = td["Feature"].map(lambda f: cols[int(f[1:])] if f!="Leaf" else "Leaf")
td[td.Tree==0].to_csv(OUT/"xgb_tree0.csv", index=False); print("n trees", td.Tree.nunique()); print(td[td.Tree==0].to_string())
# ---- network snapshot at 2010-01-01
inv = pd.read_csv(PROC/"investments_clean.csv", parse_dates=["funded_at"]); inv = inv[inv.funded_at.notna() & inv.investor_id.notna()]
edges = m3.build_edges(inv); s = pd.Timestamp("2010-01-01"); e = edges[edges.date<s]
w = e.groupby(["a","b"]).size().rename("weight").reset_index()
G = nx.Graph(); G.add_edges_from(w[["a","b"]].itertuples(index=False,name=None)); n=G.number_of_nodes()
pr = nx.pagerank(G, tol=1e-8, max_iter=200); core = nx.core_number(G); deg = dict(G.degree())
print("snapshot", s.date(), "nodes", n, "edges", G.number_of_edges(), "max core", max(core.values()), "components", nx.number_connected_components(G))
rng = np.random.default_rng(0)
top = sorted(pr, key=pr.get, reverse=True)[:12]
nb = sorted({v for t in top[:4] for v in G[t]} - set(top))
samp = list(rng.choice(nb, size=min(45,len(nb)), replace=False))
periph = [v for v in G.nodes if deg[v]<=2 and v not in samp and v not in top]
samp += list(rng.choice(periph, size=25, replace=False))
H = G.subgraph(set(top)|set(samp)).copy()
pos = nx.spring_layout(H, seed=3, k=0.35, iterations=200)
nm = inv.drop_duplicates("investor_id").set_index("investor_id")["investor_name"]
pd.DataFrame([{"id":v,"name":nm.get(v,""),"x":pos[v][0],"y":pos[v][1],"pagerank_n":pr[v]*n,"deg":deg[v],"core":core[v]} for v in H.nodes]).to_csv(OUT/"net_nodes.csv", index=False)
pd.DataFrame(list(H.edges()), columns=["a","b"]).to_csv(OUT/"net_edges.csv", index=False)
print("subgraph", H.number_of_nodes(), H.number_of_edges())
