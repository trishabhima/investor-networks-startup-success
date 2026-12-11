"""Model 3 features: investor centrality (degree, PageRank, k-core) in the co-investment graph, rebuilt at quarterly
snapshots from edges dated strictly before each snapshot. An edge forms at the later of the two investors' first
investments in a shared company. Company features are the max and mean over its investors.
Options: --unweighted (primary), --window-years W, --extras (sampled closeness and betweenness), --out FILE."""
import argparse, itertools
from pathlib import Path
import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import csgraph

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
BASE_COLS = ["cent_max_degree_n", "cent_mean_degree_n", "cent_max_pagerank_n",
             "cent_mean_pagerank_n", "cent_max_core_n"]
EXTRA_COLS = ["cent_max_closeness_n", "cent_mean_closeness_n",
              "cent_max_betweenness_n", "cent_mean_betweenness_n"]


def build_edges(inv):
    first = inv.groupby(["company_permalink", "investor_id"], sort=False)["funded_at"].min().reset_index()
    rows = []
    for _, g in first.groupby("company_permalink", sort=False):
        if len(g) < 2:
            continue
        ids, dts = g["investor_id"].tolist(), g["funded_at"].tolist()
        for (i, di), (j, dj) in itertools.combinations(zip(ids, dts), 2):
            a, b = (i, j) if i < j else (j, i)
            rows.append((a, b, max(di, dj)))
    return pd.DataFrame(rows, columns=["a", "b", "date"])


def sampled_closeness(G, k=300, seed=0):
    nodes = list(G.nodes()); n = len(nodes)
    A = nx.to_scipy_sparse_array(G, nodelist=nodes, weight=None, format="csr")
    piv = np.random.default_rng(seed).choice(n, size=min(k, n), replace=False)
    D = csgraph.shortest_path(A, method="D", directed=False, unweighted=True, indices=piv)
    fin = np.isfinite(D); r = fin.sum(0); sd = np.where(fin, D, 0).sum(0)
    cl = np.where(sd > 0, (r / len(piv)) * (r / np.maximum(sd, 1)), 0.0)
    return pd.Series(cl, index=nodes)


def snapshot(edges, s, weighted, window_years, extras):
    m = edges["date"] < s
    if window_years:
        m &= edges["date"] >= s - pd.DateOffset(years=window_years)
    e = edges[m]
    cols = EXTRA_COLS if extras else ["degree", "pagerank", "core"]
    if e.empty:
        return pd.DataFrame(columns=["closeness", "betweenness"] if extras else cols)
    w = e.groupby(["a", "b"]).size().rename("weight").reset_index()
    G = nx.Graph(); G.add_weighted_edges_from(w[["a", "b", "weight"]].itertuples(index=False, name=None))
    n = G.number_of_nodes()
    if extras:
        bt = nx.betweenness_centrality(G, k=min(200, n), seed=0, normalized=True)
        return pd.DataFrame({"closeness": sampled_closeness(G), "betweenness": pd.Series(bt)})
    pr = nx.pagerank(G, weight="weight" if weighted else None, tol=1e-8, max_iter=200)
    return pd.DataFrame({"degree": pd.Series(dict(G.degree())), "pagerank": pd.Series(pr) * n,
                         "core": pd.Series(nx.core_number(G))})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unweighted", action="store_true")
    ap.add_argument("--window-years", type=int, default=None)
    ap.add_argument("--extras", action="store_true")
    ap.add_argument("--out", default="features_m3.csv")
    a = ap.parse_args()

    comp = pd.read_csv(PROC / "companies_clean.csv", parse_dates=["cutoff_date"])
    comp = comp[comp["cutoff_date"].notna()][["permalink", "cutoff_date"]]
    inv = pd.read_csv(PROC / "investments_clean.csv", parse_dates=["funded_at"])
    inv = inv[inv["funded_at"].notna() & inv["investor_id"].notna()].copy()
    edges = build_edges(inv)
    pairs = comp.merge(inv[["company_permalink", "investor_id", "funded_at"]],
                       left_on="permalink", right_on="company_permalink")
    pairs = pairs[pairs["funded_at"] <= pairs["cutoff_date"]]
    pairs = pairs[["permalink", "investor_id", "cutoff_date"]].drop_duplicates()
    freq = "Y" if a.extras else "Q"
    pairs["snap"] = pairs["cutoff_date"].dt.to_period(freq).dt.start_time
    assert (pairs["snap"] <= pairs["cutoff_date"]).all()
    parts = []
    for s, g in pairs.groupby("snap"):
        c = snapshot(edges, s, not a.unweighted, a.window_years, a.extras)
        g = g.merge(c, left_on="investor_id", right_index=True, how="left")
        parts.append(g)
    pc = pd.concat(parts)
    val = ["closeness", "betweenness"] if a.extras else ["degree", "pagerank", "core"]
    pc[val] = pc[val].astype(float).fillna(0.0)
    if a.extras:
        agg = pc.groupby("permalink").agg(
            cent_max_closeness_n=("closeness", "max"), cent_mean_closeness_n=("closeness", "mean"),
            cent_max_betweenness_n=("betweenness", "max"), cent_mean_betweenness_n=("betweenness", "mean"))
        cols = EXTRA_COLS
    else:
        agg = pc.groupby("permalink").agg(
            cent_max_degree_n=("degree", "max"), cent_mean_degree_n=("degree", "mean"),
            cent_max_pagerank_n=("pagerank", "max"), cent_mean_pagerank_n=("pagerank", "mean"),
            cent_max_core_n=("core", "max"))
        cols = BASE_COLS
    feats = comp[["permalink"]].merge(agg, left_on="permalink", right_index=True, how="left")
    feats[cols] = feats[cols].fillna(0)
    feats.to_csv(PROC / a.out, index=False)
    print(f"{a.out}: {len(feats):,} companies | unweighted={a.unweighted} window={a.window_years} extras={a.extras}")
    print(feats[cols].describe().round(3).T[["mean", "50%", "max"]].to_string())


if __name__ == "__main__":
    main()
