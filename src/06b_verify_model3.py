"""Brute-force check of a features_m3*.csv file: independent re-implementation from raw rows
truncated to investments dated strictly before each company's snapshot (quarter start <= cutoff).
Usage: python src/06b_verify_model3.py --file features_m3_unw.csv [--unweighted] [--window-years W] [--n 100]
Checks degree / pagerank / k-core aggregates (closeness/betweenness are sampled, not checked here)."""
import argparse, itertools, collections
from pathlib import Path
import networkx as nx, numpy as np, pandas as pd
PROC = Path(__file__).resolve().parent.parent / "data" / "processed"
ap = argparse.ArgumentParser(); ap.add_argument("--file", default="features_m3.csv")
ap.add_argument("--unweighted", action="store_true"); ap.add_argument("--window-years", type=int, default=None)
ap.add_argument("--n", type=int, default=60); a = ap.parse_args()
comp = pd.read_csv(PROC/"companies_clean.csv", parse_dates=["cutoff_date"]).dropna(subset=["cutoff_date"])
inv = pd.read_csv(PROC/"investments_clean.csv", parse_dates=["funded_at"]).dropna(subset=["funded_at","investor_id"])
f3 = pd.read_csv(PROC/a.file).set_index("permalink")
has = inv.merge(comp[["permalink","cutoff_date"]], left_on="company_permalink", right_on="permalink")
has = has[has.funded_at <= has.cutoff_date]
sample = comp[comp.permalink.isin(has.permalink.unique())].sample(a.n, random_state=7)
bad = 0
for _, r in sample.iterrows():
    t0 = r.cutoff_date; s = t0.to_period("Q").start_time
    lo = s - pd.DateOffset(years=a.window_years) if a.window_years else None
    past = inv[inv.funded_at < s]
    first = collections.defaultdict(dict)
    for c, i, d in zip(past.company_permalink, past.investor_id, past.funded_at):
        if i not in first[c] or d < first[c][i]: first[c][i] = d
    w = collections.Counter()
    for c, dd in first.items():
        for i, j in itertools.combinations(sorted(dd), 2):
            if lo is None or max(dd[i], dd[j]) >= lo: w[(i, j)] += 1
    G = nx.Graph(); G.add_weighted_edges_from([(i, j, k) for (i, j), k in w.items()])
    pr = nx.pagerank(G, weight=None if a.unweighted else "weight", tol=1e-8, max_iter=200) if G else {}
    core = nx.core_number(G) if G else {}
    invs = has[has.permalink == r.permalink].investor_id.unique()
    deg = [G.degree(i) if i in G else 0 for i in invs]; prs = [pr.get(i, 0) * G.number_of_nodes() for i in invs]
    cr = [core.get(i, 0) for i in invs]
    exp = [max(deg), np.mean(deg), max(prs), np.mean(prs), max(cr)]
    if not np.allclose(exp, f3.loc[r.permalink].values, rtol=1e-5, atol=1e-6):
        bad += 1; print("MISMATCH", r.permalink, np.round(exp, 3), np.round(f3.loc[r.permalink].values, 3))
print(f"{a.file}: checked {len(sample)} companies, mismatches: {bad}")
