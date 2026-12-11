"""Build labels for each design into data/processed/labels_<design>.csv (permalink, cutoff_year, label).
h3 (primary): acquired within 3 years of first funding, first funded <= 2010-10-02
h5: within 5 years, first funded <= 2008-10-01
fo24: another round within 24 months, first funded <= 2011-10-02
old: acquired/IPO = 1, closed = 0, first funded <= 2011
h3 and h5 drop IPO companies (no IPO dates), companies acquired before first funding, and acquired companies with no date.
fo24 and old drop only the acquired-before-first-funding companies."""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
PROC, RAW = ROOT / "data" / "processed", ROOT / "data" / "raw"
END = pd.Timestamp("2013-10-01")

c = pd.read_csv(PROC / "companies_clean.csv", parse_dates=["cutoff_date", "acquired_at"])
c = c[c.cutoff_date.notna()].copy(); c["cutoff_year"] = c.cutoff_date.dt.year
before = c.acquired_at < c.cutoff_date
undated = (c.status == "acquired") & c.acquired_at.isna()
days_to_acq = (c.acquired_at - c.cutoff_date).dt.days

def horizon(H):
    lim = END - pd.Timedelta(days=int(H * 365.25))
    s = c[(c.cutoff_date <= lim) & (c.status != "ipo") & ~before & ~undated].copy()
    s["label"] = ((days_to_acq.loc[s.index] >= 0) & (days_to_acq.loc[s.index] <= H * 365.25)).astype(int)
    return s

def save(name, s):
    s[["permalink", "cutoff_year", "label"]].to_csv(PROC / f"labels_{name}.csv", index=False)
    print(f"labels_{name}: n={len(s):,} pos={int(s.label.sum())} ({s.label.mean():.1%})")

h3 = horizon(3); save("h3", h3)
# ---- expected counts; stop if any differ
assert (len(h3), int(h3.label.sum())) == (8062, 641), "H3 set differs from the pre-registered counts"
tr, te = h3[h3.cutoff_year <= 2008], h3[h3.cutoff_year.isin([2009, 2010])]
assert (len(tr), int(tr.label.sum())) == (5157, 414) and (len(te), int(te.label.sum())) == (2905, 227), "H3 split counts differ"
print("ASSERTIONS PASSED: H3 8062/641, train 5157/414, test 2905/227")
h5 = horizon(5); save("h5", h5)

# follow-on round within 24 months (round dates only)
r = pd.read_csv(RAW / "crunchbase-rounds.csv", encoding="latin-1", low_memory=False, parse_dates=["funded_at"])
r["company_permalink"] = r.company_permalink.astype(str).str.strip().str.lower()
print("rounds per month, last 10 months of data:\n", r.funded_at.dt.to_period("M").value_counts().sort_index()["2013-01":].to_string())
lim = END - pd.Timedelta(days=730)
s = c[(c.cutoff_date <= lim) & ~before].copy()
m = s[["permalink", "cutoff_date"]].merge(r[["company_permalink", "funded_at"]], left_on="permalink", right_on="company_permalink", how="left")
m["fo"] = (m.funded_at > m.cutoff_date) & ((m.funded_at - m.cutoff_date).dt.days <= 730)
fo = m.groupby("permalink").fo.any().astype(int)
s["label"] = s.permalink.map(fo).fillna(0).astype(int); save("fo24", s)

old = c[c.is_labeled_example & (c.cutoff_year <= 2011) & ~before].copy(); old["label"] = old.label.astype(int); save("old", old)
print("old design check (expected 2301 modeled in the original run):", len(old))
