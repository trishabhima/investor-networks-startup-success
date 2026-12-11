"""Model 2 features: investor history at each company's first funding date, using only investments dated
strictly before it. Writes data/processed/features_m2.csv. Companies with no investor records get inv_has_records = 0,
zeros for the count features and NaN for inv_frac_no_history."""

import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"


def main() -> None:
    comp = pd.read_csv(PROC / "companies_clean.csv", parse_dates=["cutoff_date"])
    comp = comp[comp["cutoff_date"].notna()][["permalink", "cutoff_date"]]

    inv = pd.read_csv(PROC / "investments_clean.csv", parse_dates=["funded_at"])
    inv = inv[inv["funded_at"].notna() & inv["investor_id"].notna()].copy()
    inv["company_category_code"] = inv["company_category_code"].fillna("unknown")

    # ---- Per-investor history arrays (sorted by date) -----------------------
    inv = inv.sort_values(["investor_id", "funded_at"], kind="mergesort").reset_index(drop=True)
    new_company = ~inv.duplicated(["investor_id", "company_permalink"])
    new_category = ~inv.duplicated(["investor_id", "company_category_code"])
    inv["cum_companies"] = new_company.groupby(inv["investor_id"]).cumsum()
    inv["cum_categories"] = new_category.groupby(inv["investor_id"]).cumsum()

    hist = {}
    for iid, g in inv.groupby("investor_id", sort=False):
        hist[iid] = (g["funded_at"].values,
                     g["cum_companies"].values,
                     g["cum_categories"].values)

    # ---- (company, investor) pairs at cutoff --------------------------------
    pairs = comp.merge(inv[["company_permalink", "investor_id", "funded_at"]],
                       left_on="permalink", right_on="company_permalink")
    pairs = pairs[pairs["funded_at"] <= pairs["cutoff_date"]]
    pairs = pairs[["permalink", "investor_id", "cutoff_date"]].drop_duplicates()

    portfolio, diversity, experience = [], [], []
    for iid, t0 in zip(pairs["investor_id"].values, pairs["cutoff_date"].values):
        dates, cum_c, cum_k = hist[iid]
        k = int(np.searchsorted(dates, t0, side="left"))   # records strictly before t0
        if k == 0:
            portfolio.append(0); diversity.append(0); experience.append(0.0)
        else:
            portfolio.append(int(cum_c[k - 1]))
            diversity.append(int(cum_k[k - 1]))
            experience.append((t0 - dates[0]) / np.timedelta64(1, "D") / 365.25)
    pairs["portfolio"] = portfolio
    pairs["diversity"] = diversity
    pairs["experience"] = experience
    pairs["no_history"] = (pairs["portfolio"] == 0).astype(int)

    agg = pairs.groupby("permalink").agg(
        inv_count_n=("investor_id", "size"),
        inv_max_portfolio_n=("portfolio", "max"),
        inv_mean_portfolio_n=("portfolio", "mean"),
        inv_max_diversity_n=("diversity", "max"),
        inv_max_experience_yrs=("experience", "max"),
        inv_frac_no_history=("no_history", "mean"),
    )
    feats = comp[["permalink"]].merge(agg, left_on="permalink", right_index=True, how="left")
    feats["inv_has_records"] = feats["inv_count_n"].notna().astype(int)
    for c in ["inv_count_n", "inv_max_portfolio_n", "inv_mean_portfolio_n",
              "inv_max_diversity_n", "inv_max_experience_yrs"]:
        feats[c] = feats[c].fillna(0)
    # inv_frac_no_history stays NaN where there are no investor records.

    feats.to_csv(PROC / "features_m2.csv", index=False)
    print(f"features_m2.csv: {len(feats):,} companies; "
          f"{feats['inv_has_records'].mean():.1%} have >=1 investor record at cutoff")
    print(feats.drop(columns="permalink").describe().round(2).T[["mean", "50%", "max"]].to_string())


if __name__ == "__main__":
    main()
