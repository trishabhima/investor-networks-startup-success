"""Model 1 features: startup facts known at first funding. Writes data/processed/features_m1.csv.
Columns measured as of Oct 2013 (funding_total_usd, funding_rounds, last_funding_at, last_milestone_at, status)
are left out because they would leak the future."""

import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"

# Columns that must never appear in any model's feature matrix.
FORBIDDEN = {
    "funding_total_usd", "funding_rounds", "last_funding_at", "last_milestone_at",
    "status", "label", "acquired_at", "acquirer_name", "price_amount",
}


def main() -> None:
    companies = pd.read_csv(
        PROC / "companies_clean.csv",
        parse_dates=["cutoff_date", "founded_at"],
    )
    companies = companies[companies["cutoff_date"].notna()].copy()

    rounds = pd.read_csv(
        RAW / "crunchbase-rounds.csv", encoding="latin-1", low_memory=False,
        parse_dates=["funded_at"],
    )
    rounds["company_permalink"] = rounds["company_permalink"].astype(str).str.strip().str.lower()

    # Point-in-time filter: only rounds dated on or before the company's cutoff.
    r = companies[["permalink", "cutoff_date"]].merge(
        rounds[["company_permalink", "funded_at", "funding_round_type", "raised_amount_usd"]],
        left_on="permalink", right_on="company_permalink", how="left",
    )
    r = r[r["funded_at"] <= r["cutoff_date"]]

    # Earliest round's type; ties broken by larger amount.
    r = r.sort_values(["permalink", "funded_at", "raised_amount_usd"],
                      ascending=[True, True, False])
    first_type = r.groupby("permalink")["funding_round_type"].first().rename("first_round_type")
    agg = r.groupby("permalink").agg(
        first_round_amount_usd=("raised_amount_usd", lambda s: s.sum(min_count=1)),
        n_rounds_at_cutoff=("funded_at", "size"),
    )

    feats = companies[["permalink", "cutoff_date", "category_code", "state_code",
                       "region", "founded_at"]].copy()
    feats = feats.merge(agg, left_on="permalink", right_index=True, how="left")
    feats = feats.merge(first_type, left_on="permalink", right_index=True, how="left")

    # Age at first funding. Negative values (funded before the recorded founding
    # date) are data noise; clip to 0 rather than invent a meaning for them.
    age = (feats["cutoff_date"] - feats["founded_at"]).dt.days / 365.25
    feats["age_at_cutoff_yrs"] = age.clip(lower=0)

    feats["cutoff_year"] = feats["cutoff_date"].dt.year
    keep = ["permalink", "cutoff_date", "cutoff_year",
            "first_round_amount_usd", "n_rounds_at_cutoff", "first_round_type",
            "category_code", "state_code", "region", "age_at_cutoff_yrs"]
    feats = feats[keep]

    assert not (set(keep) - {"permalink", "cutoff_date", "cutoff_year"}) & FORBIDDEN
    feats.to_csv(PROC / "features_m1.csv", index=False)

    print(f"features_m1.csv: {len(feats):,} companies")
    print("missing share per feature:")
    print(feats.drop(columns=["permalink", "cutoff_date"]).isna().mean().round(3).to_string())


if __name__ == "__main__":
    main()
