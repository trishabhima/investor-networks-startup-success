"""Step 1: join and clean the four Crunchbase CSVs. Writes data/processed/companies_clean.csv and
investments_clean.csv (sorted by date). Each company's cutoff date is its first funding date; invalid dates become NaT."""

import pandas as pd
import numpy as np
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
OUT = Path(__file__).resolve().parent.parent / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

# operating companies have no outcome yet, so they are dropped
LABEL_MODE = "exclude_operating"

# companies first funded after this year are not labeled (recent cohorts had less time to exit); None disables
RESOLUTION_BIAS_CUTOFF_YEAR = 2011


def read_csv_safe(name: str, **kwargs) -> pd.DataFrame:
    """latin-1 reads the 2013 export cleanly."""
    return pd.read_csv(RAW / name, encoding="latin-1", low_memory=False, **kwargs)


def parse_dates(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for c in cols:
        df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


def normalize_permalink(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower()


def main() -> None:
    # -- Load ---------------------------------------------------------------
    companies = read_csv_safe("crunchbase-companies.csv")
    investments = read_csv_safe("crunchbase-investments.csv")
    rounds = read_csv_safe("crunchbase-rounds.csv")
    acquisitions = read_csv_safe("crunchbase-acquisitions.csv")

    print(f"Loaded: companies={len(companies):,} investments={len(investments):,} "
          f"rounds={len(rounds):,} acquisitions={len(acquisitions):,}")

    # -- Normalize keys -------------------------------------------------------
    companies["permalink"] = normalize_permalink(companies["permalink"])
    investments["company_permalink"] = normalize_permalink(investments["company_permalink"])
    rounds["company_permalink"] = normalize_permalink(rounds["company_permalink"])
    acquisitions["company_permalink"] = normalize_permalink(acquisitions["company_permalink"])

    # investor id: permalink, or the normalized name when the permalink is blank (2 rows)
    investments["investor_permalink"] = normalize_permalink(investments["investor_permalink"])
    investments["investor_id"] = investments["investor_permalink"].where(
        investments["investor_permalink"].ne("nan") & investments["investor_permalink"].ne(""),
        other="name:" + normalize_permalink(investments["investor_name"]),
    )

    # -- Parse dates ----------------------------------------------------------
    companies = parse_dates(companies, ["founded_at", "first_funding_at", "last_funding_at", "last_milestone_at"])
    investments = parse_dates(investments, ["funded_at"])
    rounds = parse_dates(rounds, ["funded_at"])
    acquisitions = parse_dates(acquisitions, ["acquired_at"])

    # -- Dedupe -----------------------------------------------------------
    before = len(companies)
    companies = companies.drop_duplicates(subset="permalink", keep="first")
    print(f"Companies: dropped {before - len(companies)} duplicate permalinks")

    before = len(investments)
    investments = investments.drop_duplicates()
    print(f"Investments: dropped {before - len(investments)} exact-duplicate rows")

    # -- Join integrity check -------------------------------------------------
    company_set = set(companies["permalink"])
    inv_companies = set(investments["company_permalink"])
    unmatched = inv_companies - company_set
    if unmatched:
        print(f"WARNING: {len(unmatched)} company_permalink(s) in investments.csv "
              f"have no match in companies.csv (dropping their investment rows): "
              f"{sorted(unmatched, key=str)[:10]}")
        investments = investments[investments["company_permalink"].isin(company_set)]

    # -- Cutoff date: earliest funding round per company -----------------------
    # Use first_funding_at from companies.csv where present; for the small
    # number missing it, fall back to the min funded_at seen in rounds.csv.
    rounds_min = rounds.groupby("company_permalink")["funded_at"].min().rename("rounds_min_funded_at")
    companies = companies.merge(rounds_min, left_on="permalink", right_index=True, how="left")
    companies["cutoff_date"] = companies["first_funding_at"].fillna(companies["rounds_min_funded_at"])

    missing_cutoff = companies["cutoff_date"].isna().sum()
    print(f"Companies with NO usable cutoff date (excluded from graph-feature "
          f"eligibility downstream): {missing_cutoff} of {len(companies)}")

    # -- Label ------------------------------------------------------------
    # success = acquired/ipo -> 1, closed -> 0, operating -> handled per LABEL_MODE
    status_to_label = {"acquired": 1, "ipo": 1, "closed": 0}
    companies["label"] = companies["status"].map(status_to_label)  # NaN for 'operating'

    if LABEL_MODE == "exclude_operating":
        companies["is_labeled_example"] = companies["label"].notna()
    else:
        raise NotImplementedError(
            f"LABEL_MODE={LABEL_MODE!r} is not implemented; "
            "only 'exclude_operating' is supported."
        )

    if RESOLUTION_BIAS_CUTOFF_YEAR is not None:
        too_late = companies["cutoff_date"].dt.year > RESOLUTION_BIAS_CUTOFF_YEAR
        n_excluded = (too_late & companies["is_labeled_example"]).sum()
        print(f"Resolution-bias cutoff active: excluding {n_excluded} labeled "
              f"examples first-funded after {RESOLUTION_BIAS_CUTOFF_YEAR}")
        companies.loc[too_late, "is_labeled_example"] = False

    # -- Acquisition info (not a feature); keep the earliest record for the 78 companies acquired more than once --
    acq_small = acquisitions[["company_permalink", "acquired_at", "acquirer_name", "price_amount"]]
    acq_small = acq_small.sort_values("acquired_at").drop_duplicates(
        subset="company_permalink", keep="first"
    )
    before = len(companies)
    companies = companies.merge(acq_small, left_on="permalink", right_on="company_permalink", how="left")
    companies = companies.drop(columns=["company_permalink"])
    assert len(companies) == before, "acquisitions merge changed row count — dedupe failed"

    # -- Sort investments chronologically (ready for step 2's incremental graph) --
    investments_sorted = investments.sort_values("funded_at", kind="mergesort").reset_index(drop=True)

    # -- Save -------------------------------------------------------------
    companies.to_csv(OUT / "companies_clean.csv", index=False)
    investments_sorted.to_csv(OUT / "investments_clean.csv", index=False)

    # -- Summary ------------------------------------------------------------
    print("\n--- Summary ---")
    print(f"companies_clean.csv: {len(companies):,} rows -> {OUT/'companies_clean.csv'}")
    print(f"investments_clean.csv: {len(investments_sorted):,} rows -> {OUT/'investments_clean.csv'}")
    print(f"Labeled examples (label 0/1): {companies['is_labeled_example'].sum():,} "
          f"of {len(companies):,} total companies")
    print("Label distribution among labeled examples:")
    print(companies.loc[companies["is_labeled_example"], "label"].value_counts())
    print("\nCutoff-year distribution of labeled examples:")
    print(companies.loc[companies["is_labeled_example"], "cutoff_date"].dt.year.value_counts().sort_index())


if __name__ == "__main__":
    main()
