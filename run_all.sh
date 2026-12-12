#!/bin/bash
# Reproduce every result from the four raw Crunchbase CSVs.
# Usage:  bash run_all.sh [RAW_DIR]     (RAW_DIR holds crunchbase-{companies,investments,rounds,acquisitions}.csv;
#                                        default: data/raw)
# Writes: data/processed/*.csv, results/* and figures/*.png  (existing files are overwritten)
set -euo pipefail
cd "$(dirname "$0")"
RAW="${1:-data/raw}"
mkdir -p data/raw data/processed results
if [ "$RAW" != "data/raw" ]; then
  for f in companies investments rounds acquisitions; do cp "$RAW/crunchbase-$f.csv" data/raw/; done
fi
for f in companies investments rounds acquisitions; do
  [ -f "data/raw/crunchbase-$f.csv" ] || { echo "Missing data/raw/crunchbase-$f.csv"; exit 1; }
done
export PYTHONWARNINGS=ignore
step() { echo; echo "######## $(date +%H:%M:%S)  $*"; }

step "01 join and clean";            python src/01_join_clean.py
step "02 Model 1 features";          python src/02_features_model1.py
step "04 Model 2 features";          python src/04_features_model2.py
step "06 Model 3: weighted (check)"; python src/06_features_model3.py --out features_m3.csv
step "06 Model 3: unweighted (PRIMARY)"; python src/06_features_model3.py --unweighted --out features_m3_unw.csv
step "06 Model 3: trailing 5 years"; python src/06_features_model3.py --unweighted --window-years 5 --out features_m3_trail5.csv
step "06 Model 3: closeness + betweenness (sampled)"; python src/06_features_model3.py --extras --out features_m3_cb.csv
step "control flag"
python -c "import pandas as pd; pd.read_csv('data/processed/features_m2.csv')[['permalink','inv_has_records']].to_csv('data/processed/features_ctrl.csv', index=False)"
step "07 labels (asserts 8,062 / 641 and train/test counts)"; python src/07_build_labels.py
step "08 all designs and models (run_final.sh)"; bash run_final.sh
step "09 paired contrasts";          python src/09_paired_contrasts.py
step "10 SHAP and lift";             python src/10_shap_lift.py
step "12 figures";                   python src/12_make_figures.py
step "DONE"
