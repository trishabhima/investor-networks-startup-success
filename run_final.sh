#!/bin/bash
# FINAL RUN: every pre-specified design on its held-out test cohorts, executed once (frozen code).
M1="features_m1.csv"; CT="features_m1.csv features_ctrl.csv"; M2="features_m1.csv features_m2.csv"
M3="$M2 features_m3_unw.csv"
run() { python src/08_eval_design.py "$@" 2>&1 | grep -v Warn; }
echo "######## PRIMARY: h3 (train<=2008, test 2009-2010)"
P="--design h3 --train-max 2008 --test-years 2009 2010"
run $P --name model1 --features $M1; run $P --name ctrl --features $CT; run $P --name model2 --features $M2; run $P --name model3 --features $M3
echo "######## network variants (Model 3 variants under primary design)"
run $P --name model3_weighted --features $M2 features_m3.csv
run $P --name model3_trail5 --features $M2 features_m3_trail5.csv
run $P --name model3_cb --features $M2 features_m3_cb.csv
echo "######## records-only (h3)"
R="--design h3_records --label-file labels_h3.csv --train-max 2008 --test-years 2009 2010 --records-only"
run $R --name model1 --features $M1; run $R --name model2 --features $M2; run $R --name model3 --features $M3
echo "######## H=5 (train<=2006, test 2007-2008)"
F="--design h5 --train-max 2006 --test-years 2007 2008"
run $F --name model1 --features $M1; run $F --name ctrl --features $CT; run $F --name model2 --features $M2; run $F --name model3 --features $M3
echo "######## follow-on 24m (train<=2008, test 2009-2010)"
O="--design fo24 --train-max 2008 --test-years 2009 2010"
run $O --name model1 --features $M1; run $O --name ctrl --features $CT; run $O --name model2 --features $M2; run $O --name model3 --features $M3
echo "######## original exit-vs-closed, cutoff 2011 (train<=2009, test 2010-2011)"
A="--design old2011 --label-file labels_old.csv --max-year 2011 --train-max 2009 --test-years 2010 2011"
run $A --name model1 --features $M1; run $A --name ctrl --features $CT; run $A --name model2 --features $M2; run $A --name model3 --features $M3
echo "######## original exit-vs-closed, cutoff 2009 (train<=2007, test 2008-2009)"
B="--design old2009 --label-file labels_old.csv --max-year 2009 --train-max 2007 --test-years 2008 2009"
run $B --name model1 --features $M1; run $B --name ctrl --features $CT; run $B --name model2 --features $M2; run $B --name model3 --features $M3
echo "######## DONE"
