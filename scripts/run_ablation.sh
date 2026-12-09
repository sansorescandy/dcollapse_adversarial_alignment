#!/usr/bin/env bash
# ==============================================================================
# Ablation & Sensitivity Analysis Runner (Section 3.5 & Section 5.5)
# Evaluates taxonomy threshold sensitivity tau in {0.005, 0.01, 0.02} and
# prints Oracle-Gap, Spearman correlation, and stratified Wilcoxon diagnostics.
# ==============================================================================
set -e

for TAU in 0.005 0.01 0.02; do
  echo "----------------------------------------------------------------------"
  echo "Running Diagnostic Taxonomy Sensitivity Analysis with tau = ${TAU}"
  echo "----------------------------------------------------------------------"
  python -m src.analysis --results_dir ./results --tau "$TAU"
done
