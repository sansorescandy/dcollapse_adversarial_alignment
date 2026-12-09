"""
Statistical Analysis, Diagnostic Taxonomy Aggregation, and Manuscript Tables.

Prints all quantitative tables and statistical hypothesis tests in Section 5:
    - Tables 5 & 6: Target-domain classification accuracy (mean +/- std over n=10 seeds)
    - Table 7: Aggregate geometry deltas, FF task counts, and Spearman rank correlation (rho)
    - Tables 8 & 9: Source-domain FFI, erank, and DR diagnostics
    - Tables 10 & 11: Per-seed diagnostic taxonomy counts (Algorithm 3, tau = 0.01)
    - Table 12: Oracle-gap ablation (delta = Acc_oracle - Acc_theta*)
    - Section 5.6: Stratified Wilcoxon signed-rank test (Regime I vs. Regime II)
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon


DIFFUSE_SOURCES = {"amazon", "art", "clipart"}
COMPACT_SOURCES = {"dslr", "webcam", "product", "real world"}

OFFICE_HOME_ABBR = {
    "Art": "Ar",
    "Clipart": "Cl",
    "Product": "Pr",
    "Real World": "Rw",
}


def load_benchmark_csv(csv_path: str) -> pd.DataFrame:
    """Loads a global summary CSV and standardizes domain/method string columns."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Summary CSV not found: '{csv_path}'")
    df = pd.read_csv(csv_path)
    df["Origen_norm"] = df["Origen"].astype(str).str.strip().str.lower()
    df["Destino_norm"] = df["Destino"].astype(str).str.strip().str.lower()
    df["Metodo"] = df["Metodo"].astype(str).str.strip()
    return df


def _format_task_code(df: pd.DataFrame, dataset: str) -> pd.Series:
    """Formats task labels cleanly (e.g., A->D for Office-31, Ar->Cl for Office-Home)."""
    if dataset == "office31":
        return df["Origen"].str[0].str.upper() + "->" + df["Destino"].str[0].str.upper()
    return df["Origen"].map(OFFICE_HOME_ABBR) + "->" + df["Destino"].map(OFFICE_HOME_ABBR)


def summarize_target_accuracy_table(df: pd.DataFrame, dataset: str = "office31") -> pd.DataFrame:
    """Reproduces Tables 5 & 6: Target-domain accuracy (mean +/- std over n=10 seeds)."""
    work = df.copy()
    work["Task"] = _format_task_code(work, dataset=dataset)
    agg = work.groupby(["Task", "Metodo"])["Target_Acc"].agg(["mean", "std"])
    formatted = agg.apply(lambda r: f"{r['mean']:.2f} +/- {r['std']:.2f}", axis=1).unstack(level=1)
    cols = [m for m in ["Source", "DANN", "CDAN"] if m in formatted.columns]
    return formatted[cols].reset_index()


def summarize_geometric_metrics_table(df: pd.DataFrame, dataset: str = "office31") -> pd.DataFrame:
    """Reproduces Tables 8 & 9: Source-domain FFI, erank, and DR (mean +/- std)."""
    work = df.copy()
    work["Task"] = _format_task_code(work, dataset=dataset)
    agg = work.groupby(["Task", "Metodo"])[["Src_FFI", "Src_Erank", "Src_DR"]].agg(["mean", "std"])

    tasks = work["Task"].drop_duplicates().tolist()
    rows = []
    for task in tasks:
        row: Dict[str, str] = {"Task": task}
        for metrica, dec in [("Src_FFI", 4), ("Src_Erank", 2), ("Src_DR", 3)]:
            short_name = metrica.replace("Src_", "")
            for metodo in ["Source", "DANN", "CDAN"]:
                if (task, metodo) in agg.index:
                    m_val = agg.loc[(task, metodo), (metrica, "mean")]
                    s_val = agg.loc[(task, metodo), (metrica, "std")]
                    row[f"{short_name}_{metodo}"] = f"{m_val:.{dec}f} +/- {s_val:.{dec}f}"
                else:
                    row[f"{short_name}_{metodo}"] = "N/A"
        rows.append(row)
    return pd.DataFrame(rows)


def assign_geometric_regime(source_domain: str) -> str:
    """Partitions tasks into Regime I (Diffuse) vs. Regime II (Compact) using source domain."""
    key = str(source_domain).strip().lower()
    if key in DIFFUSE_SOURCES:
        return "Regime I (Diffuse)"
    if key in COMPACT_SOURCES:
        return "Regime II (Compact)"
    raise ValueError(f"Unrecognized source domain '{source_domain}' for regime assignment.")


def classify_seed_taxonomy(
    df: pd.DataFrame,
    d: int = 256,
    tau: float = 0.01,
) -> pd.DataFrame:
    """
    Applies Algorithm 3 / Table 2 taxonomy across all adapted runs (DANN, CDAN)
    relative to the paired Source-Only baseline (same Origen, Destino, Seed).
    """
    df_src = df[df["Metodo"] == "Source"].set_index(["Origen_norm", "Destino_norm", "Seed"])
    df_adapt = df[df["Metodo"].isin(["DANN", "CDAN"])].copy()

    def _classify_row(row: pd.Series) -> pd.Series:
        key = (row["Origen_norm"], row["Destino_norm"], row["Seed"])
        if key not in df_src.index:
            return pd.Series([np.nan, np.nan, np.nan, "UNKNOWN"])

        base = df_src.loc[key]
        er_norm_0 = base["Src_Erank"] / float(d)
        dr_norm_0 = base["Src_DR"] / (1.0 + base["Src_DR"])

        er_norm_s = row["Src_Erank"] / float(d)
        dr_norm_s = row["Src_DR"] / (1.0 + row["Src_DR"])

        delta_ffi = row["Src_FFI"] - base["Src_FFI"]
        delta_erank_norm = er_norm_s - er_norm_0
        delta_dr_norm = dr_norm_s - dr_norm_0

        if delta_erank_norm < -tau and delta_dr_norm < -tau:
            cause = "FULL_FLATTENING"
        elif delta_erank_norm < -tau:
            cause = "DIMENSIONAL_COLLAPSE"
        elif delta_dr_norm < -tau:
            cause = "SEPARABILITY_LOSS"
        else:
            cause = "NONE"

        return pd.Series([delta_ffi, delta_erank_norm, delta_dr_norm, cause])

    df_adapt[["Delta_FFI", "Delta_Erank_Norm", "Delta_DR_Norm", "Diagnostico"]] = (
        df_adapt.apply(_classify_row, axis=1)
    )
    return df_adapt


def summarize_taxonomy_counts(df_classified: pd.DataFrame) -> pd.DataFrame:
    """Generates per-task, per-method seed count tables (Tables 10 & 11)."""
    categories = ["DIMENSIONAL_COLLAPSE", "SEPARABILITY_LOSS", "FULL_FLATTENING", "NONE"]
    counts = (
        df_classified.groupby(["Origen", "Destino", "Metodo", "Diagnostico"])
        .size()
        .unstack(fill_value=0)
    )
    for cat in categories:
        if cat not in counts.columns:
            counts[cat] = 0
    return counts[categories].reset_index()


def compute_oracle_gap_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Computes mean +/- std Oracle Gap (Oracle_Acc - Target_Acc) per task and method (Table 12)."""
    work = df.copy()
    work["Oracle_Gap"] = work["Oracle_Acc"] - work["Target_Acc"]
    agg = work.groupby(["Origen", "Destino", "Metodo"])["Oracle_Gap"].agg(["mean", "std"])
    formatted = agg.apply(lambda r: f"{r['mean']:.2f} +/- {r['std']:.2f}", axis=1).unstack(level=2)
    cols = [m for m in ["Source", "DANN", "CDAN"] if m in formatted.columns]
    return formatted[cols].reset_index()


def compute_spearman_and_aggregate_table7(
    df_31: pd.DataFrame,
    df_home: pd.DataFrame,
) -> Dict[str, object]:
    """
    Reproduces Table 7: task-averaged signed changes (Delta_erank, Delta_DR_tilde, Delta_FFI),
    feature flattening majority counts across 18 tasks, and Spearman rank correlation rho(Delta_FFI, Delta_Acc).
    """
    df_all = pd.concat([df_31, df_home], ignore_index=True)
    df_all["Erank_Norm"] = df_all["Src_Erank"] / 256.0
    df_all["DR_Norm"] = df_all["Src_DR"] / (1.0 + df_all["Src_DR"])

    cols = ["Target_Acc", "Src_FFI", "Src_Erank", "Erank_Norm", "DR_Norm"]
    task_means = df_all.groupby(["Origen_norm", "Destino_norm", "Metodo"])[cols].mean().reset_index()
    piv = task_means.pivot(index=["Origen_norm", "Destino_norm"], columns="Metodo", values=cols)
    piv.columns = [f"{metric}_{method}" for metric, method in piv.columns]
    piv = piv.reset_index()

    results = {}
    for method in ["DANN", "CDAN"]:
        d_acc = piv[f"Target_Acc_{method}"] - piv["Target_Acc_Source"]
        d_ffi = piv[f"Src_FFI_{method}"] - piv["Src_FFI_Source"]
        d_erank = piv[f"Src_Erank_{method}"] - piv["Src_Erank_Source"]
        d_dr_norm = piv[f"DR_Norm_{method}"] - piv["DR_Norm_Source"]

        rho, p_val = spearmanr(d_ffi, d_acc)
        results[method] = {
            "avg_delta_erank": float(d_erank.mean()),
            "avg_delta_dr_norm": float(d_dr_norm.mean()),
            "avg_delta_ffi": float(d_ffi.mean()),
            "spearman_rho": float(rho),
            "spearman_p": float(p_val),
            "n_tasks": int(len(piv)),
        }
    return results


def run_stratified_wilcoxon(
    df_31: pd.DataFrame,
    df_home: pd.DataFrame,
    metric: str = "Target_Acc",
) -> pd.DataFrame:
    """
    Section 5.6: Stratified Wilcoxon signed-rank test comparing CDAN vs. DANN
    across Regime I (N = 80 paired runs) and Regime II (N = 100 paired runs).
    """
    df_all = pd.concat([df_31, df_home], ignore_index=True)
    df_all["Regime"] = df_all["Origen_norm"].apply(assign_geometric_regime)

    rows: List[Dict[str, object]] = []
    for regime in ["Regime I (Diffuse)", "Regime II (Compact)"]:
        sub = df_all[df_all["Regime"] == regime]
        dann_s = sub[sub["Metodo"] == "DANN"].set_index(["Origen_norm", "Destino_norm", "Seed"])[metric]
        cdan_s = sub[sub["Metodo"] == "CDAN"].set_index(["Origen_norm", "Destino_norm", "Seed"])[metric]

        aligned = pd.concat([cdan_s, dann_s], axis=1, keys=["CDAN", "DANN"]).dropna()
        stat, p_val = wilcoxon(aligned["CDAN"], aligned["DANN"], zero_method="zsplit")
        rows.append({
            "Regime": regime,
            "Paired_Samples_N": int(len(aligned)),
            "Wilcoxon_W": float(stat),
            "p_value": float(p_val),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run statistical diagnostics and print all manuscript tables.")
    parser.add_argument("--results_dir", type=str, default="./results", help="Directory containing summary CSVs")
    parser.add_argument("--tau", type=float, default=0.01, help="Diagnostic threshold tau (default: 0.01)")
    args = parser.parse_args()

    df_31 = load_benchmark_csv(os.path.join(args.results_dir, "office31_results_10seeds.csv"))
    df_home = load_benchmark_csv(os.path.join(args.results_dir, "office_home_results_10seeds.csv"))

    print("=== Table 5: Target-Domain Classification Accuracy (%) - Office-31 ===")
    print(summarize_target_accuracy_table(df_31, dataset="office31").to_string(index=False))

    print("\n=== Table 6: Target-Domain Classification Accuracy (%) - Office-Home ===")
    print(summarize_target_accuracy_table(df_home, dataset="office_home").to_string(index=False))

    print("\n=== Table 7: Aggregate Geometry & Spearman Correlation (18 Tasks) ===")
    agg_stats = compute_spearman_and_aggregate_table7(df_31, df_home)
    for method, stats in agg_stats.items():
        print(
            f"{method}: Avg Delta_erank={stats['avg_delta_erank']:+.2f}, "
            f"Avg Delta_DR_tilde={stats['avg_delta_dr_norm']:+.3f}, "
            f"Avg Delta_FFI={stats['avg_delta_ffi']:+.4f}, "
            f"rho={stats['spearman_rho']:.3f} (p={stats['spearman_p']:.3f})"
        )

    print("\n=== Table 8: Feature Geometry Diagnostics (FFI, erank, DR) - Office-31 ===")
    print(summarize_geometric_metrics_table(df_31, dataset="office31").to_string(index=False))

    print("\n=== Table 9: Feature Geometry Diagnostics (FFI, erank, DR) - Office-Home ===")
    print(summarize_geometric_metrics_table(df_home, dataset="office_home").to_string(index=False))

    print("\n=== Table 10: Diagnostic Taxonomy Counts - Office-31 ===")
    tax_31 = summarize_taxonomy_counts(classify_seed_taxonomy(df_31, tau=args.tau))
    print(tax_31.to_string(index=False))

    print("\n=== Table 11: Diagnostic Taxonomy Counts - Office-Home ===")
    tax_home = summarize_taxonomy_counts(classify_seed_taxonomy(df_home, tau=args.tau))
    print(tax_home.to_string(index=False))

    print("\n=== Table 12: Oracle-Gap Ablation - Office-31 ===")
    print(compute_oracle_gap_summary(df_31).to_string(index=False))

    print("\n=== Section 5.6: Stratified Wilcoxon Signed-Rank Test (CDAN vs. DANN) ===")
    wilcoxon_df = run_stratified_wilcoxon(df_31, df_home, metric="Target_Acc")
    print(wilcoxon_df.to_string(index=False))


if __name__ == "__main__":
    main()
