"""
Publication-Quality Figure Generators (Figures 1–10 of the Manuscript).

Generates vector PDF figures styled for Elsevier / Neural Networks:
    - Fig. 1: Feature Flattening Index (FFI) and Effective Rank (erank) on Office-31
    - Fig. 2: Singular Value Scree Plots on Office-31 boundary tasks (W->D vs. D->A)
    - Fig. 3: Feature Flattening Index (FFI) and Effective Rank (erank) on Office-Home
    - Fig. 4: PCA Projections - Severe Collapse (DSLR -> Amazon)
    - Fig. 5: PCA Projections - Stable Control (Webcam -> DSLR)
    - Fig. 6: Training Convergence & Sliding Entropy (Amazon -> Webcam)
    - Fig. 7: Training Convergence & Stable Valley (Webcam -> DSLR)
    - Fig. 8: Singular Value Scree Plots on Office-Home boundary tasks (Ar->Pr vs. Rw->Cl)
    - Fig. 9: PCA Projections - Severe Collapse (Art -> Product)
    - Fig. 10: PCA Projections - Stable Control (Real World -> Clipart)
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA


PALETTE_METHODS = {"Source": "#a6cee3", "DANN": "#1f78b4", "CDAN": "#b2df8a"}
LINE_STYLES = {
    "Source": {"c": "#9ecae1", "ls": "-", "lw": 2.5, "label": "Source-Only"},
    "DANN": {"c": "#1f77b4", "ls": "--", "lw": 2.5, "label": "DANN"},
    "CDAN": {"c": "#b2df8a", "ls": "-.", "lw": 2.5, "label": "CDAN"},
}
C_DOMAIN_SRC = "#3498db"
C_DOMAIN_TGT = "#e74c3c"
METHODS = ["Source", "DANN", "CDAN"]
SEEDS = [42, 10, 99, 123, 777, 11, 22, 33, 44, 55]

OFFICE_HOME_ABBR = {
    "Art": "Ar",
    "Clipart": "Cl",
    "Product": "Pr",
    "Real World": "Rw",
}


def apply_q1_style() -> None:
    """Applies uniform serif typography and clean spine aesthetics."""
    sns.set_theme(style="ticks", context="paper", font_scale=1.2)
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "legend.fontsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
    })


def select_median_seed(
    csv_path: str,
    origen: str,
    destino: str,
    metodo: str = "CDAN",
    fallback_seed: int = 99,
) -> int:
    """Selects the representative seed corresponding to the median Tgt_Erank (anti cherry-picking)."""
    if not os.path.exists(csv_path):
        return fallback_seed

    df = pd.read_csv(csv_path)
    sub = df[
        (df["Origen"].astype(str).str.strip() == origen)
        & (df["Destino"].astype(str).str.strip() == destino)
        & (df["Metodo"].astype(str).str.strip() == metodo)
    ].copy()

    if sub.empty or "Tgt_Erank" not in sub.columns:
        return fallback_seed

    sub = sub.sort_values(by="Tgt_Erank")
    median_idx = len(sub) // 2
    return int(sub.iloc[median_idx]["Seed"])


def extract_and_save_boundary_features(
    origen: str,
    destino: str,
    seed: int,
    dataset: str,
    data_dir: str,
    ckpt_dir: str,
    output_npy_dir: str,
) -> None:
    """Extracts Z^s and Z^t (d=256) from saved checkpoints for Scree and PCA visualizations."""
    import torch

    try:
        from .data_loader import get_dataloaders
        from .models import CDANModel, DANNModel
        from .trainer import extract_features_and_evaluate
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from src.data_loader import get_dataloaders
        from src.models import CDANModel, DANNModel
        from src.trainer import extract_features_and_evaluate

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 31 if dataset == "office31" else 65
    os.makedirs(output_npy_dir, exist_ok=True)

    _, val_source = get_dataloaders(data_dir, origen, batch_size=32, is_source=True)
    target_loader = get_dataloaders(data_dir, destino, batch_size=32, is_source=False)

    src_slug = origen.replace(" ", "_")
    tgt_slug = destino.replace(" ", "_")

    for metodo in METHODS:
        if metodo == "CDAN":
            model = CDANModel(num_classes=num_classes).to(device)
        else:
            model = DANNModel(num_classes=num_classes).to(device)

        ckpt_path = os.path.join(ckpt_dir, f"best_model_{metodo}_{src_slug}_to_{tgt_slug}_seed{seed}.pth")
        if not os.path.exists(ckpt_path):
            print(f"[WARN] Checkpoint not found for feature extraction: {ckpt_path}")
            continue

        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        Z_s, _, _ = extract_features_and_evaluate(model, val_source, device)
        Z_t, _, _ = extract_features_and_evaluate(model, target_loader, device)

        sufijo = f"{metodo}_{origen}_to_{destino}"
        np.save(os.path.join(output_npy_dir, f"Z_source_{sufijo}.npy"), Z_s)
        np.save(os.path.join(output_npy_dir, f"Z_target_{sufijo}.npy"), Z_t)


def plot_ffi_erank_bars(csv_path: str, output_path: str, dataset: str = "office31") -> None:
    """Generates Fig. 1 (Office-31) or Fig. 3 (Office-Home) bar charts."""
    apply_q1_style()
    df = pd.read_csv(csv_path)

    if dataset == "office31":
        df["Tarea"] = df["Origen"].str[0].str.upper() + r" $\rightarrow$ " + df["Destino"].str[0].str.upper()
        rotate_x = False
    else:
        df["Tarea"] = (
            df["Origen"].map(OFFICE_HOME_ABBR)
            + r" $\rightarrow$ "
            + df["Destino"].map(OFFICE_HOME_ABBR)
        )
        rotate_x = True

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    seaborn_major_minor = tuple(int(x) for x in sns.__version__.split(".")[:2])
    err_param = {"err_kws": {"linewidth": 1.2}} if seaborn_major_minor >= (0, 13) else {"errwidth": 1.2}

    sns.barplot(
        data=df, x="Tarea", y="Src_FFI", hue="Metodo", ax=axes[0],
        capsize=0.05, edgecolor="black", palette=PALETTE_METHODS, alpha=0.9, **err_param,
    )
    axes[0].set_title("Feature Flattening Index (FFI)", pad=12, fontsize=12)
    axes[0].set_ylabel("FFI")
    axes[0].set_xlabel("")
    axes[0].legend(title="", frameon=True, facecolor="white", edgecolor="black")
    axes[0].text(-0.08, 1.06, "(a)", transform=axes[0].transAxes, fontsize=13, fontweight="normal")

    sns.barplot(
        data=df, x="Tarea", y="Src_Erank", hue="Metodo", ax=axes[1],
        capsize=0.05, edgecolor="black", palette=PALETTE_METHODS, alpha=0.9, **err_param,
    )
    axes[1].set_title("Effective Rank (erank)", pad=12, fontsize=12)
    axes[1].set_ylabel("erank")
    axes[1].set_xlabel("")
    axes[1].get_legend().remove()
    axes[1].text(-0.08, 1.06, "(b)", transform=axes[1].transAxes, fontsize=13, fontweight="normal")

    if rotate_x:
        for ax in axes:
            ax.set_xticks(ax.get_xticks())
            ax.set_xticklabels(ax.get_xticklabels(), ha="right")
            ax.tick_params(axis="x", labelsize=8, rotation=45)
            ax.tick_params(axis="y", labelsize=8)

    plt.suptitle("Latent Representation Geometry Metrics", y=1.02, fontsize=15)
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_scree_comparison(features_dir: str, tasks: List[Dict[str, str]], output_path: str) -> None:
    """Generates Fig. 2 (Office-31) or Fig. 8 (Office-Home) singular value scree plots."""
    apply_q1_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True, dpi=300)

    for idx, task in enumerate(tasks):
        ax = axes[idx]
        origen, destino = task["origen"], task["destino"]
        for metodo in METHODS:
            sufijo = f"{metodo}_{origen}_to_{destino}"
            feat_tgt = np.load(os.path.join(features_dir, f"Z_target_{sufijo}.npy"))
            centered = feat_tgt - np.mean(feat_tgt, axis=0)
            _, sv, _ = np.linalg.svd(centered, full_matrices=False)
            sv_norm = sv / sv[0]

            ax.plot(
                np.arange(1, 101),
                sv_norm[:100],
                color=LINE_STYLES[metodo]["c"],
                linestyle=LINE_STYLES[metodo]["ls"],
                linewidth=LINE_STYLES[metodo]["lw"],
                label=LINE_STYLES[metodo]["label"],
            )

        ax.set_title(task["titulo"], fontsize=12, pad=10)
        ax.text(-0.08, 1.06, task["label"], transform=ax.transAxes, fontsize=13, fontweight="normal")
        ax.set_xlabel("Singular Value Index", fontsize=12)
        ax.set_xlim(-5, 105)
        ax.set_ylim(0, 1.05)
        ax.grid(True, linestyle=":", alpha=0.6)
        if idx == 0:
            ax.set_ylabel("Normalized Magnitude", fontsize=12)
        if idx == 1:
            ax.legend(loc="upper right", frameon=False, fontsize=11)

    plt.suptitle("Singular Value Spectrum", y=1.02, fontsize=15)
    sns.despine()
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_pca_grid(
    features_dir: str,
    origen: str,
    destino: str,
    title: str,
    output_path: str,
) -> None:
    """Generates 1x3 PCA projection grids (Figs. 4, 5, 9, and 10)."""
    apply_q1_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True, sharex=True, dpi=300)
    panel_labels = ["(a)", "(b)", "(c)"]
    method_titles = ["Source-Only", "DANN", "CDAN"]
    stroke = [pe.withStroke(linewidth=2.5, foreground="white")]

    for i, metodo in enumerate(METHODS):
        ax = axes[i]
        sufijo = f"{metodo}_{origen}_to_{destino}"
        feat_src = np.load(os.path.join(features_dir, f"Z_source_{sufijo}.npy"))
        feat_tgt = np.load(os.path.join(features_dir, f"Z_target_{sufijo}.npy"))

        x_pca = PCA(n_components=2).fit_transform(np.vstack((feat_src, feat_tgt)))
        n_src = feat_src.shape[0]
        pca_src, pca_tgt = x_pca[:n_src, :], x_pca[n_src:, :]

        ax.scatter(
            pca_src[:, 0], pca_src[:, 1],
            c=C_DOMAIN_SRC, marker="s", s=18, alpha=0.8, label="Source",
            edgecolors="white", linewidths=0.6, zorder=2,
        )
        ax.scatter(
            pca_tgt[:, 0], pca_tgt[:, 1],
            c=C_DOMAIN_TGT, marker="x", s=20, alpha=0.8, label="Target",
            linewidths=1.2, path_effects=stroke, zorder=3,
        )

        ax.set_title(method_titles[i], fontsize=12, pad=10)
        ax.text(-0.08, 1.06, panel_labels[i], transform=ax.transAxes, fontsize=13, fontweight="normal")
        ax.set_xlabel("PC 1", fontsize=12)
        ax.set_xlim(-20, 20)
        ax.set_ylim(-20, 20)
        if i == 0:
            ax.set_ylabel("PC 2", fontsize=12)
            ax.legend(loc="upper right", frameon=False, markerscale=1.5)

    plt.suptitle(title, y=1.02, fontsize=15)
    sns.despine()
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_convergence_grid(
    logs_dir: str,
    origen: str,
    destino: str,
    title: str,
    output_path: str,
    seeds: List[int] = SEEDS,
) -> None:
    """Generates 1x3 per-epoch training convergence & target entropy plots (Figs. 6 & 7)."""
    apply_q1_style()
    fig, axes = plt.subplots(1, len(METHODS), figsize=(15, 5), sharey=True)

    color_loss = "#4c72b0"
    color_ent = "#c44e52"
    color_acc = "#4c4c4c"
    panel_labels = ["(a)", "(b)", "(c)"]

    legends = [
        plt.Line2D([0], [0], color=color_acc, lw=1.5, ls=":", label=r"Source Accuracy ($\pm 1\sigma$)"),
        plt.Line2D([0], [0], color=color_loss, lw=1.5, alpha=0.5, label=r"Train Loss ($\pm 1\sigma$)"),
        plt.Line2D([0], [0], color=color_ent, lw=1.8, ls="--", label=r"Target Entropy ($\pm 1\sigma$)"),
        plt.Line2D([0], [0], color="#800080", lw=2.0, ls="-", label=r"Mean Selection ($\pm 1\sigma$)"),
    ]

    fig.text(0.5, 1.05, title, ha="center", va="center", fontsize=15)

    for col_idx, metodo in enumerate(METHODS):
        ax_left = axes[col_idx]
        ax_right = ax_left.twinx()
        loss_col = "train_loss_cls" if metodo in ["DANN", "CDAN"] else "train_loss"

        df_list, best_epochs = [], []
        for seed in seeds:
            path = os.path.join(logs_dir, f"history_{metodo}_{origen}_to_{destino}_seed{seed}.csv")
            df_seed = pd.read_csv(path)
            df_seed.columns = df_seed.columns.str.strip()
            df_seed["Seed"] = seed
            df_list.append(df_seed)
            best_epochs.append(df_seed.loc[df_seed["val_target_entropy"].idxmin(), "epoch"])

        df_plot = pd.concat(df_list, ignore_index=True)

        sns.lineplot(
            data=df_plot, x="epoch", y="val_source_acc", ax=ax_left,
            color=color_acc, errorbar="sd", linewidth=1.5, linestyle=":",
        )
        sns.lineplot(
            data=df_plot, x="epoch", y=loss_col, ax=ax_right,
            color=color_loss, errorbar="sd", linewidth=1.5, alpha=0.5,
        )
        sns.lineplot(
            data=df_plot, x="epoch", y="val_target_entropy", ax=ax_right,
            color=color_ent, errorbar="sd", linewidth=1.8, linestyle="--",
        )

        mean_ep = float(np.mean(best_epochs))
        std_ep = float(np.std(best_epochs))
        ax_left.axvline(x=mean_ep, color="#800080", linestyle="-", linewidth=2)
        ax_left.axvspan(mean_ep - std_ep, mean_ep + std_ep, color="gray", alpha=0.25)

        if origen == "amazon" and destino == "webcam":
            if metodo in ["DANN", "CDAN"]:
                ax_left.hlines(75, 1, 20, color=color_acc, linewidth=1.5)
                ax_left.vlines(1, 73, 77, color=color_acc, linewidth=1.5)
                ax_left.vlines(20, 73, 77, color=color_acc, linewidth=1.5)
                ax_left.text(10.5, 70, "Adversarial\nDisruption", color=color_acc, ha="center", va="bottom", fontsize=10)
            if metodo == "DANN":
                ax_right.annotate(
                    "No\nConvergence", xy=(49, 1.0), xytext=(28, 0.2),
                    arrowprops=dict(facecolor=color_ent, shrink=0.05, width=1.5, headwidth=6, alpha=0.8),
                    fontsize=10, color=color_ent, ha="center",
                )

        ax_left.set_title(f"{metodo}", fontsize=12, pad=15)
        ax_left.text(-0.1, 1.05, panel_labels[col_idx], transform=ax_left.transAxes, fontsize=13)
        ax_left.set_ylim(0, 100)
        ax_left.set_yticks(np.arange(0, 101, 20))
        ax_right.set_ylim(0, 3.5)
        ax_right.set_yticks(np.arange(0.0, 3.6, 0.5))
        ax_left.set_xlabel("Epochs", fontsize=12)

        if col_idx == 0:
            ax_left.set_ylabel("Source Accuracy (%)", color=color_acc, fontsize=12)
        else:
            ax_left.set_ylabel("")
            ax_left.tick_params(labelleft=True)

        if col_idx == 2:
            ax_right.set_ylabel("Loss / Target Entropy", fontsize=12)
        else:
            ax_right.set_ylabel("")
            ax_right.set_yticklabels([])

        ax_left.tick_params(axis="y", labelcolor=color_acc)
        ax_left.grid(True, linestyle=":", alpha=0.6)
        if ax_left.get_legend():
            ax_left.get_legend().remove()
        if ax_right.get_legend():
            ax_right.get_legend().remove()

    sns.despine(right=False)
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    fig.legend(handles=legends, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=True, edgecolor="black", fontsize=10)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Figures 1–10 for the manuscript.")
    parser.add_argument("--results_dir", type=str, default="./results")
    parser.add_argument("--logs_dir", type=str, default="./logs")
    parser.add_argument("--output_dir", type=str, default="./figures")
    parser.add_argument("--ckpt_dir", type=str, default="./checkpoints")
    parser.add_argument("--office31_dir", type=str, default="./data/office31")
    parser.add_argument("--office_home_dir", type=str, default="./data/office_home")
    parser.add_argument("--extract_features", action="store_true", help="Extract .npy embeddings from checkpoints")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Bar plots (Figs. 1 & 3)
    csv_31 = os.path.join(args.results_dir, "office31_results_10seeds.csv")
    csv_home = os.path.join(args.results_dir, "office_home_results_10seeds.csv")
    if os.path.exists(csv_31):
        plot_ffi_erank_bars(csv_31, os.path.join(args.output_dir, "Fig1_Flattening_Erank_Office31.pdf"), dataset="office31")
    if os.path.exists(csv_home):
        plot_ffi_erank_bars(csv_home, os.path.join(args.output_dir, "Fig3_Flattening_Erank_Office_Home.pdf"), dataset="office_home")

    if args.extract_features:
        feat_31_dir = os.path.join(args.results_dir, "features_office31_npy")
        seed_da = select_median_seed(csv_31, "dslr", "amazon", "CDAN", fallback_seed=99)
        seed_wd = select_median_seed(csv_31, "webcam", "dslr", "CDAN", fallback_seed=99)
        extract_and_save_boundary_features("dslr", "amazon", seed_da, "office31", args.office31_dir, args.ckpt_dir, feat_31_dir)
        extract_and_save_boundary_features("webcam", "dslr", seed_wd, "office31", args.office31_dir, args.ckpt_dir, feat_31_dir)

        feat_home_dir = os.path.join(args.results_dir, "features_office_home_npy")
        seed_ap = select_median_seed(csv_home, "Art", "Product", "CDAN", fallback_seed=99)
        seed_rc = select_median_seed(csv_home, "Real World", "Clipart", "CDAN", fallback_seed=777)
        extract_and_save_boundary_features("Art", "Product", seed_ap, "office_home", args.office_home_dir, args.ckpt_dir, feat_home_dir)
        extract_and_save_boundary_features("Real World", "Clipart", seed_rc, "office_home", args.office_home_dir, args.ckpt_dir, feat_home_dir)

    # Convergence plots (Figs. 6 & 7, checks results/history_boundary first, then logs_dir)
    hist_dir = os.path.join(args.results_dir, "history_boundary")
    if not os.path.isdir(hist_dir):
        hist_dir = args.logs_dir
    sample_hist = os.path.join(hist_dir, f"history_Source_amazon_to_webcam_seed{SEEDS[0]}.csv")
    if os.path.exists(sample_hist):
        plot_convergence_grid(
            hist_dir, "amazon", "webcam",
            r"Delayed Convergence (Amazon $\rightarrow$ Webcam)",
            os.path.join(args.output_dir, "Fig6_Delayed_Covergence.pdf"),
        )
        plot_convergence_grid(
            hist_dir, "webcam", "dslr",
            r"Stable Geometric Control (Webcam $\rightarrow$ DSLR)",
            os.path.join(args.output_dir, "Fig7_Stable_Covergence.pdf"),
        )

    # Spectral Scree & PCA plots (Figs. 2, 4, 5 for Office-31; Figs. 8, 9, 10 for Office-Home)
    feat_31 = os.path.join(args.results_dir, "features_office31_npy")
    if not os.path.isdir(feat_31):
        feat_31 = os.path.join(args.logs_dir, "features_office31_npy")
    if os.path.isdir(feat_31):
        plot_scree_comparison(
            feat_31,
            [
                {"origen": "webcam", "destino": "dslr", "label": "(a)", "titulo": r"Stable Control (Webcam $\rightarrow$ DSLR)"},
                {"origen": "dslr", "destino": "amazon", "label": "(b)", "titulo": r"Severe Collapse (DSLR $\rightarrow$ Amazon)"},
            ],
            os.path.join(args.output_dir, "Fig2_Scree_Plots_Boundary_Tasks_Office31.pdf"),
        )
        plot_pca_grid(
            feat_31, "dslr", "amazon",
            r"PCA Latent Space Projections - Severe Collapse (DSLR $\rightarrow$ Amazon)",
            os.path.join(args.output_dir, "Fig4_PCA_Projections_Collapse.pdf"),
        )
        plot_pca_grid(
            feat_31, "webcam", "dslr",
            r"PCA Latent Space Projections - Stable Control (Webcam $\rightarrow$ DSLR)",
            os.path.join(args.output_dir, "Fig5_PCA_Projections_Stable.pdf"),
        )

    feat_home = os.path.join(args.results_dir, "features_office_home_npy")
    if not os.path.isdir(feat_home):
        feat_home = os.path.join(args.logs_dir, "features_office_home_npy")
    if os.path.isdir(feat_home):
        plot_scree_comparison(
            feat_home,
            [
                {"origen": "Art", "destino": "Product", "label": "(a)", "titulo": r"Severe Collapse (Art $\rightarrow$ Product)"},
                {"origen": "Real World", "destino": "Clipart", "label": "(b)", "titulo": r"Stable Control (Real World $\rightarrow$ Clipart)"},
            ],
            os.path.join(args.output_dir, "Fig8_Scree_Plots_Boundary_Tasks_Office_home.pdf"),
        )
        plot_pca_grid(
            feat_home, "Art", "Product",
            r"PCA Latent Space Projections - Severe Collapse (Art $\rightarrow$ Product)",
            os.path.join(args.output_dir, "Fig9_PCA_Projections_Collapse_OfficeHome.pdf"),
        )
        plot_pca_grid(
            feat_home, "Real World", "Clipart",
            r"PCA Latent Space Projections - Stable Control (Real World $\rightarrow$ Clipart)",
            os.path.join(args.output_dir, "Fig10_PCA_Projections_Stable_OfficeHome.pdf"),
        )

    print(f"[DONE] Figures exported to '{args.output_dir}'.")


if __name__ == "__main__":
    main()
