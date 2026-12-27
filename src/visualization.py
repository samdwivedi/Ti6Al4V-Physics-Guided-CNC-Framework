"""Publication-quality 300-DPI visualizations for the Ti-6Al-4V CNC turning study."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from src.explainability import FEATURE_LABELS
from src.metrics import compute_correlation_matrices

NAVY = "#1B365D"
TEAL = "#1F7A8C"
CORAL = "#C84B31"
GOLD = "#D99B26"
SLATE = "#5C6B73"
GREEN = "#2E7D32"


def configure_style(dpi: int = 300) -> None:
    """Apply consistent serif publication styling across all figures."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "figure.dpi": dpi,
    })


def plot_eda_dashboard(df: pd.DataFrame, out_path: Path, dpi: int = 300) -> Path:
    """4-panel EDA dashboard: VB KDE, Ra vs f power fit, centre-point repeatability, CV %."""
    configure_style(dpi)
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 8.2))
    plt.subplots_adjust(hspace=0.35, wspace=0.28)

    # (a) VB histogram + KDE
    ax = axes[0, 0]
    vb = df["VB"].values
    ax.hist(vb, bins=8, density=True, color=SLATE, edgecolor="black", alpha=0.72, label="Histogram")
    xs = np.linspace(max(0, vb.min() - 25), vb.max() + 30, 200)
    kde = stats.gaussian_kde(vb)
    ax.plot(xs, kde(xs), color=CORAL, linewidth=2.0, label="KDE")
    ax.axvline(np.mean(vb), color=GOLD, linestyle="--", linewidth=1.6, label=f"Mean = {np.mean(vb):.1f} µm")
    ax.axvline(np.median(vb), color=NAVY, linestyle=":", linewidth=1.6, label=f"Median = {np.median(vb):.1f} µm")
    ax.set_title("(a) Flank Wear ($V_B$) Distribution")
    ax.set_xlabel("Flank Wear, $V_B$ (µm)")
    ax.set_ylabel("Density")
    ax.legend(frameon=True, facecolor="white")
    ax.grid(alpha=0.25, linestyle="--")

    # (b) Ra vs Feed rate colored by DoC
    ax = axes[0, 1]
    sc = ax.scatter(df["f"], df["Ra"], c=df["ap"], cmap="viridis", s=60, edgecolor="black", linewidth=0.6, zorder=4)
    slope, intercept = np.polyfit(np.log(df["f"]), np.log(df["Ra"]), 1)
    f_grid = np.linspace(df["f"].min(), df["f"].max(), 100)
    rs_val, _ = stats.spearmanr(df["f"], df["Ra"])
    ax.plot(f_grid, np.exp(intercept) * (f_grid ** slope), "--", color=CORAL, linewidth=1.6,
            label=f"Power fit: $R_a \\propto f^{{{slope:.2f}}}$\n$r_s = {rs_val:+.3f}$")
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("Depth of Cut, $a_p$ (mm)")
    ax.set_title("(b) Surface Roughness ($R_a$) vs. Feed Rate ($f$)")
    ax.set_xlabel("Feed Rate, $f$ (mm/rev)")
    ax.set_ylabel("Surface Roughness, $R_a$ (µm)")
    ax.legend(frameon=True, facecolor="white", loc="upper left")
    ax.grid(alpha=0.25, linestyle="--")

    # (c) Centre-point repeatability (VB)
    ax = axes[1, 0]
    cp = df[df["PtType"] == 0].copy()
    cp_mean = cp["VB"].mean()
    cp_sd = cp["VB"].std(ddof=1)
    cp_cv = 100.0 * cp_sd / cp_mean
    labels = [f"Run {int(r)}" for r in cp["RunOrder"]]
    bars = ax.bar(labels, cp["VB"].values, color=TEAL, edgecolor="black", alpha=0.88, width=0.55)
    ax.axhline(cp_mean, color=CORAL, linestyle="--", linewidth=1.5, label=f"Mean = {cp_mean:.1f} µm")
    ax.axhspan(cp_mean - cp_sd, cp_mean + cp_sd, color=CORAL, alpha=0.14, label=f"$\\pm$1 SD ({cp_sd:.1f} µm)")
    for b, v in zip(bars, cp["VB"].values):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_title(f"(c) Centre-Point Repeatability ($V_B$, CV = {cp_cv:.1f}%)")
    ax.set_xlabel("CCD Centre-Point Replicate")
    ax.set_ylabel("Flank Wear, $V_B$ (µm)")
    ax.set_ylim(0, max(cp["VB"].values) * 1.35)
    ax.legend(frameon=True, facecolor="white", loc="upper right")
    ax.grid(alpha=0.25, linestyle="--", axis="y")

    # (d) CV (%) across variables
    ax = axes[1, 1]
    cv_cols = ["Vc", "f", "ap", "Time_s", "VB", "Kz", "Ra", "Rz"]
    cv_labels = ["$V_c$", "$f$", "$a_p$", "$t_c$", "$V_B$", "$K_z$", "$R_a$", "$R_z$"]
    cvs = [100.0 * df[c].std(ddof=1) / df[c].mean() for c in cv_cols]
    cols = [NAVY] * 4 + [CORAL] * 4
    bars = ax.bar(cv_labels, cvs, color=cols, edgecolor="black", alpha=0.88)
    for b, v in zip(bars, cvs):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8)
    ax.set_title("(d) Coefficient of Variation (CV %) by Variable")
    ax.set_xlabel("Process Inputs (Navy) & Measured Responses (Coral)")
    ax.set_ylabel("Coefficient of Variation (%)")
    ax.set_ylim(0, max(cvs) * 1.18)
    ax.grid(alpha=0.25, linestyle="--", axis="y")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_distributions_and_boxplots(df: pd.DataFrame, out_path: Path, dpi: int = 300) -> Path:
    """Histograms and box plots for primary and additional responses."""
    configure_style(dpi)
    targets = [
        ("VB", "Flank Wear, $V_B$ (µm)", NAVY),
        ("Kz", "Crater Wear, $K_z$ (µm)", TEAL),
        ("Ra", "Roughness, $R_a$ (µm)", CORAL),
        ("Rz", "Roughness, $R_z$ (µm)", GOLD),
        ("Sa", "Areal Roughness, $S_a$ (µm)", SLATE),
        ("Sz", "Areal Roughness, $S_z$ (µm)", GREEN),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.8))
    plt.subplots_adjust(hspace=0.38, wspace=0.28)
    for ax, (col, lbl, c) in zip(axes.ravel(), targets):
        vals = df[col].values
        ax.hist(vals, bins=7, color=c, edgecolor="black", alpha=0.72)
        ax.axvline(np.mean(vals), color="black", linestyle="--", linewidth=1.3, label=f"Mean={np.mean(vals):.2f}")
        ax.axvline(np.median(vals), color=CORAL if c != CORAL else NAVY, linestyle=":", linewidth=1.4, label=f"Med={np.median(vals):.2f}")
        ax.set_title(lbl)
        ax.set_xlabel(lbl)
        ax.set_ylabel("Count")
        ax.legend(fontsize=7.5, frameon=True, facecolor="white")
        ax.grid(alpha=0.25, linestyle="--", axis="y")
    fig.suptitle("Response Variable Distributions Across All 20 Original CCD Runs", fontsize=11.5, fontweight="bold", y=1.02)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_correlation_matrices(df: pd.DataFrame, out_path: Path, dpi: int = 300) -> Path:
    """Side-by-side Pearson and Spearman correlation matrices with p-value significance stars."""
    configure_style(dpi)
    cols = ["Vc", "f", "ap", "Time_s", "VB", "Kz", "Ra", "Rz"]
    labels = ["$V_c$", "$f$", "$a_p$", "$t_c$", "$V_B$", "$K_z$", "$R_a$", "$R_z$"]
    pear_r, pear_p, spear_r, spear_p = compute_correlation_matrices(df, cols)

    def _annot(rmat, pmat):
        ann = np.empty(rmat.shape, dtype=object)
        for i in range(rmat.shape[0]):
            for j in range(rmat.shape[1]):
                r = rmat.iloc[i, j]
                p = pmat.iloc[i, j]
                stars = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
                ann[i, j] = f"{r:+.2f}\n{stars}" if (i != j and stars) else f"{r:+.2f}"
        return ann

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4))
    plt.subplots_adjust(wspace=0.22)
    for ax, rmat, pmat, title in [
        (axes[0], pear_r, pear_p, "(a) Pearson Linear Correlation ($r$)"),
        (axes[1], spear_r, spear_p, "(b) Spearman Rank Correlation ($r_s$)"),
    ]:
        sns.heatmap(
            rmat, vmin=-1, vmax=1, cmap="RdBu_r", center=0,
            annot=_annot(rmat, pmat), fmt="", square=True, linewidths=0.5,
            xticklabels=labels, yticklabels=labels, ax=ax,
            annot_kws={"size": 7.8}, cbar_kws={"shrink": 0.85},
        )
        ax.set_title(title)

    fig.suptitle("Correlation Matrices — Ti-6Al-4V 20-Run CCD Dataset (* p<0.05, ** p<0.01, *** p<0.001)",
                 fontsize=11.5, fontweight="bold", y=1.02)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_ccd_and_run78(df: pd.DataFrame, out_path: Path, dpi: int = 300) -> Path:
    """3D rotatable CCD geometry + Run 7 & Run 8 surface-roughness investigation."""
    configure_style(dpi)
    fig = plt.figure(figsize=(11.2, 4.8))
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    pt_styles = {
        1: ("Factorial (PtType=1)", NAVY, "o"),
        -1: ("Axial (PtType=-1)", CORAL, "^"),
        0: ("Centre (PtType=0)", GREEN, "s"),
    }
    for pt, (lbl, col, mk) in pt_styles.items():
        sub = df[df["PtType"] == pt]
        ax1.scatter(sub["Vc"], sub["f"], sub["ap"], c=col, marker=mk, s=55, edgecolor="black", linewidth=0.5, label=lbl)
    ax1.set_title("(a) 20-Run Rotatable CCD Factor Space")
    ax1.set_xlabel("$V_c$ (m/min)")
    ax1.set_ylabel("$f$ (mm/rev)")
    ax1.set_zlabel("$a_p$ (mm)")
    ax1.legend(loc="upper left", fontsize=7.6)

    ax2 = fig.add_subplot(1, 2, 2)
    normal = df[~df["RunOrder"].isin([7, 8])]
    anom = df[df["RunOrder"].isin([7, 8])]
    ax2.scatter(normal["Ra"], normal["Sa"], color=TEAL, s=60, edgecolor="black", label="Other 18 Runs")
    ax2.scatter(anom["Ra"], anom["Sa"], color=CORAL, marker="D", s=85, edgecolor="black", zorder=5, label="Runs 7 & 8 (Unusual)")
    for _, row in anom.iterrows():
        ax2.annotate(
            f"Run {int(row['RunOrder'])}\n(Ra={row['Ra']:.2f}, Sa={row['Sa']:.2f})",
            (row["Ra"], row["Sa"]), textcoords="offset points", xytext=(8, -6),
            fontsize=8, fontweight="bold", color=CORAL,
        )
    ax2.set_title("(b) Run 7 & Run 8 Roughness Audit ($S_a$ vs. $R_a$, Original)")
    ax2.set_xlabel("Profile Roughness, $R_a$ (µm)")
    ax2.set_ylabel("Areal Roughness, $S_a$ (µm)")
    ax2.legend(frameon=True, facecolor="white")
    ax2.grid(alpha=0.25, linestyle="--")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_pred_vs_measured_vb(loocv_results: Dict[str, Any], out_path: Path, dpi: int = 300) -> Path:
    """LOOCV 1:1 parity scatter plots for SVR, Random Forest, LSBoost, and PINN on VB."""
    configure_style(dpi)
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 8.2))
    plt.subplots_adjust(hspace=0.32, wspace=0.25)
    plot_models = ["SVR", "Random Forest", "LSBoost", "PINN"]
    m_colors = [SLATE, TEAL, GOLD, NAVY]
    y_vb = loocv_results["VB"]["y_true"]

    for idx, (m_name, col) in enumerate(zip(plot_models, m_colors)):
        ax = axes[idx // 2, idx % 2]
        yp = loocv_results["VB"]["preds"][m_name]
        met = loocv_results["VB"]["metrics"][m_name]
        lims = [20, 185]
        ax.plot(lims, lims, "k--", linewidth=1.2, label="Ideal (1:1)")
        ax.fill_between(lims, [l * 0.85 for l in lims], [l * 1.15 for l in lims], color=col, alpha=0.10, label="$\\pm 15\\%$ band")
        ax.scatter(y_vb, yp, color=col, s=55, edgecolor="black", linewidth=0.6, zorder=4, label="LOOCV Samples")
        for k in range(len(y_vb)):
            if abs(yp[k] - y_vb[k]) > 18 or y_vb[k] > 100:
                ax.annotate(f"#{k + 1}", (y_vb[k], yp[k]), textcoords="offset points", xytext=(4, 3), fontsize=7.5)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_title(f"({chr(97 + idx)}) {m_name} — Flank Wear ($V_B$)")
        ax.set_xlabel("Measured $V_B$ (µm)")
        ax.set_ylabel("Predicted $V_B$ (µm)")
        box_txt = f"RMSE = {met['RMSE']:.2f} µm\nMAE = {met['MAE']:.2f} µm\nMAPE = {met['MAPE']:.1f}%"
        ax.text(0.05, 0.94, box_txt, transform=ax.transAxes, va="top", fontsize=8.2,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=col, alpha=0.92))
        ax.legend(loc="lower right", frameon=True, facecolor="white")
        ax.grid(alpha=0.25, linestyle="--")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_model_comparison(loocv_results: Dict[str, Any], out_path: Path, dpi: int = 300) -> Path:
    """Comparative LOOCV RMSE & MAE bar charts across all 5 models for VB and Ra."""
    configure_style(dpi)
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.2))
    plt.subplots_adjust(hspace=0.38, wspace=0.26)
    comp_models = ["SVR", "Random Forest", "LSBoost", "PISRE-NF", "PINN"]
    bar_cols = [SLATE, "#3A7CA5", GOLD, TEAL, NAVY]

    for row_idx, (tcol, tlabel, unit) in enumerate([
        ("VB", "Flank Wear ($V_B$)", "µm"),
        ("Ra", "Surface Roughness ($R_a$)", "µm"),
    ]):
        rmses = [loocv_results[tcol]["metrics"][m]["RMSE"] for m in comp_models]
        maes = [loocv_results[tcol]["metrics"][m]["MAE"] for m in comp_models]

        for col_idx, (vals, mname) in enumerate([(rmses, "RMSE"), (maes, "MAE")]):
            ax = axes[row_idx, col_idx]
            best_i = int(np.argmin(vals))
            bars = ax.bar(comp_models, vals, color=bar_cols, edgecolor="black", linewidth=0.8, alpha=0.9)
            bars[best_i].set_edgecolor(CORAL)
            bars[best_i].set_linewidth(2.2)
            for k, (b, v) in enumerate(zip(bars, vals)):
                tag = f"Best\n{v:.2f}" if k == best_i else f"{v:.2f}"
                ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.025, tag, ha="center", va="bottom",
                        fontsize=8, fontweight=("bold" if k == best_i else "normal"),
                        color=(CORAL if k == best_i else "black"))
            ax.set_title(f"({chr(97 + 2 * row_idx + col_idx)}) {tlabel} — LOOCV {mname} ({unit})")
            ax.set_ylabel(f"{mname} ({unit})")
            ax.set_ylim(0, max(vals) * 1.24)
            ax.tick_params(axis="x", rotation=14)
            ax.grid(alpha=0.25, linestyle="--", axis="y")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_residuals_profile(loocv_results: Dict[str, Any], out_path: Path, dpi: int = 300) -> Path:
    """Measured vs LOOCV-predicted VB profile and sample-level PINN residuals."""
    configure_style(dpi)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.2, 6.8), sharex=True)
    plt.subplots_adjust(hspace=0.24)
    runs = np.arange(1, 21)
    y_vb = loocv_results["VB"]["y_true"]

    ax1.plot(runs, y_vb, "ko-", linewidth=1.8, markersize=5.5, label="Measured $V_B$")
    ax1.plot(runs, loocv_results["VB"]["preds"]["Random Forest"], "s--", color=TEAL, linewidth=1.2, markersize=4.5, alpha=0.85, label="Random Forest (LOOCV)")
    ax1.plot(runs, loocv_results["VB"]["preds"]["PISRE-NF"], "^:", color=GOLD, linewidth=1.3, markersize=4.8, alpha=0.9, label="PISRE-NF (LOOCV)")
    ax1.plot(runs, loocv_results["VB"]["preds"]["PINN"], "D-", color=CORAL, linewidth=1.6, markersize=5.0, label="Physics-Guided PINN (LOOCV)")
    ax1.set_title("(a) Measured vs. LOOCV-Predicted Flank Wear ($V_B$) Profile Across 20 CCD Runs")
    ax1.set_ylabel("Flank Wear, $V_B$ (µm)")
    ax1.legend(ncol=2, frameon=True, facecolor="white", loc="upper right")
    ax1.grid(alpha=0.25, linestyle="--")

    res_pinn = loocv_results["VB"]["preds"]["PINN"] - y_vb
    rmse_pinn = loocv_results["VB"]["metrics"]["PINN"]["RMSE"]
    bar_c = [NAVY if r >= 0 else CORAL for r in res_pinn]
    ax2.bar(runs, res_pinn, color=bar_c, width=0.58, edgecolor="black", linewidth=0.6, alpha=0.85)
    ax2.axhline(0, color="black", linewidth=1.0)
    ax2.axhline(rmse_pinn, color=GREEN, linestyle="--", linewidth=1.3, label=f"$+$RMSE ({rmse_pinn:.2f} µm)")
    ax2.axhline(-rmse_pinn, color=GREEN, linestyle="--", linewidth=1.3, label=f"$-$RMSE ($-${rmse_pinn:.2f} µm)")
    ax2.set_title("(b) Sample-Level LOOCV Prediction Residuals ($\\hat{V}_B - V_B$) for Physics-Guided PINN")
    ax2.set_xlabel("CCD Experimental Run Index")
    ax2.set_ylabel("Residual (µm)")
    ax2.set_xticks(runs)
    ax2.legend(frameon=True, facecolor="white", loc="lower right")
    ax2.grid(alpha=0.25, linestyle="--", axis="y")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_shap_global(shap_arrays: Dict[str, np.ndarray], out_path: Path, dpi: int = 300) -> Path:
    """4-panel Exact Coalitional SHAP global importance for VB, Kz, Ra, and Rz."""
    configure_style(dpi)
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.8))
    plt.subplots_adjust(wspace=0.45, hspace=0.38)
    panels = [
        ("VB", "(a) Flank Wear ($V_B$, µm)", NAVY),
        ("Kz", "(b) Crater Wear ($K_z$, µm)", TEAL),
        ("Ra", "(c) Surface Roughness ($R_a$, µm)", CORAL),
        ("Rz", "(d) Max Roughness ($R_z$, µm)", GOLD),
    ]
    for ax, (key, title, col) in zip(axes.ravel(), panels):
        imp = np.mean(np.abs(shap_arrays[key]), axis=0)
        order = np.argsort(imp)
        y_pos = np.arange(4)
        bars = ax.barh(y_pos, imp[order], color=col, edgecolor="black", linewidth=0.7, alpha=0.88, height=0.55)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([FEATURE_LABELS[k] for k in order])
        for b, v in zip(bars, imp[order]):
            ax.text(v + max(imp) * 0.03, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=8)
        ax.set_title(title)
        ax.set_xlabel("Mean |SHAP Value| (µm)")
        ax.set_xlim(0, max(imp) * 1.28)
        ax.grid(alpha=0.25, linestyle="--", axis="x")

    fig.suptitle("Exact Coalitional SHAP Global Feature Importance — Physics-Guided PINN (All 4 Targets)",
                 fontsize=11.5, fontweight="bold", y=1.01)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_shap_local_and_dependence(
    shap_arrays: Dict[str, np.ndarray],
    df: pd.DataFrame,
    out_path: Path,
    dpi: int = 300,
) -> Path:
    """Local SHAP summary (signed distributions) + dependence plots for VB (ap) and Ra (f)."""
    configure_style(dpi)
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0))
    plt.subplots_adjust(wspace=0.35)

    # (a) Local SHAP summary for VB
    ax = axes[0]
    sv_vb = shap_arrays["VB"]
    X_raw = df[["Vc", "f", "ap", "Time_s"]].values
    for k in range(4):
        vals = sv_vb[:, k]
        f_norm = (X_raw[:, k] - X_raw[:, k].min()) / (X_raw[:, k].max() - X_raw[:, k].min() + 1e-8)
        jitter = np.linspace(-0.14, 0.14, len(vals))
        sc = ax.scatter(vals, np.full(len(vals), k) + jitter, c=f_norm, cmap="coolwarm", s=34, edgecolor="black", linewidth=0.4)
    ax.axvline(0, color="black", linestyle="--", linewidth=0.9)
    ax.set_yticks(range(4))
    ax.set_yticklabels(FEATURE_LABELS)
    ax.set_title("(a) Local SHAP Summary ($V_B$)")
    ax.set_xlabel("SHAP Value, $\\phi_j$ (µm)")
    ax.grid(alpha=0.25, linestyle="--", axis="x")
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("Normalized Feature Value")

    # (b) Dependence: ap vs SHAP_VB(ap)
    ax = axes[1]
    ax.scatter(df["ap"], sv_vb[:, 2], color=NAVY, s=55, edgecolor="black", linewidth=0.6)
    ax.axhline(0, color="black", linestyle="--", linewidth=0.9)
    ax.set_title("(b) Dependence: $a_p$ on $V_B$")
    ax.set_xlabel("Depth of Cut, $a_p$ (mm)")
    ax.set_ylabel("SHAP Value for $a_p$ (µm)")
    ax.grid(alpha=0.25, linestyle="--")

    # (c) Dependence: f vs SHAP_Ra(f)
    ax = axes[2]
    ax.scatter(df["f"], shap_arrays["Ra"][:, 1], color=CORAL, s=55, edgecolor="black", linewidth=0.6)
    ax.axhline(0, color="black", linestyle="--", linewidth=0.9)
    ax.set_title("(c) Dependence: $f$ on $R_a$")
    ax.set_xlabel("Feed Rate, $f$ (mm/rev)")
    ax.set_ylabel("SHAP Value for $f$ (µm)")
    ax.grid(alpha=0.25, linestyle="--")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_ppo_optimization(
    history_df: pd.DataFrame,
    pareto_df: pd.DataFrame,
    recommendation: Dict[str, Any],
    out_path: Path,
    dpi: int = 300,
) -> Path:
    """PPO reward convergence curve and surrogate Pareto-optimal trade-off front."""
    configure_style(dpi)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4))
    plt.subplots_adjust(wspace=0.28)

    axes[0].plot(history_df["episode"], history_df["mean_reward"], color=TEAL, alpha=0.35, linewidth=0.9, label="Episodic Reward")
    axes[0].plot(history_df["episode"], history_df["reward_ma20"], color=NAVY, linewidth=2.0, label="20-Episode Moving Avg.")
    axes[0].set_title("(a) PPO Policy Convergence Curve")
    axes[0].set_xlabel("Training Episode")
    axes[0].set_ylabel("Multi-Objective Reward ($r_t$)")
    axes[0].legend(frameon=True, facecolor="white", loc="lower right")
    axes[0].grid(alpha=0.25, linestyle="--")

    is_p = pareto_df["is_pareto_optimal"].values
    axes[1].scatter(pareto_df.loc[~is_p, "VB"], pareto_df.loc[~is_p, "Ra"], c="lightgray", s=14, alpha=0.45, label="Feasible CCD Space")
    sc_p = axes[1].scatter(pareto_df.loc[is_p, "VB"], pareto_df.loc[is_p, "Ra"], c=pareto_df.loc[is_p, "MRR"],
                           cmap="plasma", s=38, edgecolor="black", linewidth=0.4, zorder=4, label="Pareto-Optimal (Surrogate)")
    opt = recommendation["ppo_optimal_compromise_surrogate"]
    axes[1].scatter([opt["VB"]], [opt["Ra"]], color=GREEN, marker="*", s=220, edgecolor="black", linewidth=0.9,
                    zorder=6, label=f"PPO Compromise (Surrogate)\n($\\hat{{V}}_B$={opt['VB']:.1f} µm, $\\hat{{R}}_a$={opt['Ra']:.2f} µm)")
    cbar = plt.colorbar(sc_p, ax=axes[1])
    cbar.set_label("MRR ($\\mathrm{mm^3/s}$)")
    axes[1].set_title("(b) Surrogate Pareto Front & PPO Point")
    axes[1].set_xlabel("Predicted Flank Wear, $\\hat{V}_B$ (µm)")
    axes[1].set_ylabel("Predicted Surface Roughness, $\\hat{R}_a$ (µm)")
    axes[1].legend(frameon=True, facecolor="white", loc="upper left", fontsize=7.6)
    axes[1].grid(alpha=0.25, linestyle="--")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_sa_sensitivity(
    df_comp: pd.DataFrame,
    sa_orig_metrics: Dict[str, Dict[str, float]],
    sa_est_metrics: Dict[str, Dict[str, float]],
    out_path: Path,
    dpi: int = 300,
) -> Path:
    """Compare Original Measured Sa vs. Trend-Estimated Sa (Runs 7 & 8) distributions & LOOCV RMSE."""
    configure_style(dpi)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5))
    plt.subplots_adjust(wspace=0.28)

    # (a) Run-by-run Sa profile
    ax = axes[0]
    runs = df_comp["RunOrder"].values
    ax.plot(runs, df_comp["Sa_original_measured"], "ko-", linewidth=1.5, markersize=5, label="Original Measured $S_a$")
    ax.plot(runs, df_comp["Sa_trend_estimate_NOT_MEASURED"], "s--", color=TEAL, linewidth=1.5, markersize=5, label="Trend-Estimated Scenario (Runs 7 & 8)")
    ax.scatter([7, 8], df_comp.loc[df_comp["RunOrder"].isin([7, 8]), "Sa_original_measured"],
               color=CORAL, s=90, zorder=5, edgecolor="black", label="Measured Runs 7 & 8")
    ax.set_title("(a) $S_a$ Profile: Measured vs. Trend-Estimated Scenario")
    ax.set_xlabel("CCD Run Order")
    ax.set_ylabel("Areal Roughness, $S_a$ (µm)")
    ax.set_xticks(runs)
    ax.legend(frameon=True, facecolor="white", fontsize=7.8)
    ax.grid(alpha=0.25, linestyle="--")

    # (b) LOOCV RMSE comparison
    ax = axes[1]
    models = ["SVR", "Random Forest", "LSBoost", "PISRE-NF", "PINN"]
    x = np.arange(len(models))
    w = 0.36
    r_orig = [sa_orig_metrics[m]["RMSE"] for m in models]
    r_est = [sa_est_metrics[m]["RMSE"] for m in models]
    b1 = ax.bar(x - w / 2, r_orig, width=w, color=CORAL, edgecolor="black", label="Original Measured $S_a$")
    b2 = ax.bar(x + w / 2, r_est, width=w, color=NAVY, edgecolor="black", label="Trend-Estimated $S_a$ (NOT Measured)")
    for b, v in zip(b1, r_orig):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    for b, v in zip(b2, r_est):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=14)
    ax.set_title("(b) $S_a$ LOOCV RMSE Sensitivity Comparison")
    ax.set_ylabel("LOOCV RMSE (µm)")
    ax.set_ylim(0, max(r_orig + r_est) * 1.22)
    ax.legend(frameon=True, facecolor="white", fontsize=7.8)
    ax.grid(alpha=0.25, linestyle="--", axis="y")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_architecture_diagram(out_path: Path, dpi: int = 300) -> Path:
    """Clean horizontal research pipeline architecture diagram for README and docs."""
    configure_style(dpi)
    fig, ax = plt.subplots(figsize=(12.2, 3.6))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 3.6)
    ax.axis("off")

    boxes = [
        (0.3, 1.15, 2.0, 1.5, NAVY, "1. CCD Dataset\n& Audit", "20-Run Ti-6Al-4V\nOriginal Unchanged\n+ Sa Sensitivity"),
        (2.7, 1.15, 2.0, 1.5, TEAL, "2. Physics Features", "N, tc, MRR\nRa_th, A_chip,\nI_Vf, MRR_idx"),
        (5.1, 1.15, 2.1, 1.5, "#264653", "3. 5 ML Models\n(Strict LOOCV)", "PINN, PISRE-NF,\nSVR, RF, LSBoost\nZero Leakage"),
        (7.6, 1.15, 1.9, 1.5, GOLD, "4. Exact SHAP\n& PPO Surrogate", "2^4 Coalitions\n400-Ep PPO +\nPareto Front"),
        (9.9, 1.15, 2.0, 1.5, CORAL, "5. Qwen2.5-7B\nHITL Gate", "JSON Advisory\nAccept/Modify/Reject\nNo Auto G-Code"),
    ]

    for x, y, w, h, col, title, body in boxes:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=col, edgecolor="black", linewidth=1.1, alpha=0.92,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.38, title, ha="center", va="center", color="white", fontsize=9.2, fontweight="bold")
        ax.text(x + w / 2, y + 0.45, body, ha="center", va="center", color="white", fontsize=7.6)

    for x_start, x_end in [(2.38, 2.66), (4.78, 5.06), (7.28, 7.56), (9.58, 9.86)]:
        ax.annotate("", xy=(x_end, 1.9), xytext=(x_start, 1.9),
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=1.6))

    ax.text(6.1, 3.18, "A Physics-Guided Intelligent Framework for Multi-Response Prediction and Adaptive Optimization in CNC Turning of Ti-6Al-4V",
            ha="center", va="center", fontsize=9.6, fontweight="bold", color=NAVY)
    ax.text(6.1, 0.45, "Human-in-the-Loop Feedback: Physical CNC Verification Required Before Any Shop-Floor Parameter Update",
            ha="center", va="center", fontsize=8.5, style="italic", color=SLATE)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path
