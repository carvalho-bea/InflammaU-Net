# =============================================================================
# INFLAMMAHUB: Gerador de Gráficos a partir dos CSVs
#
# Figuras geradas:
#   01_manual_vs_automatic_proportion.png    (Parts of the whole — Donut)
#   02_area_error_comparison.png             (Erro relativo em área: Todas vs. Manuais)
#   03_area_agreement_vs_manual.png          (Concordância de área vs. Manual)
#   04_inflammaunet_vs_inflammaunet_plus.png (Comparação InflammaU-Net vs. InflammaU-Net+)
#   05_carcinometer_R2_all_vs_manual.png     (R² em todas as métricas: All Images vs. Manual Cases)
#   06_carcinometer_MARE_all_vs_manual.png   (Mean Absolute Relative Error %: All Images vs. Manual Cases)
#   07_carcinometer_MAE_all_images.png       (MAE na unidade real de cada métrica: All Images)
#   08_carcinometer_MAE_manual_cases.png     (MAE na unidade real de cada métrica: Manual Cases)
# =============================================================================
from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# =============================================================================
# 1. PALETA E ESTILO
# =============================================================================
COLORS = {
    "automatic_donut": "#CC0052",      # Magenta
    "manual_donut": "#5E96E0",         # Azul
    "automated": "#CC0052",            # Carmesim / Magenta para Automated (Otsu)
    "inflamma_unet": "#0B3C9D",        # Azul marinho/royal para InflammaU-Net
    "inflamma_unet_plus": "#7B2CBF",   # Roxo/violeta para InflammaU-Net+
    "auto_retained_pts": "#9AA0A6",    # Cinza neutro para imagens sem ajuste manual
    "tie": "#6C757D",                  # Cinza escuro para empates
}

METHOD_LABELS = {
    "Automated": "Automated",
    "Inflamma-unet": "InflammaU-Net",
    "Inflamma-unet+": "InflammaU-Net+",
}

def setup_article_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.labelweight": "normal",
        "axes.edgecolor": "#111111",
        "axes.linewidth": 1.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 4.5,
        "ytick.major.size": 4.5,
        "xtick.major.width": 1.1,
        "ytick.major.width": 1.1,
        "xtick.color": "#111111",
        "ytick.color": "#111111",
        "text.color": "#111111",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
    })

def add_panel_label(ax, letter: str, x: float = -0.14, y: float = 1.07):
    ax.text(
        x, y, letter,
        transform=ax.transAxes,
        fontsize=13,
        fontweight="bold",
        va="bottom",
        ha="left",
        color="#111111",
    )

# =============================================================================
# 2. LEITURA DOS CSVs
# =============================================================================
def parse_folder_input(raw_input: str) -> Path: #Limpa caminho arrastado no terminal do VS Code
    text = raw_input.strip()
    if text.startswith("& "):
        text = text[2:].strip()
    text = text.strip('"').strip("'")
    return Path(text).resolve()

def prompt_csv_directory() -> Path: #Solicita a pasta contendo os CSVs gerados
    default_dir = Path(__file__).resolve().parent / "comparacao"
    while True:
        print("\n>>> Drag the folder containing the CSVs (e.g., comparacao)")
        if default_dir.exists():
            print(f"    (Press Enter to use default: {default_dir})")
        raw = input("    Folder path: ").strip()
        if not raw and default_dir.exists():
            return default_dir
        if raw:
            p = parse_folder_input(raw)
            if p.is_dir():
                return p
        print("[ERROR] Invalid folder path. Please try again.")

def read_br_csv(csv_path: Path) -> pd.DataFrame:
    encodings = ["utf-8-sig", "utf-8", "cp1252", "latin-1"]
    df = None
    for enc in encodings:
        try:
            with open(csv_path, "r", encoding=enc) as f:
                first_line = f.readline()
            sep = ";" if first_line.count(";") >= first_line.count(",") else ","
            df = pd.read_csv(csv_path, sep=sep, encoding=enc, dtype=str)
            break
        except UnicodeDecodeError:
            continue

    if df is None:
        raise ValueError(f"Unable to read CSV file: {csv_path}")

    df.columns = [str(c).strip() for c in df.columns]
    for col in df.columns:
        cleaned = df[col].astype(str).str.strip().str.replace(",", ".", regex=False)
        conv = pd.to_numeric(cleaned, errors="coerce")
        non_empty = df[col].notna() & (df[col].astype(str).str.strip() != "")
        if non_empty.any() and conv[non_empty].notna().mean() >= 0.60:
            df[col] = conv
    return df

def find_csv(csv_dir: Path, patterns: list):
    for pat in patterns:
        matches = sorted(csv_dir.glob(pat))
        if matches:
            return matches[0]
    return None

def compute_regression_stats(y_true: np.ndarray, y_pred: np.ndarray):
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    yt = y_true[valid]
    yp = y_pred[valid]
    if len(yt) == 0:
        return np.nan, np.nan, np.nan
    diff = yp - yt
    mse = float(np.mean(diff ** 2))
    rmse = float(np.sqrt(mse))
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-15 else np.nan
    return r2, mse, rmse

def is_manual_status(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip().str.lower()
    return s.str.contains("manual", na=False)

def rgba_with_alpha(hex_color: str, alpha: float):
    r, g, b = plt.matplotlib.colors.to_rgb(hex_color)
    return (r, g, b, alpha)

def get_area_unit_label(col_name: str) -> str:
    low = col_name.lower()
    if "mm2" in low:
        return "Area (mm²)"
    if "px" in low:
        return "Area (px²)"
    return "Area"

# =============================================================================
# 3. FIGURA 01 — PROPORÇÃO MANUAL vs. AUTOMÁTICO (PARTS OF THE WHOLE / DONUT)
# =============================================================================
def plot_01_manual_vs_automatic_donut(csv_dir: Path, out_dir: Path):
    csv_path = find_csv(csv_dir, ["01_resumo_ajustes_manuais.csv", "*ajustes_manuais*.csv"])
    if csv_path is None:
        print("[SKIP] Figure 01: 01_resumo_ajustes_manuais.csv not found.")
        return

    df = read_br_csv(csv_path)
    first_col = df.columns[0]
    total_row = df[df[first_col].astype(str).str.upper().str.contains("TOTAL")]
    if not total_row.empty:
        row = total_row.iloc[-1]
        n_auto = int(round(float(row["Automatico_Mantido"])))
        n_man = int(round(float(row["Total_Ajuste_Manual"])))
        n_total = int(round(float(row["Total_Imagens"])))
    else:
        n_auto = int(round(df["Automatico_Mantido"].sum()))
        n_man = int(round(df["Total_Ajuste_Manual"].sum()))
        n_total = int(round(df["Total_Imagens"].sum()))

    values = [n_auto, n_man]
    colors = [COLORS["automatic_donut"], COLORS["manual_donut"]]
    fig, ax = plt.subplots(figsize=(5.4, 5.8))
    wedges, _ = ax.pie(
        values,
        colors=colors,
        startangle=90,
        counterclock=False,
        radius=1.0,
        wedgeprops=dict(width=0.49, edgecolor="none"),
    )

    outer_ring = plt.Circle((0, 0), 1.0, fill=False, edgecolor="#000000", linewidth=2.2, zorder=5)
    inner_ring = plt.Circle((0, 0), 0.51, fill=False, edgecolor="#000000", linewidth=2.2, zorder=5)
    ax.add_patch(outer_ring)
    ax.add_patch(inner_ring)

    r_text = 0.755
    for wedge, val in zip(wedges, values):
        ang = np.deg2rad((wedge.theta1 + wedge.theta2) / 2.0)
        tx = r_text * np.cos(ang)
        ty = r_text * np.sin(ang)
        pct = (val / n_total * 100.0) if n_total > 0 else 0.0
        ax.text(
            tx, ty,
            f"{pct:.2f}%\n({val})",
            ha="center", va="center",
            color="white",
            fontsize=13.5,
            fontweight="normal",
            linespacing=1.25,
            zorder=6,
        )

    ax.text(
        0, 0,
        f"Total\n{n_total} images",
        ha="center", va="center",
        color="#000000",
        fontsize=15.5,
        fontweight="bold",
        linespacing=1.25,
        zorder=6,
    )

    legend_handles = [
        Patch(facecolor=COLORS["automatic_donut"], edgecolor="none", label="Automatic"),
        Patch(facecolor=COLORS["manual_donut"], edgecolor="none", label="Manual"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        frameon=False,
        fontsize=15,
        handlelength=1.45,
        handleheight=0.75,
        labelspacing=0.45,
    )

    ax.set(aspect="equal")
    ax.set_xlim(-1.12, 1.12)
    ax.set_ylim(-1.12, 1.12)
    ax.axis("off")

    out_path = out_dir / "01_manual_vs_automatic_proportion.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"[OK] Saved: {out_path.name}")


# =============================================================================
# 4. FIGURA 02 — ERRO RELATIVO EM ÁREA (TODAS AS IMAGENS vs. SOMENTE MANUAIS)
# =============================================================================
def plot_02_area_error_comparison(csv_dir: Path, out_dir: Path):
    csv_all = find_csv(csv_dir, [
        "06_Column_erro_relativo_TODAS_*.csv",
        "06_Column_erro_relativo_TODAS_*.csv",
        "*erro_relativo_TODAS*.csv",
    ])
    csv_man = find_csv(csv_dir, [
        "07_Column_erro_relativo_MANUAIS_*.csv",
        "07_Column_erro_relativo_MANUAIS_*.csv",
        "*erro_relativo_MANUAIS*.csv",
    ])
    if csv_all is None:
        print("[SKIP] Figure 02: 06_*Column_erro_relativo_TODAS_*.csv not found.")
        return

    df_all = read_br_csv(csv_all)
    df_man = read_br_csv(csv_man) if csv_man is not None else df_all[
        is_manual_status(df_all["Status_Curadoria"])
    ].copy()

    methods = [
        ("Automated_Erro_Rel_%", "Automated", COLORS["automated"]),
        ("Inflamma-unet_Erro_Rel_%", "InflammaU-Net", COLORS["inflamma_unet"]),
        ("Inflamma-unet+_Erro_Rel_%", "InflammaU-Net+", COLORS["inflamma_unet_plus"]),
    ]

    panels = [
        ("A", f"All Images (n = {len(df_all)})", df_all),
        ("B", f"Manual-Adjustment Cases (n = {len(df_man)})", df_man),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.5))
    rng = np.random.default_rng(42)
    global_ymax = 1.0
    panel_data = []
    for _, _, sub_df in panels:
        series_list = []
        for col, _, _ in methods:
            vals = sub_df[col].dropna().astype(float).values if col in sub_df.columns else np.array([])
            series_list.append(vals)
            if len(vals) > 0:
                mean_v = float(np.mean(vals))
                sd_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                global_ymax = max(global_ymax, float(vals.max()), mean_v + sd_v)
        panel_data.append(series_list)

    y_top = global_ymax * 1.24

    for ax, (letter, title, _), series_list in zip(axes, panels, panel_data):
        positions = np.arange(1, len(methods) + 1)

        for pos, vals, (_, _, color) in zip(positions, series_list, methods):
            if len(vals) == 0:
                continue
            jitter = rng.uniform(-0.13, 0.13, size=len(vals))
            ax.scatter(
                pos + jitter, vals,
                s=24, color=color, alpha=0.65,
                edgecolors="#111111", linewidths=0.35, zorder=2,
            )
            mean_v = float(np.mean(vals))
            sd_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            med_v = float(np.median(vals))
            low_err = min(sd_v, mean_v)

            ax.errorbar(
                pos, mean_v,
                yerr=[[low_err], [sd_v]],
                fmt="none",
                ecolor="#534F4F",
                elinewidth=1.05,
                capsize=5.0,
                capthick=1.45,
                zorder=4,
            )
            ax.hlines(
                mean_v, pos - 0.19, pos + 0.19,
                colors="#534F4F",
                linewidth=1.0,
                zorder=5,
            )

            ax.text(
                pos, y_top * 0.97,
                f"Mean: {mean_v:.1f}%\nMedian: {med_v:.1f}%",
                ha="center", va="top",
                fontsize=8.6,
                color="#111111",
                linespacing=1.25,
            )

        ax.set_xticks(positions)
        ax.set_xticklabels([m[1] for m in methods], fontsize=10)
        ax.set_xlim(0.45, len(methods) + 0.55)
        ax.set_title(title, pad=10)
        ax.set_ylim(-y_top * 0.03, y_top)
        add_panel_label(ax, letter, x=-0.12, y=1.05)

    axes[0].set_ylabel("Absolute Relative Area Error (%)")

    plt.tight_layout(w_pad=2.2)
    out_path = out_dir / "02_area_error_comparison.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved: {out_path.name}")

# =============================================================================
# 5. FIGURA 03 — CONCORDÂNCIA DE ÁREA DOS 3 MODOS vs. MANUAL
# =============================================================================
def plot_03_area_agreement_vs_manual(csv_dir: Path, out_dir: Path):
    csv_xy = find_csv(csv_dir, [
        "05_XY_concordancia_*.csv",
        "05_XY_concordancia_*.csv",
        "*XY_concordancia*.csv",
    ])
    if csv_xy is None:
        print("[SKIP] Figure 03: 05_*XY_concordancia_*.csv not found.")
        return

    df = read_br_csv(csv_xy)

    def find_col(prefix):
        for c in df.columns:
            if c.startswith(prefix):
                return c
        return None

    col_man = find_col("Manual_")
    col_aut = find_col("Automated_")
    col_une = find_col("Inflamma-unet_")
    col_unp = find_col("Inflamma-unet+_")

    if not all([col_man, col_aut, col_une, col_unp]):
        print("[SKIP] Figure 03: Expected columns not found in 05_*XY_concordancia CSV.")
        return

    area_label = get_area_unit_label(col_man)
    is_manual_case = is_manual_status(df["Status_Curadoria"])

    methods = [
        ("A", col_aut, "CarcinoMeter Automated", COLORS["automated"]),
        ("B", col_une, "InflammaU-Net", COLORS["inflamma_unet"]),
        ("C", col_unp, "InflammaU-Net+", COLORS["inflamma_unet_plus"]),
    ]

    all_vals = np.concatenate([
        df[c].dropna().astype(float).values for c in [col_man, col_aut, col_une, col_unp]
    ])
    vmin = 0.0
    vmax = float(np.max(all_vals)) * 1.07 if len(all_vals) > 0 else 1.0
    lims = [vmin, vmax]

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4), sharex=True, sharey=True)

    for ax, (letter, pred_col, title, color) in zip(axes, methods):
        sub = df[[col_man, pred_col]].copy()
        sub["is_man"] = is_manual_case
        sub = sub.dropna(subset=[col_man, pred_col])

        sub_auto = sub[~sub["is_man"]]
        sub_man = sub[sub["is_man"]]
        ax.plot(lims, lims, linestyle="--", color="#333333", linewidth=1.15, zorder=1, label="Identity (y = x)")
        ax.scatter(
            sub_auto[col_man], sub_auto[pred_col],
            s=34, color=COLORS["auto_retained_pts"], alpha=0.72,
            edgecolors="none", zorder=2, label="No manual adjustment",
        )

        ax.scatter(
            sub_man[col_man], sub_man[pred_col],
            s=42, color=color, alpha=0.88,
            edgecolors="#111111", linewidths=0.55, zorder=3, label="Manual adjustment",
        )

        r2, mse, rmse = compute_regression_stats(
            sub[col_man].astype(float).values,
            sub[pred_col].astype(float).values,
        )
        stats_txt = (
            f"R² = {r2:.4f}\n"
            f"MSE = {mse:.6f}\n"
            f"RMSE = {rmse:.5f}"
        )
        ax.text(
            0.04, 0.95, stats_txt,
            transform=ax.transAxes,
            ha="left", va="top",
            fontsize=9.2,
            linespacing=1.35,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#D0D0D0", linewidth=0.9),
        )

        ax.set_title(title, pad=10)
        ax.set_xlabel(f"Manual {area_label}")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect("equal", adjustable="box")
        ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D8D8D8", fontsize=8.4)
        add_panel_label(ax, letter, x=-0.12, y=1.05)

    axes[0].set_ylabel(f"Predicted {area_label}")

    plt.tight_layout(w_pad=1.8)
    out_path = out_dir / "03_area_agreement_vs_manual.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved: {out_path.name}")


# =============================================================================
# 6. FIGURA 04 — COMPARAÇÃO DIRETA: InflammaU-Net vs. InflammaU-Net+
# =============================================================================
def plot_04_inflammaunet_vs_plus(csv_dir: Path, out_dir: Path):
    csv_xy = find_csv(csv_dir, [
        "05_XY_concordancia_*.csv",
        "05_XY_concordancia_*.csv",
        "*XY_concordancia*.csv",
    ])
    if csv_xy is None:
        print("[SKIP] Figure 04: 05_*XY_concordancia_*.csv not found.")
        return

    df = read_br_csv(csv_xy)

    def find_col(prefix):
        for c in df.columns:
            if c.startswith(prefix):
                return c
        return None

    col_man = find_col("Manual_")
    col_une = find_col("Inflamma-unet_")
    col_unp = find_col("Inflamma-unet+_")
    if not all([col_man, col_une, col_unp]):
        print("[SKIP] Figure 04: Expected columns not found.")
        return

    area_label = get_area_unit_label(col_man)
    is_man = is_manual_status(df["Status_Curadoria"])
    sub = df[[col_man, col_une, col_unp]].copy()
    sub["is_man"] = is_man
    sub = sub.dropna(subset=[col_man, col_une, col_unp])
    r = sub[col_man].astype(float).values
    b = sub[col_une].astype(float).values
    e = sub[col_unp].astype(float).values
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.4))

    # --- Painel A: Dispersão InflammaU-Net vs. InflammaU-Net+ ---
    ax0 = axes[0]
    vmax = float(max(b.max(), e.max())) * 1.07
    lims = [0.0, vmax]

    ax0.plot(lims, lims, linestyle="--", color="#333333", linewidth=1.15, label="Identity (y = x)", zorder=1)
    ax0.scatter(
        b, e,
        s=38, color=COLORS["inflamma_unet_plus"], alpha=0.80,
        edgecolors="#111111", linewidths=0.45, zorder=3,
    )
    r2_be, mse_be, rmse_be = compute_regression_stats(b, e)
    ax0.text(
        0.04, 0.95,
        f"R² = {r2_be:.4f}\nMSE = {mse_be:.6f}\nRMSE = {rmse_be:.5f}",
        transform=ax0.transAxes, ha="left", va="top", fontsize=9.2, linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#D0D0D0", linewidth=0.9),
    )
    ax0.set_xlim(lims)
    ax0.set_ylim(lims)
    ax0.set_aspect("equal", adjustable="box")
    ax0.set_xlabel(f"InflammaU-Net {area_label}")
    ax0.set_ylabel(f"InflammaU-Net+ {area_label}")
    ax0.set_title("Model Agreement", pad=10)
    ax0.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D8D8D8", fontsize=8.4)
    add_panel_label(ax0, "A", x=-0.16, y=1.05)

    # --- Painel B: Diferença de erro absoluto vs. Manual por imagem ---
    ax1 = axes[1]
    err_b = np.abs(b - r)
    err_e = np.abs(e - r)
    delta_err = err_b - err_e
    x_idx = np.arange(len(delta_err))
    is_man_arr = sub["is_man"].values

    max_abs_d = float(np.max(np.abs(delta_err))) if len(delta_err) > 0 else 0.01
    tol_band = max(max_abs_d * 0.12, 0.001)

    ax1.axhline(0.0, color="#111111", linestyle="-", linewidth=1.1, zorder=1)
    ax1.axhspan(-tol_band, tol_band, color="#ECEFF3", alpha=0.90, zorder=0, label="Negligible diff")

    ax1.scatter(
        x_idx[~is_man_arr], delta_err[~is_man_arr],
        s=26, color=COLORS["auto_retained_pts"], alpha=0.75,
        edgecolors="none", zorder=2, label="No manual adjustment",
    )
    ax1.scatter(
        x_idx[is_man_arr], delta_err[is_man_arr],
        s=36, color=COLORS["inflamma_unet_plus"], alpha=0.88,
        edgecolors="#111111", linewidths=0.5, zorder=3, label="Manual adjustment",
    )

    med_delta = float(np.median(delta_err))
    ax1.axhline(
        med_delta, color=COLORS["inflamma_unet"], linestyle="--", linewidth=1.15,
        zorder=2, label=f"Median = {med_delta:+.4f}",
    )

    y_lim_b = max(max_abs_d * 1.22, tol_band * 2.2)
    ax1.set_ylim(-y_lim_b, y_lim_b)
    ax1.set_xlabel("Sample index")
    ax1.set_ylabel(f"|Error IU-Net| − |Error IU-Net+| ({'mm²' if 'mm2' in col_man.lower() else 'px²'})")
    ax1.set_title("Error Difference vs. Manual", pad=10)
    ax1.text(0.03, 0.96, "▲ InflammaU-Net+ closer", transform=ax1.transAxes, fontsize=8.2, va="top", color=COLORS["inflamma_unet_plus"], fontweight="bold")
    ax1.text(0.03, 0.03, "▼ InflammaU-Net closer", transform=ax1.transAxes, fontsize=8.2, va="bottom", color=COLORS["inflamma_unet"], fontweight="bold")
    ax1.legend(loc="center left", bbox_to_anchor=(1.03, 0.5), frameon=False, fontsize=8.4)
    add_panel_label(ax1, "B", x=-0.16, y=1.05)

    plt.tight_layout(w_pad=2.4)
    out_path = out_dir / "04_inflammaunet_vs_inflammaunet_plus.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved: {out_path.name}")


# =============================================================================
# 7. FIGURAS 05 A 08 — MÉTRICAS DO CARCINOMETER (ALL IMAGES vs. MANUAL CASES)
# =============================================================================
METRIC_DISPLAY_NAMES = {
    "Area_mm2": "Area",
    "Area_px": "Area",
    "Diameter_mm": "Diameter",
    "Diameter_px": "Diameter",
    "Perimeter_mm": "Perimeter",
    "Perimeter_px": "Perimeter",
    "Sm_Perimeter_mm": "Smooth Perimeter",
    "Sm_Perimeter_px": "Smooth Perimeter",
    "Height_mm": "Height",
    "Height_px": "Height",
    "Width_mm": "Width",
    "Width_px": "Width",
    "Circularity": "Circularity",
    "Roughness": "Roughness",
    "Aspect_Ratio": "Aspect Ratio",
}

METRIC_UNITS = {
    "Area_mm2": "mm²",
    "Area_px": "px²",
    "Diameter_mm": "mm",
    "Diameter_px": "px",
    "Perimeter_mm": "mm",
    "Perimeter_px": "px",
    "Sm_Perimeter_mm": "mm",
    "Sm_Perimeter_px": "px",
    "Height_mm": "mm",
    "Height_px": "px",
    "Width_mm": "mm",
    "Width_px": "px",
    "Circularity": "unitless",
    "Roughness": "unitless",
    "Aspect_Ratio": "unitless",
}

CORE_METRICS_ORDER = [
    "Area_mm2",
    "Diameter_mm",
    "Perimeter_mm",
    "Sm_Perimeter_mm",
    "Height_mm",
    "Width_mm",
    "Circularity",
    "Roughness",
    "Aspect_Ratio",
]


def select_unique_carcinometer_metrics(df_eff: pd.DataFrame):
    available = df_eff["Metrica"].dropna().unique().tolist()
    chosen = []
    for m in CORE_METRICS_ORDER:
        if m in available:
            chosen.append(m)
        else:
            alt = m.replace("_mm2", "_px").replace("_mm", "_px")
            if alt in available:
                chosen.append(alt)
    if not chosen:
        chosen = [m for m in available if m != "Area"][:9]
    return chosen


def load_efficiency_tables(csv_dir: Path):
    csv_all = find_csv(csv_dir, ["02_eficiencia_todas_imagens.csv", "*eficiencia_todas*.csv"])
    csv_man = find_csv(csv_dir, ["03_eficiencia_somente_manuais.csv", "*eficiencia_somente_manuais*.csv"])
    df_all = read_br_csv(csv_all) if csv_all is not None else None
    df_man = read_br_csv(csv_man) if csv_man is not None else None
    return df_all, df_man


def _plot_dumbbell_all_vs_manual(
    df_all: pd.DataFrame,
    df_man: pd.DataFrame,
    col_name: str,
    xlabel: str,
    ref_line: float,
    out_path: Path,
    xlim_mode: str = "r2",
):
    metrics_list = select_unique_carcinometer_metrics(df_all)
    y_labels = [METRIC_DISPLAY_NAMES.get(m, m) for m in metrics_list]
    y_pos = np.arange(len(metrics_list))

    methods_spec = [
        ("Automated", "Automated", COLORS["automated"], "o"),
        ("Inflamma-unet", "InflammaU-Net", COLORS["inflamma_unet"], "s"),
        ("Inflamma-unet+", "InflammaU-Net+", COLORS["inflamma_unet_plus"], "^"),
    ]

    panels = []
    if df_all is not None:
        n_all = int(round(float(df_all["N_Ref"].iloc[0]))) if "N_Ref" in df_all.columns and df_all["N_Ref"].notna().any() else 60
        panels.append(("A", f"All Images (n = {n_all})", df_all))
    if df_man is not None:
        n_man = int(round(float(df_man["N_Ref"].iloc[0]))) if "N_Ref" in df_man.columns and df_man["N_Ref"].notna().any() else 29
        panels.append(("B" if panels else "A", f"Manual-Adjustment Cases (n = {n_man})", df_man))

    if not panels:
        return

    # Extrai matrizes de valores para calcular limites compartilhados entre All e Manual
    all_finite = []
    panel_matrices = []
    for _, _, sub_df in panels:
        mat = {}
        for raw_name, _, _, _ in methods_spec:
            sub = sub_df[sub_df["Metodo"].astype(str).str.strip() == raw_name].set_index("Metrica")
            vals = []
            for m in metrics_list:
                v = float(sub.loc[m, col_name]) if (
                    m in sub.index and col_name in sub.columns and np.isfinite(sub.loc[m, col_name])
                ) else np.nan
                vals.append(v)
            arr = np.array(vals)
            mat[raw_name] = arr
            all_finite.append(arr[np.isfinite(arr)])
        panel_matrices.append(mat)

    flat_vals = np.concatenate(all_finite) if all_finite else np.array([0.0, 1.0])
    r2_floor = -2.05  # Limite inferior para não esmagar os valores quando houver R² muito negativo
    if xlim_mode == "r2":
        raw_min = float(flat_vals.min()) if len(flat_vals) else 0.0
        x_min = max(r2_floor, min(0.0, raw_min - 0.06))
        x_max = 1.06
    else:
        x_max = float(flat_vals.max()) * 1.14 if len(flat_vals) else 20.0
        x_min = -x_max * 0.03

    fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 4.9), sharey=True)
    if len(panels) == 1:
        axes = [axes]

    for p_idx, (ax, (letter, title, _), mat) in enumerate(zip(axes, panels, panel_matrices)):
        for idx in range(len(metrics_list)):
            row_vals = [mat[k][idx] for k in mat if np.isfinite(mat[k][idx])]
            if len(row_vals) >= 2:
                lo_v = max(x_min + 0.02, min(row_vals)) if xlim_mode == "r2" else min(row_vals)
                hi_v = max(row_vals)
                ax.plot(
                    [lo_v, hi_v], [y_pos[idx], y_pos[idx]],
                    color="#BDBDBD", linewidth=1.6, zorder=1,
                )

        ax.axvline(ref_line, color="#555555", linestyle="--", linewidth=1.0, zorder=1)
        if xlim_mode == "r2" and x_min < 0:
            ax.axvline(0.0, color="#888888", linestyle=":", linewidth=1.0, zorder=1)

        for raw_name, disp_name, color, marker in methods_spec:
            vals_arr = mat[raw_name]
            if xlim_mode == "r2":
                in_mask = np.isfinite(vals_arr) & (vals_arr >= x_min + 0.02)
                out_mask = np.isfinite(vals_arr) & (vals_arr < x_min + 0.02)
            else:
                in_mask = np.isfinite(vals_arr)
                out_mask = np.zeros_like(in_mask, dtype=bool)

            # Pontos dentro da escala normal
            ax.scatter(
                vals_arr[in_mask], y_pos[in_mask],
                s=64, color=color, marker=marker,
                edgecolors="#111111", linewidths=0.75,
                label=disp_name, zorder=3,
            )
            # Pontos com R² muito negativo ficam ancorados na borda esquerda com seta e valor exato
            if out_mask.any():
                pin_x = x_min + 0.03
                ax.scatter(
                    np.full(int(out_mask.sum()), pin_x), y_pos[out_mask],
                    s=64, color=color, marker="<",
                    edgecolors="#111111", linewidths=0.75,
                    zorder=4,
                )
                for yi, real_v in zip(y_pos[out_mask], vals_arr[out_mask]):
                    ax.text(
                        pin_x + 0.08, yi,
                        f"{real_v:.2f}",
                        ha="left", va="center",
                        fontsize=8.2, fontweight="bold",
                        color=color,
                        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.88),
                        zorder=5,
                    )

        ax.set_xlim(x_min, x_max)
        ax.set_xlabel(xlabel)
        ax.set_title(title, pad=10)
        add_panel_label(ax, letter, x=(-0.26 if p_idx == 0 else -0.10), y=1.05)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(y_labels, fontsize=10)
    axes[0].invert_yaxis()

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center",
        bbox_to_anchor=(0.54, 1.03),
        ncol=3,
        frameon=False,
        fontsize=10.5,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.94], w_pad=2.2)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved: {out_path.name}")

# Figura 05: R² em todas as métricas do CarcinoMeter — All Images (A) vs. Manual Cases (B)
def plot_05_carcinometer_r2(csv_dir: Path, out_dir: Path):
    df_all, df_man = load_efficiency_tables(csv_dir)
    if df_all is None:
        print("[SKIP] Figure 05: 02_eficiencia_todas_imagens.csv not found.")
        return
    _plot_dumbbell_all_vs_manual(
        df_all=df_all,
        df_man=df_man,
        col_name="R2",
        xlabel="Coefficient of Determination (R²) vs. Manual",
        ref_line=1.0,
        out_path=out_dir / "05_carcinometer_R2_all_vs_manual.png",
        xlim_mode="r2",
    )

# Figura 06: Mean Absolute Relative Error (%) em todas as métricas — All Images (A) vs. Manual Cases (B)
def plot_06_carcinometer_mare(csv_dir: Path, out_dir: Path):
    df_all, df_man = load_efficiency_tables(csv_dir)
    if df_all is None:
        print("[SKIP] Figure 06: 02_eficiencia_todas_imagens.csv not found.")
        return
    _plot_dumbbell_all_vs_manual(
        df_all=df_all,
        df_man=df_man,
        col_name="Erro_Rel_Abs_Media_%",
        xlabel="Mean Absolute Relative Error (%) vs. Manual",
        ref_line=0.0,
        out_path=out_dir / "06_carcinometer_MARE_all_vs_manual.png",
        xlim_mode="error",
    )


def _format_mae_label(val: float) -> str:
    if not np.isfinite(val):
        return ""
    if val >= 100:
        return f"{val:.0f}"
    if val >= 10:
        return f"{val:.1f}"
    if val >= 1:
        return f"{val:.2f}"
    if val >= 0.05:
        return f"{val:.3f}"
    return f"{val:.4f}"


def _plot_mae_small_multiples(
    df_eff: pd.DataFrame,
    metrics_list: list,
    shared_ymax_by_metric: dict,
    figure_title: str,
    out_path: Path,
):
    methods_spec = [
        ("Automated", "Automated", COLORS["automated"]),
        ("Inflamma-unet", "InflammaU-Net", COLORS["inflamma_unet"]),
        ("Inflamma-unet+", "InflammaU-Net+", COLORS["inflamma_unet_plus"]),
    ]

    n_metrics = len(metrics_list)
    ncols = 3
    nrows = int(np.ceil(n_metrics / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11.6, 3.05 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    x = np.arange(len(methods_spec))
    short_xticks = ["Auto", "InflammaU-Net", "InflammaU-Net+"]

    for idx, metric in enumerate(metrics_list):
        ax = axes_flat[idx]
        disp = METRIC_DISPLAY_NAMES.get(metric, metric)
        unit = METRIC_UNITS.get(metric, "")
        vals = []
        cols = []
        for raw_name, _, color in methods_spec:
            sub = df_eff[
                (df_eff["Metodo"].astype(str).str.strip() == raw_name)
                & (df_eff["Metrica"].astype(str).str.strip() == metric)
            ]
            v = float(sub["MAE"].iloc[0]) if (not sub.empty and "MAE" in sub.columns and pd.notna(sub["MAE"].iloc[0])) else np.nan
            vals.append(v)
            cols.append(color)

        bars = ax.bar(
            x,
            np.nan_to_num(vals, nan=0.0),
            width=0.56,
            color=cols,
            edgecolor="#111111",
            linewidth=0.95,
            alpha=0.88,
            zorder=3,
        )

        ymax = shared_ymax_by_metric.get(metric, max([v for v in vals if np.isfinite(v)] or [1.0]))
        y_top = ymax * 1.28 if ymax > 0 else 1.0
        for bar, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + y_top * 0.03,
                    _format_mae_label(v),
                    ha="center", va="bottom",
                    fontsize=8.2, fontweight="bold",
                    color="#111111",
                )

        ax.set_xticks(x)
        ax.set_xticklabels(short_xticks, fontsize=9.0)
        ax.set_ylim(0.0, y_top)
        ax.set_title(disp, fontsize=10.5, fontweight="bold", pad=6)
        ylabel = f"MAE ({unit})" if unit and unit != "unitless" else "MAE"
        ax.set_ylabel(ylabel, fontsize=9.0)

    for extra_idx in range(n_metrics, len(axes_flat)):
        axes_flat[extra_idx].axis("off")

    legend_handles = [
        Patch(facecolor=c, edgecolor="#111111", linewidth=0.9, alpha=0.88, label=disp)
        for _, disp, c in methods_spec
    ]
    fig.suptitle(figure_title, fontsize=13.0, fontweight="bold", y=1.01)
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),
        ncol=3,
        frameon=False,
        fontsize=10.5,
        handlelength=1.4,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.93], h_pad=1.8, w_pad=1.8)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved: {out_path.name}")


def plot_07_08_carcinometer_mae(csv_dir: Path, out_dir: Path):
    """Figuras 07 e 08: MAE na unidade real de cada métrica — All Images (07) e Manual Cases (08)."""
    df_all, df_man = load_efficiency_tables(csv_dir)
    if df_all is None:
        print("[SKIP] Figures 07 & 08: 02_eficiencia_todas_imagens.csv not found.")
        return

    metrics_list = select_unique_carcinometer_metrics(df_all)

    # Usa a mesma escala máxima por métrica entre All Images e Manual Cases para comparação direta
    shared_ymax = {}
    for m in metrics_list:
        vals_m = []
        for df_src in (df_all, df_man):
            if df_src is not None and "MAE" in df_src.columns:
                sub = df_src[df_src["Metrica"].astype(str).str.strip() == m]["MAE"].dropna().astype(float).values
                vals_m.extend(sub.tolist())
        shared_ymax[m] = float(max(vals_m)) if vals_m else 1.0

    n_all = int(round(float(df_all["N_Ref"].iloc[0]))) if "N_Ref" in df_all.columns and df_all["N_Ref"].notna().any() else 60
    _plot_mae_small_multiples(
        df_eff=df_all,
        metrics_list=metrics_list,
        shared_ymax_by_metric=shared_ymax,
        figure_title=f"Mean Absolute Error (MAE) Across Morphometric Features — All Images (n = {n_all})",
        out_path=out_dir / "07_carcinometer_MAE_all_images.png",
    )

    if df_man is not None:
        n_man = int(round(float(df_man["N_Ref"].iloc[0]))) if "N_Ref" in df_man.columns and df_man["N_Ref"].notna().any() else 29
        _plot_mae_small_multiples(
            df_eff=df_man,
            metrics_list=metrics_list,
            shared_ymax_by_metric=shared_ymax,
            figure_title=f"Mean Absolute Error (MAE) Across Morphometric Features — Manual-Adjustment Cases (n = {n_man})",
            out_path=out_dir / "08_carcinometer_MAE_manual_cases.png",
        )


# =============================================================================
# 8. EXECUÇÃO PRINCIPAL
# =============================================================================
def generate_all_figures(csv_dir: Path, out_dir: Path = None):
    setup_article_style()
    if out_dir is None:
        out_dir = csv_dir / "graphs_imgs"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[INFO] Reading CSVs from: {csv_dir}")
    print(f"[INFO] Saving figures to: {out_dir}\n")

    plot_01_manual_vs_automatic_donut(csv_dir, out_dir)
    plot_02_area_error_comparison(csv_dir, out_dir)
    plot_03_area_agreement_vs_manual(csv_dir, out_dir)
    plot_04_inflammaunet_vs_plus(csv_dir, out_dir)
    plot_05_carcinometer_r2(csv_dir, out_dir)
    plot_06_carcinometer_mare(csv_dir, out_dir)
    plot_07_08_carcinometer_mae(csv_dir, out_dir)

    print(f"\n[SUCCESS] All available figures were generated in:\n          {out_dir}")


def main():
    print("=" * 78)
    print("Figures Generator")
    print("=" * 78)
    csv_dir = prompt_csv_directory()
    generate_all_figures(csv_dir)


if __name__ == "__main__":
    main()
