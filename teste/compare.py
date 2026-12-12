# =============================================================================
# INFLAMMAHUB: Comparação em 4 Vias
# Modos: Manual vs. Automated vs. Inflamma-unet (Best) vs. Inflamma-unet+ (Ensemble)
#
# Saídas:
#   - CSVs padrão BR (separador ';' e vírgula decimal)
# =============================================================================
from pathlib import Path
import re
import shlex
import numpy as np
import pandas as pd


# =============================================================================
# 1. ENTRADA INTERATIVA (ARRASTAR ARQUIVOS OU PASTAS NO TERMINAL DO VSCODE)
# =============================================================================
def parse_dragged_paths(raw_input: str):
    text = raw_input.strip()
    if not text:
        return []

    if text.startswith("& "):
        text = text[2:].strip()

    unquoted = text.strip('"').strip("'")
    p_single = Path(unquoted)
    if p_single.exists():
        return [p_single.resolve()]

    try:
        tokens = shlex.split(text, posix=False)
    except ValueError:
        tokens = re.findall(r'"([^"]+)"|\'([^\']+)\'|(\S+)', text)
        tokens = [next(x for x in t if x) for t in tokens]

    paths = []
    for tok in tokens:
        cleaned = tok.strip().strip('"').strip("'")
        if not cleaned or cleaned == "&":
            continue
        p = Path(cleaned)
        if p.exists():
            paths.append(p.resolve())
        else:
            print(f"[AVISO] Caminho não encontrado e ignorado: {cleaned}")
    return paths


def expand_to_csv_files(paths):
    csv_files = []
    for p in paths:
        if p.is_dir():
            found = sorted(p.rglob("*.csv")) + sorted(p.rglob("*.CSV"))
            csv_files.extend(found)
        elif p.is_file() and p.suffix.lower() == ".csv":
            csv_files.append(p)
        else:
            print(f"[AVISO] Ignorado (não é pasta nem .csv): {p}")

    unique = []
    seen = set()
    for f in csv_files:
        rf = f.resolve()
        if rf not in seen:
            seen.add(rf)
            unique.append(rf)
    return unique


def prompt_csv_source(titulo: str, dica: str):
    while True:
        print(f"\n>>> {titulo}")
        print(f"    ({dica})")
        raw = input("    Arraste aqui e pressione Enter: ")
        paths = parse_dragged_paths(raw)
        csvs = expand_to_csv_files(paths)
        if csvs:
            print(f"    [OK] {len(csvs)} arquivo(s) CSV carregado(s):")
            for f in csvs:
                print(f"         - {f.name}")
            return csvs
        print("    [ERRO] Nenhum arquivo .csv válido encontrado. Tente novamente.")


# =============================================================================
# 2. LEITURA ROBUSTA DOS CSVs E NORMALIZAÇÃO
# =============================================================================
def detect_delimiter(header_line: str) -> str:
    counts = {sep: header_line.count(sep) for sep in [";", ",", "\t"]}
    return max(counts, key=counts.get)


def read_carcinometer_csv(csv_path: Path) -> pd.DataFrame:
    encodings = ["utf-8-sig", "utf-8", "cp1252", "latin-1"]
    lines = None
    used_enc = None

    for enc in encodings:
        try:
            with open(csv_path, "r", encoding=enc) as f:
                lines = f.readlines()
            used_enc = enc
            break
        except UnicodeDecodeError:
            continue

    if lines is None:
        raise ValueError(f"Não foi possível decodificar o arquivo: {csv_path}")

    header_idx = None
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            header_idx = idx
            break

    if header_idx is None:
        raise ValueError(f"CSV vazio ou sem cabeçalho: {csv_path}")

    sep = detect_delimiter(lines[header_idx])
    df = pd.read_csv(
        csv_path,
        sep=sep,
        skiprows=header_idx,
        encoding=used_enc,
        dtype=str,
        engine="python",
    )
    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(how="all").copy()
    df["__source_file__"] = csv_path.stem
    return df


def find_image_column(df: pd.DataFrame) -> str:
    candidates = ["image", "filename", "file", "arquivo", "nome", "sample", "img"]
    for col in df.columns:
        low = col.lower()
        if any(k in low for k in candidates) and col != "__source_file__":
            return col
    for col in df.columns:
        if col != "__source_file__":
            return col
    raise ValueError("Nenhuma coluna de identificação de imagem encontrada no CSV.")


def normalize_full_stem(name: str) -> str:
    """
    Preserva linhagem + dia + código IMG (ex.: 'B16F1 D4 IMG01751' != 'B16F1 D6 IMG01751'),
    removendo apenas extensão e sufixos conhecidos de saída.
    """
    s = str(name).strip()
    stem = Path(s).stem
    pattern = re.compile(
        r"(_detail|_mask|_best|_ensemble|_inflamma[-_]?unet\+|_inflamma[-_]?unet|"
        r"_quantified|_clean|_unet|_manual|_automated|_auto)$",
        flags=re.IGNORECASE,
    )
    prev = None
    while prev != stem:
        prev = stem
        stem = pattern.sub("", stem).strip()
    return re.sub(r"[\s\-]+", "_", stem.lower()).strip("_")


def extract_img_code(name: str) -> str:
    """Extrai apenas o código IMGxxxxx (usado apenas como fallback se não houver prefixo)."""
    stem = Path(str(name).strip()).stem
    m = re.search(r"(img[_-]?\d+)", stem, flags=re.IGNORECASE)
    if m:
        return re.sub(r"[^a-z0-9]", "", m.group(1).lower())
    return normalize_full_stem(name)


def convert_numeric_columns(df: pd.DataFrame, exclude_cols: set):
    numeric_cols = []
    for col in df.columns:
        if col in exclude_cols:
            continue
        series_clean = (
            df[col]
            .astype(str)
            .str.strip()
            .str.replace(",", ".", regex=False)
        )
        converted = pd.to_numeric(series_clean, errors="coerce")
        non_empty = df[col].notna() & (df[col].astype(str).str.strip() != "")
        valid_ratio = converted[non_empty].notna().mean() if non_empty.any() else 0.0
        if valid_ratio >= 0.60:
            df[col] = converted
            numeric_cols.append(col)
    return df, numeric_cols


def standardize_area_column(df: pd.DataFrame) -> pd.DataFrame:
    if "Area" not in df.columns or not df["Area"].notna().any():
        if "Area_mm2" in df.columns and df["Area_mm2"].notna().any():
            df["Area"] = df["Area_mm2"]
        elif "Area_px" in df.columns and df["Area_px"].notna().any():
            df["Area"] = df["Area_px"]
    return df


def find_primary_area_col(cols):
    for target in ["Area_mm2", "Area", "Area_px"]:
        for c in cols:
            if c.strip().lower() == target.lower():
                return c
    for c in cols:
        if "area" in c.lower():
            return c
    return cols[0] if cols else None


def load_dataset(csv_files, label: str):
    """Carrega e consolida 1 ou vários CSVs."""
    frames = [read_carcinometer_csv(f) for f in csv_files]
    df = pd.concat(frames, ignore_index=True)

    img_col = find_image_column(df)
    df["image_raw"] = df[img_col].astype(str).str.strip()
    df["image_key"] = df["image_raw"].apply(normalize_full_stem)
    df["img_code"] = df["image_raw"].apply(extract_img_code)

    exclude = {img_col, "image_raw", "image_key", "img_code", "__source_file__"}
    df, _ = convert_numeric_columns(df, exclude_cols=exclude)
    df = standardize_area_column(df)

    num_cols = [
        c for c in df.columns
        if c not in exclude and pd.api.types.is_numeric_dtype(df[c])
    ]
    area_col = find_primary_area_col(num_cols)

    ignore_exact = {"id", "object_id", "obj_id", "index", "pc1", "pc2", "delta_pc1", "delta_pc1_t0", "time_num"}
    morph_cols = [
        c for c in num_cols
        if c.strip().lower() not in ignore_exact
    ]

    dup_count = int(df.duplicated(subset=["image_key"]).sum())
    if dup_count > 0:
        print(
            f"[AVISO] '{label}' possui {dup_count} linha(s) duplicada(s) para a mesma imagem. "
            f"Mantendo o maior objeto por '{area_col or 'primeira ocorrência'}'."
        )
        if area_col:
            df = df.sort_values(area_col, ascending=False).drop_duplicates(
                subset=["image_key"], keep="first"
            )
        else:
            df = df.drop_duplicates(subset=["image_key"], keep="first")

    df = df.reset_index(drop=True)
    return df, morph_cols


def smart_merge_method(base_df: pd.DataFrame, method_df: pd.DataFrame, shared_cols: list, suffix: str):
    """
    Faz pareamento priorizando o nome completo padronizado ('image_key').
    Apenas para linhas sem correspondência tenta fallback por 'img_code' único.
    """
    keep_cols = ["image_key", "img_code"] + shared_cols
    m_df = method_df[keep_cols].copy()

    # 1) Match exato por image_key
    m_exact = m_df[["image_key"] + shared_cols].rename(
        columns={c: f"{c}__{suffix}" for c in shared_cols}
    )
    out = base_df.merge(m_exact, on="image_key", how="left")

    # 2) Fallback por img_code apenas onde image_key não encontrou e img_code é único em ambos
    primary_check = f"{shared_cols[0]}__{suffix}"
    missing_mask = out[primary_check].isna()
    if missing_mask.any():
        base_unique_codes = set(out["img_code"][~out["img_code"].duplicated(keep=False)])
        meth_unique_codes = set(m_df["img_code"][~m_df["img_code"].duplicated(keep=False)])
        safe_codes = base_unique_codes & meth_unique_codes

        if safe_codes:
            lookup = m_df[m_df["img_code"].isin(safe_codes)].set_index("img_code")
            for idx in out.index[missing_mask]:
                code = out.at[idx, "img_code"]
                if code in lookup.index:
                    for c in shared_cols:
                        out.at[idx, f"{c}__{suffix}"] = lookup.at[code, c]
    return out


# =============================================================================
# 3. MÉTRICAS ESTATÍSTICAS E EXPORTAÇÃO 
# =============================================================================
def compute_error_metrics(y_true: np.ndarray, y_pred: np.ndarray, total_ref: int):
    """Calcula MSE, RMSE, MAE, R², Pearson r e Erro Relativo Absoluto (%)."""
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    n_valid = int(valid.sum())
    det_rate = (n_valid / total_ref * 100.0) if total_ref > 0 else np.nan

    if n_valid == 0:
        return {
            "N_Ref": total_ref,
            "N_Pareadas": 0,
            "Taxa_Deteccao_%": 0.0,
            "MSE": np.nan,
            "RMSE": np.nan,
            "MAE": np.nan,
            "R2": np.nan,
            "Pearson_r": np.nan,
            "Erro_Rel_Abs_Media_%": np.nan,
            "Erro_Rel_Abs_DP_%": np.nan,
            "Erro_Rel_Abs_Mediana_%": np.nan,
            "Erro_Rel_Abs_IQR_%": np.nan,
        }

    yt = y_true[valid]
    yp = y_pred[valid]
    diff = yp - yt
    abs_err = np.abs(diff)

    mse = float(np.mean(diff ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(abs_err))

    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-15 else np.nan

    if n_valid >= 2 and np.std(yt) > 1e-15 and np.std(yp) > 1e-15:
        r = float(np.corrcoef(yt, yp)[0, 1])
    else:
        r = np.nan

    nonzero = np.abs(yt) > 1e-12
    if nonzero.any():
        rel_err = (np.abs(yp[nonzero] - yt[nonzero]) / np.abs(yt[nonzero])) * 100.0
        rel_mean = float(np.mean(rel_err))
        rel_std = float(np.std(rel_err, ddof=1)) if len(rel_err) > 1 else 0.0
        rel_med = float(np.median(rel_err))
        q75, q25 = np.percentile(rel_err, [75, 25])
        rel_iqr = float(q75 - q25)
    else:
        rel_mean = rel_std = rel_med = rel_iqr = np.nan

    return {
        "N_Ref": total_ref,
        "N_Pareadas": n_valid,
        "Taxa_Deteccao_%": round(det_rate, 2),
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
        "Pearson_r": r,
        "Erro_Rel_Abs_Media_%": rel_mean,
        "Erro_Rel_Abs_DP_%": rel_std,
        "Erro_Rel_Abs_Mediana_%": rel_med,
        "Erro_Rel_Abs_IQR_%": rel_iqr,
    }


def save_csv_br(df: pd.DataFrame, path: Path):
    """Salva CSV padrão brasileiro (';' separador e ',' decimal)."""
    df_out = df.copy()
    for col in df_out.columns:
        if pd.api.types.is_float_dtype(df_out[col]):
            df_out[col] = df_out[col].apply(
                lambda x: f"{x:.8f}".rstrip("0").rstrip(".").replace(".", ",")
                if pd.notnull(x) and np.isfinite(x)
                else ""
            )
    df_out.to_csv(path, sep=";", index=False, encoding="utf-8-sig")


# =============================================================================
# 5. PIPELINE PRINCIPAL
# =============================================================================
def run_pipeline(
    curated_csvs,
    auto_csvs,
    unet_csvs,
    unet_plus_csvs,
    out_dir: Path,
):
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n[INFO] Carregando os 4 conjuntos de CSVs...")
    df_cur, cols_cur = load_dataset(curated_csvs, "Manual (Curado)")
    df_auto, cols_auto = load_dataset(auto_csvs, "Automated")
    df_unet, cols_unet = load_dataset(unet_csvs, "Inflamma-unet")
    df_unetp, cols_unetp = load_dataset(unet_plus_csvs, "Inflamma-unet+")

    shared_cols = [
        c for c in cols_cur
        if c in cols_auto and c in cols_unet and c in cols_unetp
    ]
    if not shared_cols:
        raise ValueError(
            "Não foram encontradas colunas numéricas em comum entre os 4 conjuntos.\n"
            f"Manual: {cols_cur}\nAutomated: {cols_auto}\n"
            f"Inflamma-unet: {cols_unet}\nInflamma-unet+: {cols_unetp}"
        )

    # mantém Area_mm2 como principal
    if "Area" in shared_cols and "Area_mm2" in shared_cols:
        shared_cols = [c for c in shared_cols if c != "Area"]

    metric_col = find_primary_area_col(shared_cols)
    print(f"[INFO] Imagens no conjunto Manual (Curado): {len(df_cur)}")
    print(f"[INFO] Colunas morfométricas em comum ({len(shared_cols)}): {shared_cols}")
    print(f"[INFO] Métrica principal selecionada: {metric_col}")

    base = df_cur[["image_key", "img_code", "image_raw", "__source_file__"] + shared_cols].rename(
        columns={c: f"{c}__manual" for c in shared_cols}
    )
    if "Processing_Type" in df_cur.columns:
        base["Processing_Type_Curado"] = df_cur["Processing_Type"].astype(str)
    else:
        base["Processing_Type_Curado"] = ""

    merged = smart_merge_method(base, df_auto, shared_cols, "automated")
    merged = smart_merge_method(merged, df_unet, shared_cols, "inflamma_unet")
    merged = smart_merge_method(merged, df_unetp, shared_cols, "inflamma_unet_plus")

    # -------------------------------------------------------------------------
    # IDENTIFICAÇÃO DE AJUSTE MANUAL ORIGINAL
    # -------------------------------------------------------------------------
    tol_manual = 1e-6
    statuses = []
    for _, row in merged.iterrows():
        proc_type = str(row.get("Processing_Type_Curado", "")).strip().lower()
        explicit_manual = "man" in proc_type

        cur_val = row[f"{metric_col}__manual"]
        auto_val = row[f"{metric_col}__automated"]

        if pd.isna(auto_val) or (pd.notna(cur_val) and abs(cur_val) > 1e-9 and abs(auto_val) <= 1e-12):
            statuses.append("Ajuste manual")
            continue

        differs = False
        for c in shared_cols:
            vc = row[f"{c}__manual"]
            va = row[f"{c}__automated"]
            if pd.notna(vc) and pd.notna(va) and abs(vc - va) > tol_manual:
                differs = True
                break

        statuses.append("Ajuste manual" if (explicit_manual or differs) else "Automático mantido")

    merged["Status_Curadoria"] = statuses
    merged["Precisou_Ajuste_Manual"] = merged["Status_Curadoria"] == "Ajuste manual"

    # -------------------------------------------------------------------------
    # CSV 01: RESUMO DE AJUSTES MANUAIS POR LINHAGEM / ARQUIVO
    # -------------------------------------------------------------------------
    grp_rows = []
    for src_name, grp in merged.groupby("__source_file__", sort=False):
        n_tot = len(grp)
        n_ok = int((~grp["Precisou_Ajuste_Manual"]).sum())
        n_man = int(grp["Precisou_Ajuste_Manual"].sum())
        grp_rows.append({
            "Linhagem_Arquivo": src_name,
            "Total_Imagens": n_tot,
            "Automatico_Mantido": n_ok,
            "Total_Ajuste_Manual": n_man,
            "%_Automatico_Mantido": round(n_ok / n_tot * 100.0, 2) if n_tot else 0.0,
            "%_Ajuste_Manual": round(n_man / n_tot * 100.0, 2) if n_tot else 0.0,
        })
    tot_n = len(merged)
    tot_ok = int((~merged["Precisou_Ajuste_Manual"]).sum())
    tot_man = int(merged["Precisou_Ajuste_Manual"].sum())
    grp_rows.append({
        "Linhagem_Arquivo": "TOTAL GERAL",
        "Total_Imagens": tot_n,
        "Automatico_Mantido": tot_ok,
        "Total_Ajuste_Manual": tot_man,
        "%_Automatico_Mantido": round(tot_ok / tot_n * 100.0, 2) if tot_n else 0.0,
        "%_Ajuste_Manual": round(tot_man / tot_n * 100.0, 2) if tot_n else 0.0,
    })
    df_manual_resumo = pd.DataFrame(grp_rows)

    # -------------------------------------------------------------------------
    # CSV 02 e 03: RESUMO DE EFICIÊNCIA (TODAS vs. SOMENTE MANUAIS)
    # -------------------------------------------------------------------------
    method_map = [
        ("automated", "Automated"),
        ("inflamma_unet", "Inflamma-unet"),
        ("inflamma_unet_plus", "Inflamma-unet+"),
    ]

    def evaluate_subset(sub_df):
        rows = []
        for col in shared_cols:
            yt = sub_df[f"{col}__manual"].values
            for suf, display_name in method_map:
                yp = sub_df[f"{col}__{suf}"].values
                m = compute_error_metrics(yt, yp, len(sub_df))
                rows.append({"Metrica": col, "Metodo": display_name, **m})
        return pd.DataFrame(rows)

    df_eff_all = evaluate_subset(merged)
    df_eff_man = evaluate_subset(merged[merged["Precisou_Ajuste_Manual"]])

    # -------------------------------------------------------------------------
    # CSV 04: Inflamma-unet vs. Inflamma-unet+
    # -------------------------------------------------------------------------
    duel_rows = []
    for col in shared_cols:
        sub = merged[[f"{col}__manual", f"{col}__inflamma_unet", f"{col}__inflamma_unet_plus"]].dropna()
        b = sub[f"{col}__inflamma_unet"].values
        e = sub[f"{col}__inflamma_unet_plus"].values
        r = sub[f"{col}__manual"].values
        m_be = compute_error_metrics(b, e, len(merged))

        err_b = np.abs(b - r)
        err_e = np.abs(e - r)
        tol = 1e-9
        b_wins = int(np.sum(err_b < err_e - tol))
        e_wins = int(np.sum(err_e < err_b - tol))
        ties = int(len(sub) - b_wins - e_wins)

        duel_rows.append({
            "Metrica": col,
            "N_Pareadas": m_be["N_Pareadas"],
            "MSE_entre_modelos": m_be["MSE"],
            "RMSE_entre_modelos": m_be["RMSE"],
            "R2_entre_modelos": m_be["R2"],
            "Inflamma-unet_Mais_Perto_N": b_wins,
            "Inflamma-unet_Mais_Perto_%": round(b_wins / len(sub) * 100.0, 2) if len(sub) else np.nan,
            "Inflamma-unet+_Mais_Perto_N": e_wins,
            "Inflamma-unet+_Mais_Perto_%": round(e_wins / len(sub) * 100.0, 2) if len(sub) else np.nan,
            "Empates_N": ties,
            "Empates_%": round(ties / len(sub) * 100.0, 2) if len(sub) else np.nan,
        })
    df_duel = pd.DataFrame(duel_rows)

    # -------------------------------------------------------------------------
    # CSVs
    # -------------------------------------------------------------------------
    # 05: XY Concordância para a métrica principal (ex.: Area_mm2)
    df_gp_xy = pd.DataFrame({
        "Image": merged["image_raw"],
        "Linhagem_Arquivo": merged["__source_file__"],
        "Status_Curadoria": merged["Status_Curadoria"],
        f"Manual_{metric_col}": merged[f"{metric_col}__manual"],
        f"Automated_{metric_col}": merged[f"{metric_col}__automated"],
        f"Inflamma-unet_{metric_col}": merged[f"{metric_col}__inflamma_unet"],
        f"Inflamma-unet+_{metric_col}": merged[f"{metric_col}__inflamma_unet_plus"],
    })

    # 06 e 07: Column Erro Relativo Absoluto (%) — Todas e Somente Manuais
    def build_rel_error_table(sub_df):
        ref = sub_df[f"{metric_col}__manual"]
        out_t = pd.DataFrame({
            "Image": sub_df["image_raw"],
            "Linhagem_Arquivo": sub_df["__source_file__"],
            "Status_Curadoria": sub_df["Status_Curadoria"],
        })
        for suf, display_name in method_map:
            pred = sub_df[f"{metric_col}__{suf}"]
            err_abs = (pred - ref).abs()
            err_pct = np.where(ref.abs() > 1e-12, err_abs / ref.abs() * 100.0, np.nan)
            out_t[f"{display_name}_Erro_Rel_%"] = err_pct
        for suf, display_name in method_map:
            pred = sub_df[f"{metric_col}__{suf}"]
            out_t[f"{display_name}_Erro_Abs"] = (pred - ref).abs()
        return out_t

    df_gp_err_all = build_rel_error_table(merged)
    df_gp_err_man = build_rel_error_table(merged[merged["Precisou_Ajuste_Manual"]])

    # 08: Grouped R² e RMSE de todas as métricas
    piv_r2 = (
        df_eff_all.pivot(index="Metrica", columns="Metodo", values="R2")
        .reindex(index=shared_cols, columns=["Automated", "Inflamma-unet", "Inflamma-unet+"])
        .reset_index()
    )
    piv_rmse = (
        df_eff_all.pivot(index="Metrica", columns="Metodo", values="RMSE")
        .reindex(index=shared_cols, columns=["Automated", "Inflamma-unet", "Inflamma-unet+"])
        .reset_index()
    )

    # Salvar CSVs principais
    save_csv_br(df_manual_resumo, out_dir / "01_resumo_ajustes_manuais.csv")
    save_csv_br(df_eff_all, out_dir / "02_eficiencia_todas_imagens.csv")
    save_csv_br(df_eff_man, out_dir / "03_eficiencia_somente_manuais.csv")
    save_csv_br(df_duel, out_dir / "04_duelo_Inflamma-unet_vs_Inflamma-unet+.csv")
    save_csv_br(df_gp_xy, out_dir / f"05_XY_concordancia_{metric_col}.csv")
    save_csv_br(df_gp_err_all, out_dir / f"06_Column_erro_relativo_TODAS_{metric_col}.csv")
    save_csv_br(df_gp_err_man, out_dir / f"07_Column_erro_relativo_MANUAIS_{metric_col}.csv")
    save_csv_br(piv_r2, out_dir / "08_Grouped_R2_todas_metricas.csv")
    save_csv_br(piv_rmse, out_dir / "09_Grouped_RMSE_todas_metricas.csv")
    save_csv_br(merged, out_dir / "10_tabela_completa_todas_metricas.csv")

    # -------------------------------------------------------------------------
    # RESUMO NO TERMINAL
    # -------------------------------------------------------------------------
    print("\n" + "=" * 82)
    print("1. AJUSTES MANUAIS ORIGINAIS POR LINHAGEM / CSV")
    print("=" * 82)
    print(df_manual_resumo.to_string(index=False))

    cols_show = ["Metodo", "N_Pareadas", "MSE", "RMSE", "R2", "Erro_Rel_Abs_Media_%", "Erro_Rel_Abs_Mediana_%"]
    print("\n" + "=" * 82)
    print(f"2A. EFICIÊNCIA vs. MANUAL — TODAS AS IMAGENS ({metric_col})")
    print("=" * 82)
    print(df_eff_all[df_eff_all["Metrica"] == metric_col][cols_show].to_string(index=False))

    if tot_man > 0:
        print("\n" + "=" * 82)
        print(f"2B. EFICIÊNCIA vs. MANUAL — SOMENTE CASOS DE AJUSTE MANUAL ({metric_col})")
        print("=" * 82)
        print(df_eff_man[df_eff_man["Metrica"] == metric_col][cols_show].to_string(index=False))

    print("\n" + "=" * 82)
    print(f"3. Inflamma-unet vs. Inflamma-unet+ ({metric_col})")
    print("=" * 82)
    print(df_duel[df_duel["Metrica"] == metric_col].to_string(index=False))

    print(f"\n[SUCCESS] Todos os CSVs foram salvos em:\n          {out_dir}")


def main():
    print("=" * 82)
    print(" INFLAMMAHUB — Comparador 4 Vias (CSVs)")
    print(" Nomes: Manual | Automated | Inflamma-unet | Inflamma-unet+")
    print("=" * 82)

    curated_csvs = prompt_csv_source(
        "1/4 — CSVs do modo MANUAL",
        "Arraste a pasta com os 4 CSVs (4t1, 67nr, B16F1, LoVo) ou os 4 arquivos juntos",
    )
    auto_csvs = prompt_csv_source(
        "2/4 — CSV(s) do modo AUTOMATED",
        "Arraste a pasta ou os arquivos CSV do modo automático",
    )
    unet_csvs = prompt_csv_source(
        "3/4 — CSV(s) do modelo Inflamma-unet (Best)",
        "Arraste a pasta ou o(s) CSV(s) do Inflamma-unet",
    )
    unet_plus_csvs = prompt_csv_source(
        "4/4 — CSV(s) do modelo Inflamma-unet+ (Ensemble)",
        "Arraste a pasta ou o(s) CSV(s) do Inflamma-unet+",
    )

    out_dir = Path(__file__).resolve().parent / "comparacao_csvs_masks"
    run_pipeline(
        curated_csvs,
        auto_csvs,
        unet_csvs,
        unet_plus_csvs,
        out_dir,
    )

if __name__ == "__main__":
    main()