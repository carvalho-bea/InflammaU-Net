# =============================================================================
# INFLAMMAHUB: Gerador de Imagens de Diagnóstico (Máscaras + Validation)
#
# Estrutura esperada na pasta arrastada (ex.: imagens_teste):
#   - Imagens originais diretamente na raiz da pasta (ex.: 4T1 D3 IMG05441.JPG)
#   - Subpastas dos 4 métodos:
#       * manual_CarcinoMeter
#       * automated_CarcinoMeter
#       * inflammaunet_CarcinoMeter
#       * inflammaunet+_CarcinoMeter
#
# =============================================================================
from pathlib import Path
import re
import cv2
import numpy as np


# =============================================================================
# 1. ENTRADA INTERATIVA E NORMALIZAÇÃO DE NOMES
# =============================================================================
def parse_folder_input(raw_input: str) -> Path:
    text = raw_input.strip()
    if text.startswith("& "):
        text = text[2:].strip()
    text = text.strip('"').strip("'")
    return Path(text).resolve()


def prompt_root_image_folder() -> Path:
    while True:
        print("\n>>> Arraste a pasta raiz com as imagens originais e as 4 subpastas (*_CarcinoMeter)")
        raw = input("    Pasta raiz: ").strip()
        if raw:
            p = parse_folder_input(raw)
            if p.is_dir():
                return p
        print("[ERRO] Caminho de pasta inválido. Tente novamente.")

def normalize_full_stem(name: str) -> str:
    stem = Path(str(name).strip()).stem
    pattern = re.compile(
        r"(_detail|_mask|_validation|_best|_ensemble|_inflamma[-_]?unet\+|_inflamma[-_]?unet|"
        r"_quantified|_clean|_unet|_manual|_automated|_auto)$",
        flags=re.IGNORECASE,
    )
    prev = None
    while prev != stem:
        prev = stem
        stem = pattern.sub("", stem).strip()
    return re.sub(r"[\s\-]+", "_", stem.lower()).strip("_")

def extract_img_code(name: str) -> str:
    """Extrai o código IMGxxxxx como fallback secundário."""
    stem = Path(str(name).strip()).stem
    m = re.search(r"(img[_-]?\d+)", stem, flags=re.IGNORECASE)
    if m:
        return re.sub(r"[^a-z0-9]", "", m.group(1).lower())
    return normalize_full_stem(name)

# =============================================================================
# 2. LEITURA / ESCRITA UNICODE E EXTRAÇÃO DOS PAINÉIS DO _detail
# =============================================================================
def cv2_imread_unicode(path: Path, flags=cv2.IMREAD_COLOR):
    buf = np.fromfile(str(path), dtype=np.uint8)
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, flags)

def cv2_imwrite_unicode(path: Path, img: np.ndarray):
    ext = path.suffix if path.suffix else ".png"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        with open(path, "wb") as f:
            f.write(buf)
    return ok

def is_detail_image(path: Path, img_shape=None) -> bool:
    if "_detail" in path.stem.lower():
        return True
    if img_shape is not None:
        h, w = img_shape[:2]
        if w > 0 and h > 0 and (w / float(h)) > 2.4:
            return True
    return False

def detect_panel_inner_box(panel_bgr: np.ndarray, mode: str = "mask"):
    h, w = panel_bgr.shape[:2]
    gray = cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2GRAY)

    if mode == "mask":
        fg = gray < 55
    else:
        fg = gray < 242

    row_ratio = fg.mean(axis=1)
    col_ratio = fg.mean(axis=0)

    ys = np.where(row_ratio > 0.25)[0]
    xs = np.where(col_ratio > 0.25)[0]

    if len(ys) < 10 or len(xs) < 10:
        y1, y2 = int(h * 0.14), h - max(2, int(h * 0.015))
        x1, x2 = max(2, int(w * 0.015)), w - max(2, int(w * 0.015))
        return y1, y2, x1, x2

    y1, y2 = int(ys[0]), int(ys[-1]) + 1
    x1, x2 = int(xs[0]), int(xs[-1]) + 1
    return y1, y2, x1, x2

def extract_mask_and_validation_from_detail(detail_bgr: np.ndarray):
    h, w = detail_bgr.shape[:2]
    panel_w = w // 3
    if panel_w < 20:
        raise ValueError("Imagem _detail com largura inválida.")

    mid_panel = detail_bgr[:, panel_w : 2 * panel_w]
    right_panel = detail_bgr[:, 2 * panel_w :]
    my1, my2, mx1, mx2 = detect_panel_inner_box(mid_panel, mode="mask")
    mask_gray = cv2.cvtColor(mid_panel[my1:my2, mx1:mx2], cv2.COLOR_BGR2GRAY)
    mask_bin = (mask_gray > 127).astype(np.uint8)
    vy1, vy2, vx1, vx2 = detect_panel_inner_box(right_panel, mode="validation")
    if abs((vy2 - vy1) - (my2 - my1)) <= 6 and abs((vx2 - vx1) - (mx2 - mx1)) <= 6:
        vy1, vy2, vx1, vx2 = my1, my2, mx1, min(right_panel.shape[1], mx2)
    val_crop = right_panel[vy1:vy2, vx1:vx2].copy()

    return mask_bin, val_crop


# =============================================================================
# 3. INDEXAÇÃO DA PASTA RAIZ
# =============================================================================
def find_method_subfolders(root_dir: Path) -> dict:
    subdirs = [d for d in root_dir.iterdir() if d.is_dir() and d.name != "diagnosticos_comparativos"]
    mapping = {
        "Manual": None,
        "Automated": None,
        "Inflamma-unet": None,
        "Inflamma-unet+": None,
    }

    for d in subdirs:
        low = d.name.lower()
        if "inflammaunet+" in low or "inflamma-unet+" in low or "inflamma_unet+" in low or "ensemble" in low:
            mapping["Inflamma-unet+"] = d
        elif "inflammaunet" in low or "inflamma-unet" in low or "inflamma_unet" in low or "best" in low:
            mapping["Inflamma-unet"] = d
        elif "manual" in low:
            mapping["Manual"] = d
        elif "automated" in low or "auto" in low:
            mapping["Automated"] = d

    return mapping


def index_original_images(root_dir: Path):
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    records = []
    for p in sorted(root_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        low = p.stem.lower()
        if any(tag in low for tag in ("_detail", "_mask", "_quantified", "_clean", "_diagnostico")):
            continue
        records.append({
            "path": p,
            "name": p.name,
            "stem": p.stem,
            "key": normalize_full_stem(p.name),
            "code": extract_img_code(p.name),
        })
    return records


def index_method_folder(folder: Path):
    exts = ".png"
    detail_by_key = {}
    detail_code_cand = {}
    mask_by_key = {}
    mask_code_cand = {}

    if folder is None or not folder.is_dir():
        return detail_by_key, {}, mask_by_key, {}

    for p in sorted(folder.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        low = p.stem.lower()
        if "_quantified" in low or "_clean" in low or "_diagnostico" in low:
            continue

        key = normalize_full_stem(p.name)
        code = extract_img_code(p.name)

        if "_detail" in low:
            detail_by_key[key] = p
            detail_code_cand.setdefault(code, []).append(p)
        else:
            mask_by_key[key] = p
            mask_code_cand.setdefault(code, []).append(p)

    def unique_code_map(cand_dict):
        out = {}
        for code, plist in cand_dict.items():
            uniq_keys = {normalize_full_stem(x.name) for x in plist}
            if len(uniq_keys) == 1:
                out[code] = plist[0]
        return out

    return detail_by_key, unique_code_map(detail_code_cand), mask_by_key, unique_code_map(mask_code_cand)

def resolve_file(key: str, code: str, by_key: dict, by_code: dict):
    if key in by_key:
        return by_key[key]
    if code in by_code:
        return by_code[code]
    return None

# =============================================================================
# 4. RENDERIZAÇÃO DAS FIGURAS COMPARATIVAS (MÁSCARAS E VALIDATION)
# =============================================================================
def build_comparison_strip(
    orig_bgr: np.ndarray,
    method_panels: dict,
    out_path: Path,
    is_mask_mode: bool = False,
):
    h0, w0 = orig_bgr.shape[:2]
    cell_w = 340
    cell_h = max(220, int(round(h0 * (cell_w / float(w0)))))

    def fit_img(img_bgr, is_mask=False):
        if img_bgr.shape[1] != cell_w or img_bgr.shape[0] != cell_h:
            interp = (
                cv2.INTER_NEAREST
                if is_mask
                else (cv2.INTER_AREA if img_bgr.shape[1] > cell_w else cv2.INTER_CUBIC)
            )
            return cv2.resize(img_bgr, (cell_w, cell_h), interpolation=interp)
        return img_bgr.copy()

    def make_na_tile():
        blank = np.full((cell_h, cell_w, 3), 245 if not is_mask_mode else 15, dtype=np.uint8)
        txt_col = (90, 90, 90) if not is_mask_mode else (180, 180, 180)
        cv2.putText(
            blank, "N/A", (cell_w // 2 - 28, cell_h // 2 + 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, txt_col, 2, cv2.LINE_AA,
        )
        return blank

    img_orig_tile = fit_img(orig_bgr, is_mask=False)

    ordered_methods = [
        ("Manual", True),
        ("Automated", False),
        ("Inflamma-unet", False),
        ("Inflamma-unet+", False),
    ]

    columns = [("Image", img_orig_tile, True)]
    for label, is_bold in ordered_methods:
        panel = method_panels.get(label)
        if panel is None:
            tile = make_na_tile()
        else:
            tile = fit_img(panel, is_mask=is_mask_mode)
        columns.append((label, tile, is_bold))

    pad_x = 14
    pad_y = 14
    hdr_h = 48
    line_w = 2
    col_total_w = cell_w + 2 * pad_x
    row_total_h = cell_h + 2 * pad_y

    n_cols = len(columns)
    total_w = n_cols * col_total_w + (n_cols - 1) * line_w
    total_h = hdr_h + line_w + row_total_h

    canvas = np.full((total_h, total_w, 3), 255, dtype=np.uint8)
    canvas[hdr_h : hdr_h + line_w, :] = (20, 20, 20)

    for idx, (title, panel_img, is_bold) in enumerate(columns):
        x0 = idx * (col_total_w + line_w)
        if idx > 0:
            canvas[:, x0 - line_w : x0] = (20, 20, 20)

        font = cv2.FONT_HERSHEY_DUPLEX if is_bold else cv2.FONT_HERSHEY_SIMPLEX
        f_scale = 0.72
        thick = 2 if is_bold else 1
        (tw, th), _ = cv2.getTextSize(title, font, f_scale, thick)
        tx = x0 + (col_total_w - tw) // 2
        ty = (hdr_h + th) // 2
        cv2.putText(canvas, title, (tx, ty), font, f_scale, (15, 15, 15), thick, cv2.LINE_AA)

        ix = x0 + pad_x
        iy = hdr_h + line_w + pad_y
        canvas[iy : iy + cell_h, ix : ix + cell_w] = panel_img

    cv2_imwrite_unicode(out_path, canvas)


# =============================================================================
# 5. PIPELINE PRINCIPAL
# =============================================================================
def generate_diagnostics_from_folder(root_dir: Path):
    method_dirs = find_method_subfolders(root_dir)
    print("\n[INFO] Subpastas de métodos detectadas:")
    for m_name, m_path in method_dirs.items():
        print(f"       - {m_name:15s}: {m_path.name if m_path else 'NÃO ENCONTRADA'}")

    originals = index_original_images(root_dir)
    if not originals:
        print("\n[ERRO] Nenhuma imagem original encontrada diretamente na raiz da pasta.")
        return

    print(f"\n[INFO] Imagens originais encontradas na raiz: {len(originals)}")

    indexed_methods = {}
    for m_name, m_path in method_dirs.items():
        indexed_methods[m_name] = index_method_folder(m_path)

    out_base = root_dir / "diagnosticos_comparativos"
    out_masks_dir = out_base / "mascaras"
    out_val_dir = out_base / "validation"
    out_masks_dir.mkdir(parents=True, exist_ok=True)
    out_val_dir.mkdir(parents=True, exist_ok=True)

    n_ok = 0
    for rec in originals:
        orig_bgr = cv2_imread_unicode(rec["path"], cv2.IMREAD_COLOR)
        if orig_bgr is None:
            print(f"[AVISO] Falha ao ler imagem original: {rec['name']}")
            continue

        key = rec["key"]
        code = rec["code"]

        mask_tiles = {}
        val_tiles = {}

        for m_name in ["Manual", "Automated", "Inflamma-unet", "Inflamma-unet+"]:
            det_k, det_c, msk_k, msk_c = indexed_methods[m_name]
            p_det = resolve_file(key, code, det_k, det_c)
            p_msk = resolve_file(key, code, msk_k, msk_c)

            mask_bin = None
            val_crop = None

            if p_det is not None:
                det_bgr = cv2_imread_unicode(p_det, cv2.IMREAD_COLOR)
                if det_bgr is not None:
                    try:
                        mask_bin, val_crop = extract_mask_and_validation_from_detail(det_bgr)
                    except Exception as exc:
                        print(f"[AVISO] Erro ao extrair painéis de {p_det.name}: {exc}")

            if p_msk is not None:
                msk_bgr = cv2_imread_unicode(p_msk, cv2.IMREAD_COLOR)
                if msk_bgr is not None and not is_detail_image(p_msk, msk_bgr.shape):
                    gray = cv2.cvtColor(msk_bgr, cv2.COLOR_BGR2GRAY)
                    mask_bin = (gray > 127).astype(np.uint8)

            if mask_bin is not None:
                m_vis = np.zeros((mask_bin.shape[0], mask_bin.shape[1], 3), dtype=np.uint8)
                m_vis[mask_bin > 0] = (255, 255, 255)
                mask_tiles[m_name] = m_vis
            else:
                mask_tiles[m_name] = None

            val_tiles[m_name] = val_crop

        safe_stem = re.sub(r'[\\/:*?"<>|]+', "_", rec["stem"])

        build_comparison_strip(
            orig_bgr=orig_bgr,
            method_panels=mask_tiles,
            out_path=out_masks_dir / f"{safe_stem}_diagnostico_mascaras.png",
            is_mask_mode=True,
        )

        build_comparison_strip(
            orig_bgr=orig_bgr,
            method_panels=val_tiles,
            out_path=out_val_dir / f"{safe_stem}_diagnostico_validation.png",
            is_mask_mode=False,
        )

        n_ok += 1

    print(f"\n[SUCCESS] {n_ok} par(es) de imagens de diagnóstico gerados em:")
    print(f"          - Máscaras  : {out_masks_dir}")
    print(f"          - Validation: {out_val_dir}")


def main():
    print("=" * 82)
    print("Gerador de Imagens de Diagnóstico (Máscaras + Validation)")
    print("=" * 82)
    root_dir = prompt_root_image_folder()
    generate_diagnostics_from_folder(root_dir)


if __name__ == "__main__":
    main()