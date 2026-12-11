# =============================================================================
# INFLAMMAHUB: Inferência em Imagens Novas (_best e _ensemble dos 5 Folds)
# =============================================================================
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn

# -----------------------------------------------------------------------------
# CONFIGURAÇÕES
# -----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
CHECKPOINTS_DIR = BASE_DIR / "checkpoints_unet"

# Imagens novas para testar
NEW_IMAGES_DIR = BASE_DIR / "dados" / "imagens_teste"

# Pastas de saída solicitadas
OUT_BEST_DIR = BASE_DIR / "_best"
OUT_ENSEMBLE_DIR = BASE_DIR / "_ensemble"

# Melhor fold e seu melhor threshold
BEST_FOLD = 2
BEST_FOLD_THRESHOLD = 0.60

# Threshold para o ensemble dos 5 folds
# (Média dos melhores thresholds dos 5 folds: (0.45 + 0.60 + 0.45 + 0.50 + 0.55)/5 = 0.51)
ENSEMBLE_THRESHOLD = 0.51

TARGET_SIZE = 640
BASE_CH = 32

# -----------------------------------------------------------------------------
# ARQUITETURA E PRÉ-PROCESSAMENTO (idênticos ao inflamma_unet.py)
# -----------------------------------------------------------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        num_groups = 8 if out_ch % 8 == 0 else 4
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups, out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        layers.extend([
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups, out_ch),
            nn.ReLU(inplace=True),
        ])
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class InflammaUNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, base_ch=32):
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc1 = ConvBlock(in_channels, base_ch)
        self.enc2 = ConvBlock(base_ch, base_ch * 2)
        self.enc3 = ConvBlock(base_ch * 2, base_ch * 4, dropout=0.10)
        self.enc4 = ConvBlock(base_ch * 4, base_ch * 8, dropout=0.15)
        self.bottleneck = ConvBlock(base_ch * 8, base_ch * 16, dropout=0.20)

        self.up4 = nn.ConvTranspose2d(base_ch * 16, base_ch * 8, kernel_size=2, stride=2)
        self.dec4 = ConvBlock(base_ch * 16, base_ch * 8, dropout=0.10)
        self.up3 = nn.ConvTranspose2d(base_ch * 8, base_ch * 4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(base_ch * 8, base_ch * 4)
        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(base_ch * 4, base_ch * 2)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(base_ch * 2, base_ch)

        self.out_conv = nn.Conv2d(base_ch, out_channels, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out_conv(d1)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    try:
        import torch_directml
        dev = torch_directml.device()
        _ = torch.ones((1,), device=dev) + 1
        return dev
    except Exception:
        return torch.device("cpu")


def preprocess_for_model(img_gray, target_size=640):
    h, w = img_gray.shape[:2]
    side = min(h, w, 1944)
    x1 = max(0, (w - side) // 2)
    y1 = max(0, (h - side) // 2)
    x2 = x1 + side
    y2 = y1 + side

    cropped = img_gray[y1:y2, x1:x2]
    resized = cv2.resize(cropped, (target_size, target_size), interpolation=cv2.INTER_AREA).astype(np.float32)

    mean = float(np.mean(resized))
    std = float(np.std(resized))
    if std > 1e-6:
        img_norm = np.clip((resized - mean) / std, -4.0, 4.0) / 4.0
    else:
        img_norm = (resized / 127.5) - 1.0

    tensor = torch.from_numpy(img_norm.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    crop_box = (x1, y1, x2, y2, side)
    return tensor, crop_box, (h, w)


def restore_to_original_size(mask_640, crop_box, orig_hw):
    x1, y1, x2, y2, side = crop_box
    orig_h, orig_w = orig_hw

    mask_crop = cv2.resize(mask_640, (side, side), interpolation=cv2.INTER_NEAREST)
    full_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
    full_mask[y1:y2, x1:x2] = mask_crop
    return full_mask


def load_fold_models(ckpt_dir: Path, device, base_ch=32, target_size=640):
    models = {}
    for fold_idx in range(1, 6):
        ckpt_path = ckpt_dir / f"inflamma_unet_fold{fold_idx}_full_sz{target_size}.pth"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint não encontrado: {ckpt_path}")
        model = InflammaUNet(in_channels=1, out_channels=1, base_ch=base_ch).to(device)
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state)
        model.eval()
        models[fold_idx] = model
    return models


def main():
    if not NEW_IMAGES_DIR.exists():
        NEW_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        print(f"[AVISO] Pasta criada: {NEW_IMAGES_DIR}")
        print("Coloque as imagens novas dentro dela e rode o script novamente.")
        return

    extensions = ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff")
    files = []
    for ext in extensions:
        files.extend(NEW_IMAGES_DIR.glob(ext))
        files.extend(NEW_IMAGES_DIR.glob(ext.upper()))
    image_paths = sorted(set(p.resolve() for p in files))

    if not image_paths:
        print(f"[AVISO] Nenhuma imagem encontrada em: {NEW_IMAGES_DIR}")
        return

    OUT_BEST_DIR.mkdir(parents=True, exist_ok=True)
    OUT_ENSEMBLE_DIR.mkdir(parents=True, exist_ok=True)

    device = get_device()
    print(f"[INFO] Dispositivo ativo: {device}")
    print(f"[INFO] Carregando os 5 checkpoints de: {CHECKPOINTS_DIR}")
    models = load_fold_models(CHECKPOINTS_DIR, device, base_ch=BASE_CH, target_size=TARGET_SIZE)

    if BEST_FOLD not in models:
        raise ValueError(f"BEST_FOLD={BEST_FOLD} inválido. Use um valor entre 1 e 5.")

    print(f"[INFO] Processando {len(image_paths)} imagens novas...")
    print(f"       -> _best     : Fold {BEST_FOLD} | threshold = {BEST_FOLD_THRESHOLD:.2f}")
    print(f"       -> _ensemble : Média dos 5 Folds | threshold = {ENSEMBLE_THRESHOLD:.2f}")

    with torch.no_grad():
        for img_path in image_paths:
            img_gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img_gray is None:
                print(f"[WARNING] Falha ao ler: {img_path.name}")
                continue

            x_tensor, crop_box, orig_hw = preprocess_for_model(img_gray, target_size=TARGET_SIZE)
            x_tensor = x_tensor.to(device)

            probs_per_fold = {}
            for fold_idx, model in models.items():
                logits = model(x_tensor)
                prob_map = torch.sigmoid(logits).squeeze().cpu().numpy()
                probs_per_fold[fold_idx] = prob_map

            # 1. Máscara do melhor modelo (BEST_FOLD com BEST_FOLD_THRESHOLD)
            best_prob = probs_per_fold[BEST_FOLD]
            best_mask_640 = (best_prob >= BEST_FOLD_THRESHOLD).astype(np.uint8) * 255
            best_mask_orig = restore_to_original_size(best_mask_640, crop_box, orig_hw)

            # 2. Máscara do ensemble (média das probabilidades dos 5 folds com ENSEMBLE_THRESHOLD)
            ensemble_prob = np.mean(list(probs_per_fold.values()), axis=0)
            ens_mask_640 = (ensemble_prob >= ENSEMBLE_THRESHOLD).astype(np.uint8) * 255
            ens_mask_orig = restore_to_original_size(ens_mask_640, crop_box, orig_hw)

            best_out_path = OUT_BEST_DIR / f"{img_path.stem}_best.png"
            ens_out_path = OUT_ENSEMBLE_DIR / f"{img_path.stem}_ensemble.png"

            cv2.imwrite(str(best_out_path), best_mask_orig)
            cv2.imwrite(str(ens_out_path), ens_mask_orig)

    print(f"[SUCCESS] Máscaras _best salvas em: {OUT_BEST_DIR}")
    print(f"[SUCCESS] Máscaras _ensemble salvas em: {OUT_ENSEMBLE_DIR}")


if __name__ == "__main__":
    main()