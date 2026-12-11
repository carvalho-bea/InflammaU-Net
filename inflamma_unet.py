# =============================================================================
# INFLAMMAHUB: InflammaU-Net
# Author: Beatriz Carvalho <beacarvalho@biof.ufrj.br>
# Description: 4-level U-Net for automated spheroid and organoid segmentation.
# =============================================================================

# =============================================================================
# 1. IMPORTS & DEPENDENCIES
# =============================================================================
from pathlib import Path
import time
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# =============================================================================
# 2. GLOBAL VARIABLES & PATHS
# =============================================================================
VERSION = "1.0.0"

BASE_DIR = Path(__file__).resolve().parent
RAW_IMAGES_DIR = BASE_DIR / "dados" / "originais_png"
MASKS_DIR = BASE_DIR / "dados" / "gabarito"
CHECKPOINTS_DIR = BASE_DIR / "checkpoints_unet"

CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# 3. UTILITY FUNCTIONS (DEVICE, I/O, LETTERBOX & AUGMENTATION)
# =============================================================================
try:
  import torch_directml
  DIRECTML_AVAILABLE = True
except ImportError:
  torch_directml = None
  DIRECTML_AVAILABLE = False

# Tenta inicializar o DirectML para compatibilidade com placas AMD no Windows (minha placa)
def get_initial_device():
  # Caso a placa do professor seja NVIDIA, usará CUDA normalmente
  if torch.cuda.is_available():
    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[INFO] Using CUDA GPU: {gpu_name}")
    return dev, False

  if DIRECTML_AVAILABLE:
    try:
      dev = torch_directml.device()
      _ = torch.ones((1,), device=dev) + 1
      print(f"[INFO] Using DirectML device: {dev}")
      return dev, True
    except Exception as e:
      print(f"[WARNING] DirectML fallback to CPU ({e}).")

  # Fallback universal
  print("[INFO] No GPU accelerator active. Using CPU.")
  return torch.device("cpu"), False

#Encontra arquivos de imagem e máscara correspondente de acordo com o nome antes da extensão e antes do *_mask.png e forma o par colocando na lista
def list_image_mask_pairs(raw_dir: Path, mask_dir: Path):
  extensions = ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff")
  files = []
  for ext in extensions:
    files.extend(raw_dir.glob(ext))
    files.extend(raw_dir.glob(ext.upper()))

  unique_files = sorted(set(p.resolve() for p in files))
  pairs = []
  for img_path in unique_files:
    mask_path = mask_dir / f"{img_path.stem}_mask.png"
    if mask_path.exists():
      pairs.append((img_path, mask_path))
  return pairs

# Corta as fotos para o maior quadrado centralizado possível (1944x1944) e redimensiona para 640x640 (tamanho que meu pc conseguiu treinar sem explodir e morrer)
def crop_square_and_resize(img, target_size=640, is_mask=False):
  h, w = img.shape[:2]
  side = min(h, w, 1944)

  x1 = max(0, (w - side) // 2)
  y1 = max(0, (h - side) // 2)
  x2 = x1 + side
  y2 = y1 + side

  cropped = img[y1:y2, x1:x2]
  interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA
  return cv2.resize(cropped, (target_size, target_size), interpolation=interp)

# Embaralha intensidade de luz, desfoque e rotacionamento das imagens para aumentar a variedade de dados sem precisar de mais imagens
def apply_augmentation(img_gray, mask_bin, rng):
  h, w = img_gray.shape[:2]

  rotation = int(rng.integers(0, 4))
  if rotation > 0:
    img_gray = np.rot90(img_gray, k=rotation)
    mask_bin = np.rot90(mask_bin, k=rotation)

  if rng.random() < 0.5:
    img_gray = np.fliplr(img_gray)
    mask_bin = np.fliplr(mask_bin)
  if rng.random() < 0.5:
    img_gray = np.flipud(img_gray)
    mask_bin = np.flipud(mask_bin)

  if rng.random() < 0.70:
    alpha = float(rng.uniform(0.85, 1.15))
    beta = float(rng.uniform(-18.0, 18.0))
    img_gray = np.clip(img_gray * alpha + beta, 0.0, 255.0)

  if rng.random() < 0.30:
    gamma = float(rng.uniform(0.80, 1.25))
    img_gray = np.power(np.clip(img_gray / 255.0, 0.0, 1.0), gamma) * 255.0

  if rng.random() < 0.25:
    img_gray = cv2.GaussianBlur(img_gray, (3, 3), 0)

  mask_bin = (mask_bin > 0.5).astype(np.float32)
  return (
      np.ascontiguousarray(img_gray, dtype=np.float32),
      np.ascontiguousarray(mask_bin, dtype=np.float32),
  )

# Normalização dos valores de escala de cinza (que vão de 0 a 255) para um intervalo de -1 a 1 para acelerar o treinamento
def normalize_image(img_scaled):
  img_f = img_scaled.astype(np.float32)
  mean = float(np.mean(img_f))
  std = float(np.std(img_f))
  if std > 1e-6:
    img_norm = np.clip((img_f - mean) / std, -4.0, 4.0) / 4.0 # failsafe para excluir std que sejam extremos (em uma distribuição normal praticamente 100% dos dados ficam entre -4 e 4 desvios padrão)
  else:
    img_norm = (img_f / 127.5) - 1.0 # caso a imagem seja quase toda uniforme, o std seria muito próximo do zero e poderia dar erro
  return img_norm.astype(np.float32)

# Salva os dados de treinamento para fazer auditoria depois mesmo que o terminal feche
def save_metrics_csv(rows, file_path: Path):
  if not rows:
    return

  df = pd.DataFrame(rows)
  for col in df.columns:
    if pd.api.types.is_numeric_dtype(df[col]):
      df[col] = df[col].apply(
          lambda x: (
              f"{x:.6f}".rstrip("0").rstrip(".").replace(".", ",")
              if pd.notnull(x) and str(x) != ""
              else ""
          )
      )

  df.to_csv(file_path, index=False, sep=";", encoding="utf-8-sig")


# =============================================================================
# 4. DATASET & MODEL ARCHITECTURE (4-LEVEL GROUPNORM U-NET)
# =============================================================================
class SpheroidDataset(Dataset): # Dataset para o PyTorch que carrega os pares de imagem-máscara, recorta/redimensiona, aplica augment (se ativo), normaliza e retorna tensores prontos.
  def __init__(
      self,
      pairs,
      target_size = 640,
      augment = False,
      seed = 42,
  ):
    self.pairs = pairs
    self.target_size = target_size
    self.augment = augment
    self.rng = np.random.default_rng(seed)

  def __len__(self):
    return len(self.pairs)

  def __getitem__(self, idx):
    img_path, mask_path = self.pairs[idx]
    img_gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    mask_raw = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if img_gray is None or mask_raw is None:
      raise FileNotFoundError(f"Failed to read pair: {img_path} | {mask_path}")

    img_scaled = crop_square_and_resize(img_gray, target_size=self.target_size, is_mask=False).astype(np.float32)
    mask_scaled = crop_square_and_resize(mask_raw, target_size=self.target_size, is_mask=True)
    mask_bin = (mask_scaled > 127).astype(np.float32)

    if self.augment:
      img_scaled, mask_bin = apply_augmentation(img_scaled, mask_bin, self.rng)

    img_norm = normalize_image(img_scaled)
    x_tensor = torch.from_numpy(img_norm).unsqueeze(0)
    y_tensor = torch.from_numpy(mask_bin).unsqueeze(0)
    return x_tensor, y_tensor

class ConvBlock(nn.Module): # Bloco de convolução das imagens (Conv3x3 -> GroupNorm -> ReLU, com Dropout2d opcional no meio) usado nos níveis da U-Net.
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


class InflammaUNet(nn.Module): # Arquitetura U-Net de 4 níveis com GroupNorm e Dropout nos níveis profundos
  def __init__(self, in_channels=1, out_channels=1, base_ch=24):
    super().__init__()
    self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    # descida do U em 4 níveis
    self.enc1 = ConvBlock(in_channels, base_ch)
    self.enc2 = ConvBlock(base_ch, base_ch * 2)
    self.enc3 = ConvBlock(base_ch * 2, base_ch * 4, dropout=0.10)
    self.enc4 = ConvBlock(base_ch * 4, base_ch * 8, dropout=0.15)

    # bottleneck
    self.bottleneck = ConvBlock(base_ch * 8, base_ch * 16, dropout=0.20)

    # subida do U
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

class BCETverskyLoss(nn.Module): # Função de perda BCE + Tversky para segmentação
  def __init__(
      self,
      bce_weight=0.30,
      tversky_weight=0.70,
      alpha=0.4,
      beta=0.6, # penaliza um pouco mais os falsos negativos que falsos positivos pra evitar deixar peçoes do esferoide de fora 
      smooth=1.0,
  ):
    super().__init__()
    self.bce_weight = bce_weight
    self.tversky_weight = tversky_weight
    self.alpha = alpha
    self.beta = beta
    self.smooth = smooth

  def forward(self, logits, targets):
    probs = torch.sigmoid(logits).clamp(1e-6, 1.0 - 1e-6)
    bce_loss = -(targets * torch.log(probs) + (1.0 - targets) * torch.log(1.0 - probs)).mean()

    dims = (1, 2, 3)
    tp = (probs * targets).sum(dim=dims)
    fp = (probs * (1.0 - targets)).sum(dim=dims)
    fn = ((1.0 - probs) * targets).sum(dim=dims)

    tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
    tversky_loss = (1.0 - tversky).mean()
    return self.bce_weight * bce_loss + self.tversky_weight * tversky_loss


# =============================================================================
# 5. VALIDATION & TUNING
# =============================================================================
def evaluate_loader(model, loader, criterion, device, threshold=0.50): # Avalia o modelo durante treinamento e retorna perda média, métricas de pixel/sobreposição e erro de área.
  model.eval()
  total_loss = 0.0
  tp = fp = fn = tn = 0
  area_sq_errors = []

  with torch.no_grad():
    for x_batch, y_batch in loader:
      x_batch = x_batch.to(device)
      y_batch = y_batch.to(device)
      logits = model(x_batch)
      total_loss += criterion(logits, y_batch).item()

      probs = torch.sigmoid(logits)
      preds = (probs >= threshold).float()

      tp += ((preds == 1) & (y_batch == 1)).sum().item()
      tn += ((preds == 0) & (y_batch == 0)).sum().item()
      fp += ((preds == 1) & (y_batch == 0)).sum().item()
      fn += ((preds == 0) & (y_batch == 1)).sum().item()

      for i in range(preds.shape[0]):
        pred_area = float(preds[i].sum().item())
        gt_area = float(y_batch[i].sum().item())
        area_sq_errors.append((pred_area - gt_area) ** 2)

  mean_loss = total_loss / max(1, len(loader))
  precision = tp / max(1, tp + fp)
  recall = tp / max(1, tp + fn)
  accuracy = (tp + tn) / max(1, tp + tn + fp + fn)
  dice = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)
  iou = tp / max(1.0, tp + fp + fn)
  area_mse = float(np.mean(area_sq_errors)) if area_sq_errors else 0.0
  area_rmse = float(np.sqrt(area_mse))

  return {
      "loss": mean_loss,
      "prec": precision,
      "rec": recall,
      "acc": accuracy,
      "dice": dice,
      "iou": iou,
      "area_mse": area_mse,
      "area_rmse": area_rmse,
  }

def find_best_threshold(model, loader, device): # Busca, entre uma grade de thresholds, o ponto que maximiza o Dice para mostrar depois na melhor época de cada fold
  model.eval()
  thresholds = [0.45, 0.50, 0.55, 0.60]
  counts = {t: [0, 0, 0] for t in thresholds}

  with torch.no_grad():
    for x_batch, y_batch in loader:
      probs = torch.sigmoid(model(x_batch.to(device))).cpu().numpy()
      gt = y_batch.numpy()
      for t in thresholds:
        pred = (probs >= t).astype(np.float32)
        counts[t][0] += int(((pred == 1) & (gt == 1)).sum())
        counts[t][1] += int(((pred == 1) & (gt == 0)).sum())
        counts[t][2] += int(((pred == 0) & (gt == 1)).sum())

  best_thr = 0.50
  best_dice = -1.0
  for t, (tp, fp, fn) in counts.items():
    dice = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)
    if dice > best_dice:
      best_dice = dice
      best_thr = t
  return best_thr, best_dice


# =============================================================================
# 6. TRAINING (5-FOLD CROSS-VALIDATION)
# =============================================================================
def train_fold(      # função que executa o treinamento de um fold, salvando a melhor época e realizando o calculo do melhor threshhold no final
    fold_idx,
    train_subset,
    val_subset,
    target_size,
    batch_size,
    accum_steps,
    epochs,
    base_ch,
    device,
    lr=5e-4,
    threshold=0.50,
    patience=4,
    min_delta=1.5e-3,
    history_rows=None,
):
  
  train_loader = DataLoader(SpheroidDataset(train_subset, target_size=target_size, augment=True, seed=42 + fold_idx * 100), batch_size=batch_size, shuffle=True, num_workers=0)
  val_loader = DataLoader(SpheroidDataset(val_subset, target_size=target_size, augment=False), batch_size=batch_size, shuffle=False, num_workers=0)
  criterion = BCETverskyLoss(bce_weight=0.30, tversky_weight=0.70, alpha=0.40, beta=0.60)
  model = InflammaUNet(in_channels=1, out_channels=1, base_ch=base_ch).to(device)
  optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
  scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2, threshold=min_delta, threshold_mode="abs")

  best_dice = -1.0
  ref_dice = -1.0
  best_metrics = None
  epochs_without_improvement = 0
  ckpt_path = (CHECKPOINTS_DIR/ f"inflamma_unet_fold{fold_idx}_full_sz{target_size}.pth")

  for epoch in range(1, epochs + 1):
    t0 = time.time()
    model.train()
    train_loss = 0.0
    optimizer.zero_grad()

    total_steps = len(train_loader)
    for step, (x_batch, y_batch) in enumerate(train_loader, start=1):
      x_batch = x_batch.to(device)
      y_batch = y_batch.to(device)

      logits = model(x_batch)
      loss = criterion(logits, y_batch)
      train_loss += loss.item()

      (loss / accum_steps).backward()

      if (step % accum_steps == 0) or (step == total_steps):
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad()

    train_loss /= max(1, total_steps)
    m = evaluate_loader(model, val_loader, criterion, device, threshold=threshold)
    scheduler.step(m["dice"])
    elapsed = time.time() - t0
    current_lr = optimizer.param_groups[0]["lr"]

    marker = ""
    if m["dice"] > best_dice:
      best_dice = m["dice"]
      best_metrics = m
      epochs_without_improvement = 0
      torch.save(model.state_dict(), ckpt_path)
      marker = " *"
    if m["dice"] > (ref_dice + min_delta):
      ref_dice = m["dice"]
      epochs_without_improvement = 0
    else:
      epochs_without_improvement += 1

    print(
        f"[Fold {fold_idx} | Epoch {epoch:02d}/{epochs}] "
        f"Train Loss: {train_loss:.4f} | Val Loss: {m['loss']:.4f} | "
        f"Prec: {m['prec']:.4f} | Rec: {m['rec']:.4f} | Acc: {m['acc']:.4f} | "
        f"Dice: {m['dice']:.4f} | IoU: {m['iou']:.4f} | "
        f"MSE: {m['area_mse']:.1f} | RMSE: {m['area_rmse']:.1f} | "
        f"lr: {current_lr:.1e} | {elapsed:.1f}s{marker}"
    )

    if history_rows is not None:
      history_rows.append({
          "stage": "val",
          "fold": fold_idx,
          "epoch": epoch,
          "train_loss": round(train_loss, 6),
          "val_loss": round(m["loss"], 6),
          "prec": round(m["prec"], 6),
          "rec": round(m["rec"], 6),
          "acc": round(m["acc"], 6),
          "dice": round(m["dice"], 6),
          "iou": round(m["iou"], 6),
          "area_mse": round(m["area_mse"], 2),
          "area_rmse": round(m["area_rmse"], 2),
          "time_s": round(elapsed, 2),
      })

    if patience is not None and epochs_without_improvement >= patience:
      print(f"[INFO] Fold {fold_idx} early stopping at epoch {epoch}.")
      break

  model.load_state_dict(
      torch.load(ckpt_path, map_location=device, weights_only=False)
  )
  opt_thr, opt_dice = find_best_threshold(model, val_loader, device)
  print(
      f"[SUCCESS] Fold {fold_idx} best checkpoint -> Val Dice@{threshold:.2f}:"
      f" {best_dice:.4f} | Best Val Thr: {opt_thr:.2f}"
      f" (Dice: {opt_dice:.4f})"
  )

  return ckpt_path, opt_dice, opt_thr, best_metrics


def main(): # função mestra, que prepara o hardware e as imagens, dando as instruções do treinamento
  device, using_dml = get_initial_device()
  pairs = list_image_mask_pairs(RAW_IMAGES_DIR, MASKS_DIR)
  print(f"[INFO] Total image-mask pairs found: {len(pairs)}")

  if len(pairs) < 490: # Interrompe cedo se houver falha de carregamento de muitos pares (a pasta tem 496 pares)
    print("[WARNING] Too few images found. Check RAW_IMAGES_DIR and MASKS_DIR.")
    return

  # --- Configuração do treinamento ---
  TARGET_SIZE = 640
  BATCH_SIZE = 2
  ACCUM_STEPS = 4
  BASE_CH = 32
  LEARNING_RATE = 5e-4
  EPOCHS = 21
  PATIENCE = 4
  REF_THRESHOLD = 0.50
  RUN_ALL_FOLDS = True

# Validação cruzada em 5 folds
  kf = KFold(n_splits=5, shuffle=True, random_state=42)
  best_dices = []
  best_ious = []
  history_rows = []

  for fold_idx, (train_idx, val_idx) in enumerate(kf.split(pairs), start=1):
    if not RUN_ALL_FOLDS and fold_idx > 1:
      break

    print(
        f"\n--- Fold {fold_idx}/5"
        f" {TARGET_SIZE}x{TARGET_SIZE}, batch={BATCH_SIZE}, accum={ACCUM_STEPS},"
        f" base_ch={BASE_CH}, lr={LEARNING_RATE:.0e} ---")
    train_subset = [pairs[i] for i in train_idx]
    val_subset = [pairs[i] for i in val_idx]

    try:
      _, best_dice, _, best_m = train_fold(
          fold_idx,
          train_subset,
          val_subset,
          TARGET_SIZE,
          BATCH_SIZE,
          ACCUM_STEPS,
          EPOCHS,
          BASE_CH,
          device,
          lr=LEARNING_RATE,
          threshold=REF_THRESHOLD,
          patience=PATIENCE,
          history_rows=history_rows,
      )
    except RuntimeError as e: # Plano de contingência caso o DirectML estoure memória ou falhe
      if using_dml and BATCH_SIZE > 1:
        print(f"[WARNING] DirectML error ({e}). Retrying with batch=1...")
        BATCH_SIZE = 1
        ACCUM_STEPS = 8
        _, best_dice, _, best_m = train_fold(
            fold_idx,
            train_subset,
            val_subset,
            TARGET_SIZE,
            BATCH_SIZE,
            ACCUM_STEPS,
            EPOCHS,
            BASE_CH,
            device,
            lr=LEARNING_RATE,
            threshold=REF_THRESHOLD,
            patience=PATIENCE,
            history_rows=history_rows,
        )
      elif using_dml:
        print(
            f"[WARNING] DirectML error ({e}). Falling back to CPU on fold"
            f" {fold_idx}..."
        )
        device = torch.device("cpu")
        using_dml = False
        _, best_dice, _, best_m = train_fold(
            fold_idx,
            train_subset,
            val_subset,
            TARGET_SIZE,
            BATCH_SIZE,
            ACCUM_STEPS,
            EPOCHS,
            BASE_CH,
            device,
            lr=LEARNING_RATE,
            threshold=REF_THRESHOLD,
            patience=PATIENCE,
            history_rows=history_rows,
        )
      else:
        raise

    best_dices.append(best_dice)
    if best_m:
      best_ious.append(best_m["iou"])

  print(
      "\n[INFO] Best folds summary -> "
      f"Dice: {np.mean(best_dices):.4f} ± {np.std(best_dices):.4f} | "
      f"IoU: {np.mean(best_ious):.4f} ± {np.std(best_ious):.4f}"
  )
  print(f"[SUCCESS] Model checkpoints saved in: {CHECKPOINTS_DIR}")

  if history_rows:
    csv_path = BASE_DIR / "metrics_5fold_val_full_sz640.csv"
    save_metrics_csv(history_rows, csv_path)
    print(f"[SUCCESS] Validation metrics saved to: {csv_path}")


if __name__ == "__main__":
  main()