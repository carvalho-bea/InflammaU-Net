# =============================================================================
# INFLAMMAHUB: Exportação para ONNX + JSON
#   - InflammaU-Net  -> Fold 2 (melhor fold)
#   - InflammaU-Net+ -> Ensemble dos 5 folds (média das probabilidades)
# =============================================================================

import json
from pathlib import Path
import torch
import torch.nn as nn

BASE_DIR = Path(__file__).resolve().parent
CKPT_DIR = BASE_DIR / "checkpoints_unet"

OUT_UNET_DIR = BASE_DIR / "export" / "InflammaU-Net"
OUT_UNET_PLUS_DIR = BASE_DIR / "export" / "InflammaU-Net+"

BASE_CH = 32
TARGET_SIZE = 640
BEST_FOLD = 2
BEST_THRESHOLD = 0.60
ENSEMBLE_THRESHOLD = 0.51
DEFAULT_CROP_HEIGHT = 1944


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

    self.up4 = nn.ConvTranspose2d(
        base_ch * 16, base_ch * 8, kernel_size=2, stride=2
    )
    self.dec4 = ConvBlock(base_ch * 16, base_ch * 8, dropout=0.10)
    self.up3 = nn.ConvTranspose2d(
        base_ch * 8, base_ch * 4, kernel_size=2, stride=2
    )
    self.dec3 = ConvBlock(base_ch * 8, base_ch * 4)
    self.up2 = nn.ConvTranspose2d(
        base_ch * 4, base_ch * 2, kernel_size=2, stride=2
    )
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


class SingleFoldProbModel(nn.Module):

  def __init__(self, model: nn.Module):
    super().__init__()
    self.model = model

  def forward(self, x):
    return torch.sigmoid(self.model(x))


class EnsembleProbModel(nn.Module):

  def __init__(self, models: list):
    super().__init__()
    self.models = nn.ModuleList(models)

  def forward(self, x):
    probs = [torch.sigmoid(m(x)) for m in self.models]
    return torch.mean(torch.stack(probs, dim=0), dim=0)


def load_checkpoint(ckpt_path: Path) -> InflammaUNet:
  if not ckpt_path.exists():
    raise FileNotFoundError(f"Checkpoint não encontrado: {ckpt_path}")
  model = InflammaUNet(in_channels=1, out_channels=1, base_ch=BASE_CH)
  state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
  if isinstance(state, dict) and "state_dict" in state:
    state = state["state_dict"]
  model.load_state_dict(state)
  model.eval()
  return model


def save_onnx(module: nn.Module, onnx_path: Path, sample_input: torch.Tensor):
  torch.onnx.export(
      module,
      sample_input,
      str(onnx_path),
      export_params=True,
      opset_version=17,
      do_constant_folding=True,
      input_names=["input"],
      output_names=["probability"],
      dynamic_axes={"input": {0: "batch"}, "probability": {0: "batch"}},
      dynamo=False,
  )


def build_metadata(
    model_name: str,
    variant: str,
    onnx_filename: str,
    threshold: float,
    extra: dict,
) -> dict:
  return {
      "model_name": model_name,
      "variant": variant,
      "format": "onnx",
      "onnx_file": onnx_filename,
      "input": {
          "tensor_name": "input",
          "layout": "NCHW",
          "shape": [1, 1, TARGET_SIZE, TARGET_SIZE],
          "dtype": "float32",
          "channels": 1,
          "normalization": {
              "type": "zscore_clip_scale",
              "clip_range": [-4.0, 4.0],
              "divide_by": 4.0,
              "low_std_epsilon": 1e-6,
              "low_std_fallback": "(x / 127.5) - 1.0",
          },
      },
      "preprocessing": {
          "square_center_crop": True,
          "crop_height_limit_px": DEFAULT_CROP_HEIGHT,
          "allow_custom_crop_height": True,
          "resize_to": [TARGET_SIZE, TARGET_SIZE],
          "resize_interpolation": "INTER_AREA",
      },
      "output": {
          "tensor_name": "probability",
          "layout": "NCHW",
          "shape": [1, 1, TARGET_SIZE, TARGET_SIZE],
          "dtype": "float32",
          "value_range": [0.0, 1.0],
          "threshold": threshold,
          "restore_to_original_size": True,
          "restore_interpolation": "INTER_NEAREST",
      },
      **extra,
  }


def main():
  OUT_UNET_DIR.mkdir(parents=True, exist_ok=True)
  OUT_UNET_PLUS_DIR.mkdir(parents=True, exist_ok=True)

  sample_input = torch.randn(1, 1, TARGET_SIZE, TARGET_SIZE, dtype=torch.float32)

  # 1. InflammaU-Net (Fold 2)
  best_ckpt = CKPT_DIR / f"inflamma_unet_fold{BEST_FOLD}_full_sz{TARGET_SIZE}.pth"
  best_model = SingleFoldProbModel(load_checkpoint(best_ckpt)).eval()
  save_onnx(best_model, OUT_UNET_DIR / "inflamma_unet.onnx", sample_input)

  meta_unet = build_metadata(
      model_name="InflammaU-Net",
      variant="best_fold",
      onnx_filename="inflamma_unet.onnx",
      threshold=BEST_THRESHOLD,
      extra={"selected_fold": BEST_FOLD},
  )
  (OUT_UNET_DIR / "inflamma_unet.json").write_text(
      json.dumps(meta_unet, indent=2, ensure_ascii=False), encoding="utf-8"
  )

  # 2. InflammaU-Net+ (Ensemble dos 5 Folds)
  folds = [
      load_checkpoint(CKPT_DIR / f"inflamma_unet_fold{i}_full_sz{TARGET_SIZE}.pth")
      for i in range(1, 6)
  ]
  ens_model = EnsembleProbModel(folds).eval()
  save_onnx(ens_model, OUT_UNET_PLUS_DIR / "inflamma_unet_plus.onnx", sample_input)

  meta_unet_plus = build_metadata(
      model_name="InflammaU-Net+",
      variant="ensemble_5_folds",
      onnx_filename="inflamma_unet_plus.onnx",
      threshold=ENSEMBLE_THRESHOLD,
      extra={"folds": [1, 2, 3, 4, 5], "ensemble_aggregation": "mean_probability"},
  )
  (OUT_UNET_PLUS_DIR / "inflamma_unet_plus.json").write_text(
      json.dumps(meta_unet_plus, indent=2, ensure_ascii=False), encoding="utf-8"
  )

  print("[OK] Arquivos gerados:")
  print("  -", OUT_UNET_DIR / "inflamma_unet.onnx")
  print("  -", OUT_UNET_DIR / "inflamma_unet.json")
  print("  -", OUT_UNET_PLUS_DIR / "inflamma_unet_plus.onnx")
  print("  -", OUT_UNET_PLUS_DIR / "inflamma_unet_plus.json")


if __name__ == "__main__":
  main()