<div align="center">

# InflammaU-Net

**Segmentação automatizada de culturas celulares 3D (esferoides e organoides) via U-Net para integração ao [CarcinoMeter](https://github.com/InflammaHUB/CarcinoMeter)**

*Automated segmentation of 3D cell cultures (spheroids and organoids) via U-Net for integration with [CarcinoMeter](https://github.com/InflammaHUB/CarcinoMeter)*

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c.svg)](https://pytorch.org/)
[![ONNX](https://img.shields.io/badge/Export-ONNX%20%2B%20JSON-005CED.svg)](https://onnx.ai/)
[![CarcinoMeter](https://img.shields.io/badge/Plugin%20for-CarcinoMeter%20v1.5%2B-8B0000.svg)](https://github.com/InflammaHUB/CarcinoMeter)

**[🇧🇷 Versão em Português](#portugues)** | **[🇺🇸 English Version](#english)**

<br>

<img src="inflammaunet.jpeg" alt="InflammaU-Net" width="750"/>

</div>

## Contexto acadêmico / Academic context

Este repositório reúne o código, os modelos exportados e os resultados de validação desenvolvidos como trabalho final da disciplina **ESQ724 - Fundamentos de Aprendizado de Máquina**, da Escola de Química da Universidade Federal do Rio de Janeiro (UFRJ).

This repository contains the code, exported models, validation data and experimental results developed as the final project for **ESQ724 - Fundamentals of Machine Learning** at the Federal University of Rio de Janeiro (UFRJ).

---

<a id="portugues"></a>

# Português

## Sobre o projeto

A InflammaU-Net é uma rede U-Net supervisionada para segmentar culturas celulares tridimensionais em fotomicrografias de contraste de fase. Ela foi criada como modelo complementar ao [CarcinoMeter](https://github.com/InflammaHUB/CarcinoMeter) para reduzir ajustes manuais em esferoides irregulares, organoides ramificados e imagens de baixo contraste.

## Modelos disponíveis

| Modelo | Conteúdo | Threshold recomendado |
|---|---|---:|
| **InflammaU-Net** | Melhor fold individual (Fold 2) | `0.60` |
| **InflammaU-Net+** | Média das probabilidades dos cinco folds | `0.51` |

Baixe os pacotes prontos na página oficial de [Releases do InflammaU-Net](https://github.com/carvalho-bea/InflammaU-Net/releases):

- **InflammaU-Net:** `inflamma_unet.onnx` + `inflamma_unet.json`
- **InflammaU-Net+:** `inflamma_unet_plus.onnx` + `inflamma_unet_plus.json`

Os metadados JSON informam ao CarcinoMeter o nome do modelo, o formato da entrada, o recorte, o redimensionamento, a normalização e o limite de binarização.

## Estrutura do repositório

| Caminho | Descrição |
|---|---|
| [`inflamma_unet.py`](inflamma_unet.py) | Pré-processamento, arquitetura, treino por validação cruzada e métricas |
| [`export_inflamma_unet.py`](export_inflamma_unet.py) | Exportação do melhor fold e do ensemble para ONNX e JSON |
| [`checkpoints_unet/`](checkpoints_unet/) | Pesos PyTorch dos cinco folds |
| [`dados/`](dados/) | Arquivos compactados das [imagens originais](https://drive.google.com/file/d/105RoccqQrrpX_OT4q6M0lumeY6qH9sIP/view?usp=drive_link), máscaras e conjunto de teste |
| [`validacao/`](validacao/) | Métricas por fold, épocas e gráficos de validação |
| [`teste/`](teste/) | Comparações com o CarcinoMeter, CSVs e figuras |

## Arquitetura e método

- Entrada: imagem em níveis de cinza de `640 x 640` pixels.
- Recorte: maior quadrado central possível, limitado a `1944 x 1944` pixels.
- Redimensionamento: `INTER_AREA` para imagens e `INTER_NEAREST` para máscaras.
- Normalização: padronização z-score por imagem. Imagens com desvio padrão próximo de zero usam `(pixels / 127.5) - 1`.
- Arquitetura: U-Net simétrica de quatro níveis, com convoluções `3 x 3`, GroupNorm, ReLU, MaxPool, skip connections e Dropout nas regiões mais profundas.
- Canais: `32`, `64`, `128`, `256` e `512`.
- Função de perda: `0.30 x BCE + 0.70 x Tversky`, com `alpha = 0.40` e `beta = 0.60`.
- Otimizador: AdamW, com taxa de aprendizado `5e-4` e `weight_decay = 1e-4`.
- Treino: cinco folds com `KFold(n_splits=5, shuffle=True, random_state=42)`.
- Configuração: lote 2, 4 passos de acumulação de gradiente, até 21 épocas e early stopping.
- Hardware: CUDA quando disponível, torch-directml como opção no Windows, ou CPU como alternativa.

Os dados de treino são aumentados aleatoriamente com rotações de 90°, reflexões, brilho, contraste, correção gama e desfoque gaussiano suave.

## Resultados

### Validação cruzada

O conjunto utilizado para validação cruzada contém 496 pares imagem-máscara. A média dos cinco folds foi:

| Métrica | Resultado |
|---|---:|
| Dice médio | `0.9803 ± 0.0022` |
| IoU médio | `0.9613 ± 0.0043` |
| Melhor Dice | Fold 2, `0.9838` |
| Melhor IoU | Fold 2, `0.9682` |

Os resultados completos por época estão em [`validacao/`](validacao/).

### Avaliação integrada no CarcinoMeter

Em um conjunto independente de 60 imagens, o modo automático por Otsu exigiu ajuste manual em 29 imagens (48,3%). Os modelos foram comparados com a segmentação manual.

| Método | R² da área | RMSE da área | Erro relativo médio |
|---|---:|---:|---:|
| CarcinoMeter com Otsu | `0.9041` | `0.08134 mm²` | `7.40%` |
| InflammaU-Net, Fold 2 | `0.9982` | `0.01112 mm²` | `2.17%` |
| InflammaU-Net+, ensemble | `0.9980` | `0.01163 mm²` | `2.05%` |

Os resultados completos estão em [`teste/`](teste/).

<div align="center">
<img src="teste/diagnosticos_comparativos/4t1_b16f1.png" alt="Comparação visual das segmentações" width="800"/>
<br/>
<img src="teste/comparacao_csvs_masks/graphs_imgs/03_area_agreement_vs_manual.png" alt="Concordância de área" width="800"/>
</div>

## Uso no CarcinoMeter

1. Baixe o [CarcinoMeter](https://github.com/InflammaHUB/CarcinoMeter) versão 1.5 ou superior.
2. Escolha **InflammaU-Net** ou **InflammaU-Net+**.
3. Mantenha o arquivo `.onnx` e o arquivo `.json` correspondente na mesma pasta.
4. No CarcinoMeter, abra o seletor de modelo de IA e carregue o arquivo `.json`.
5. Execute a análise sobre as imagens. Inspecione os painéis `*_detail.png` para auditar os resultados.

## Reproduzir o treinamento

### Dependências

Crie um ambiente Python 3.11 e instale:

```powershell
py -3.11 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision opencv-python numpy pandas scikit-learn matplotlib seaborn onnx onnxruntime

# Opcional no Windows para GPU AMD:
python -m pip install torch-directml
```

### Preparar os dados

Extraia [`originais.7z`](https://drive.google.com/file/d/105RoccqQrrpX_OT4q6M0lumeY6qH9sIP/view?usp=drive_link) em `dados/originais_png/` e mantenha as máscaras extraídas de [`dados/gabarito.7z`](dados/gabarito.7z) em `dados/gabarito/`.

As máscaras devem seguir o padrão de nome `<nome_da_imagem>_mask.png`. Por exemplo:

```text
dados/originais_png/IMG00125.png
dados/gabarito/IMG00125_mask.png
```

O diretório `dados/originais_png/` não é criado automaticamente pelo script.

### Treinar e exportar

```powershell
python inflamma_unet.py
python export_inflamma_unet.py
```

O treino salva os checkpoints em `checkpoints_unet/` e cria a métrica em `validacao/` ou na raiz do projeto, conforme a execução atual do script. A exportação gera os dois pacotes em `export/`.

## Comparação externa e geração de figuras

Os scripts em [`teste/`](teste/) são interativos e esperam arquivos CSV ou pastas obtidas no CarcinoMeter:

```powershell
python teste/compare.py
python teste/generate_imgs.py
python teste/generate_graphs.py
```

Os scripts de comparação utilizam caminhos fornecidos pelo usuário no terminal e não precisam estar ligados a um conjunto de dados fixo.

## Créditos e referências

- Ronneberger, O.; Fischer, P.; Brox, T. **U-Net: Convolutional Networks for Biomedical Image Segmentation**. MICCAI, 2015. [Artigo](https://link.springer.com/chapter/10.1007/978-3-319-24574-4_28)
- Rueda-Toicen, A. **U-Net Tutorial - Practical Computer Vision**. [Notebook no Google Colab](https://colab.research.google.com/github/andandandand/practical-computer-vision/blob/main/notebooks/U-net_Tutorial.ipynb)
- [CarcinoMeter](https://github.com/InflammaHUB/CarcinoMeter), Laboratório de Inflamação, IBCCF/UFRJ. Registro INPI: `BR512026010380-0`.
- Bibliotecas principais: PyTorch, ONNX Runtime, OpenCV, NumPy, Pandas, scikit-learn, Matplotlib e Seaborn.

Ferramentas de inteligência artificial generativa foram utilizadas como apoio técnico na implementação de scripts auxiliares e na resolução de erros. A autora revisou e validou o método, os experimentos e a documentação publicada.

---

<a id="english"></a>

# English

## Overview

InflammaU-Net is a supervised U-Net model for segmenting three-dimensional cell cultures in phase-contrast micrographs. It complements [CarcinoMeter](https://github.com/InflammaHUB/CarcinoMeter) by reducing manual adjustments for irregular spheroids, branched organoids and low-contrast boundaries.

## Available models

| Model | Contents | Recommended threshold |
|---|---|---:|
| **InflammaU-Net** | Best individual fold (Fold 2) | `0.60` |
| **InflammaU-Net+** | Average probability map from five folds | `0.51` |

Download the ready-to-use packages from the official [InflammaU-Net Releases page](https://github.com/carvalho-bea/InflammaU-Net/releases):

- **InflammaU-Net:** `inflamma_unet.onnx` + `inflamma_unet.json`
- **InflammaU-Net+:** `inflamma_unet_plus.onnx` + `inflamma_unet_plus.json`

The JSON metadata tells CarcinoMeter the model name, input format, cropping, resizing, normalization and binarization threshold.

## Repository layout

| Path | Description |
|---|---|
| [`inflamma_unet.py`](inflamma_unet.py) | Preprocessing, U-Net architecture, 5-fold training and metrics |
| [`export_inflamma_unet.py`](export_inflamma_unet.py) | Export of the best fold and ensemble to ONNX and JSON |
| [`checkpoints_unet/`](checkpoints_unet/) | Five PyTorch checkpoints |
| [`dados/`](dados/) | Compressed archives containing [original images](https://drive.google.com/file/d/105RoccqQrrpX_OT4q6M0lumeY6qH9sIP/view?usp=drive_link), masks and test data |
| [`validacao/`](validacao/) | Cross-validation logs and charts |
| [`teste/`](teste/) | CarcinoMeter comparison scripts, CSV files and figures |

## Method

- Input: one-channel grayscale image at `640 x 640`.
- Center crop: largest possible square, limited to `1944 x 1944`.
- Resize: `INTER_AREA` for images and `INTER_NEAREST` for masks.
- Normalization: per-image z-score standardization. Images with a standard deviation close to zero use `(pixels / 127.5) - 1`.
- Architecture: four-level symmetric U-Net with `3 x 3` convolutions, GroupNorm, ReLU, MaxPool, skip connections and Dropout in the deeper regions.
- Channels: `32`, `64`, `128`, `256`, `512`.
- Loss: `0.30 x BCE + 0.70 x Tversky` with `alpha = 0.40` and `beta = 0.60`.
- Optimizer: AdamW with learning rate `5e-4` and weight decay `1e-4`.
- Cross-validation: `KFold(n_splits=5, shuffle=True, random_state=42)`.
- Configuration: batch size 2, four gradient accumulation steps, up to 21 epochs and early stopping.
- Hardware: CUDA when available, torch-directml as an option on Windows, or CPU as a fallback.

Training augmentations include 90-degree rotations, flips, brightness and contrast changes, gamma correction and mild Gaussian blur.

## Results

### Cross-validation

The cross-validation dataset contains 496 image-mask pairs. The mean across the five folds was:

| Metric | Result |
|---|---:|
| Mean Dice | `0.9803 ± 0.0022` |
| Mean IoU | `0.9613 ± 0.0043` |
| Best Dice | Fold 2, `0.9838` |
| Best IoU | Fold 2, `0.9682` |

Complete epoch-level results are available in [`validacao/`](validacao/).

### Integrated evaluation in CarcinoMeter

In an independent test set of 60 images, classical Otsu segmentation required manual adjustment for 29 images (48.3%). The models were compared with manual segmentation.

| Method | Area R² | Area RMSE | Mean relative error |
|---|---:|---:|---:|
| CarcinoMeter Otsu | `0.9041` | `0.08134 mm²` | `7.40%` |
| InflammaU-Net, Fold 2 | `0.9982` | `0.01112 mm²` | `2.17%` |
| InflammaU-Net+, ensemble | `0.9980` | `0.01163 mm²` | `2.05%` |

Complete results are available in [`teste/`](teste/).

<div align="center">
<img src="teste/diagnosticos_comparativos/4t1_b16f1.png" alt="Visual comparison of segmentations" width="800"/>
<br/>
<img src="teste/comparacao_csvs_masks/graphs_imgs/03_area_agreement_vs_manual.png" alt="Area agreement" width="800"/>
</div>

## Using the models

1. Download [CarcinoMeter](https://github.com/InflammaHUB/CarcinoMeter) v1.5 or later.
2. Choose **InflammaU-Net** or **InflammaU-Net+**.
3. Keep the `.onnx` file in the same folder as its corresponding `.json` file.
4. In CarcinoMeter, open the AI model selector and load the `.json` file.
5. Run the analysis on the images and inspect the `*_detail.png` panels to audit the results.

## Training reproducibility

### Dependencies

Create a Python 3.11 environment and install:

```powershell
py -3.11 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision opencv-python numpy pandas scikit-learn matplotlib seaborn onnx onnxruntime

# Optional on Windows for AMD GPUs:
python -m pip install torch-directml
```

### Prepare the data

Extract [`originals.7z`](https://drive.google.com/file/d/105RoccqQrrpX_OT4q6M0lumeY6qH9sIP/view?usp=drive_link) to `dados/originais_png/` and extract [`dados/gabarito.7z`](dados/gabarito.7z) to `dados/gabarito/`.

Mask filenames must follow the `<image_name>_mask.png` pattern. For example:

```text
dados/originais_png/IMG00125.png
dados/gabarito/IMG00125_mask.png
```

The `dados/originais_png/` directory is not created automatically by the script.

### Train and export

```powershell
python inflamma_unet.py
python export_inflamma_unet.py
```

Training saves the checkpoints in `checkpoints_unet/` and writes the metrics to `validacao/` or to the project root, depending on the script's current output path. Export creates both packages in `export/`.

## External comparison and figure generation

The scripts in [`teste/`](teste/) are interactive and expect CSV files or folders obtained from CarcinoMeter:

```powershell
python teste/compare.py
python teste/generate_imgs.py
python teste/generate_graphs.py
```

The comparison scripts use paths entered by the user in the terminal and are not tied to a fixed dataset.

## Credits and references

- Ronneberger, O.; Fischer, P.; Brox, T. **U-Net: Convolutional Networks for Biomedical Image Segmentation**. MICCAI, 2015. [Article](https://link.springer.com/chapter/10.1007/978-3-319-24574-4_28)
- Rueda-Toicen, A. **U-Net Tutorial - Practical Computer Vision**. [Google Colab notebook](https://colab.research.google.com/github/andandandand/practical-computer-vision/blob/main/notebooks/U-net_Tutorial.ipynb)
- [CarcinoMeter](https://github.com/InflammaHUB/CarcinoMeter), Laboratory of Inflammation, IBCCF/UFRJ. INPI registration: `BR512026010380-0`.
- Main libraries: PyTorch, ONNX Runtime, OpenCV, NumPy, Pandas, scikit-learn, Matplotlib and Seaborn.

Generative AI tools were used as technical support for auxiliary scripts and error resolution. The project author reviewed and validated the implementation, experiments and documentation.
