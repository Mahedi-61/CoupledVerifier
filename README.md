# Deep Coupled GAN-Based Score-Level Fusion for Multi-Finger Contact to Contactless Fingerprint Matching

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://github.com/Mahedi-61/CoupledVerifier) [![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-orange)](https://github.com/Mahedi-61/CoupledVerifier) [![Conference](https://img.shields.io/badge/BIOSIG-2022-blue)](https://github.com/Mahedi-61/CoupledVerifier) [![Backbone](https://img.shields.io/badge/Backbone-UNet%2FResNet%2FDenseNet-green)](https://github.com/Mahedi-61/CoupledVerifier) [![Status](https://img.shields.io/badge/Status-Reference%20Implementation-yellow)](https://github.com/Mahedi-61/CoupledVerifier)

[Md Mahedi Hasan](https://github.com/Mahedi-61), Nasser Nasrabadi, Jeremy Dawson\
Lane Department of Computer Science and Electrical Engineering, West Virginia University\
**International Conference of the Biometrics Special Interest Group (BIOSIG), 2022**

📄 [Paper (IEEE Xplore)](https://doi.org/10.1109/BIOSIG55365.2022.9897056) · 📄 [Publisher](https://dl.gi.de/items/dc8fc5d4-345e-4767-befc-ea442df5a600) · 📝 [Citation](#citation)

---

## Overview

Contactless fingerphoto sensors avoid the hygiene, latent-print, and elastic-deformation issues of contact-based sensors, but legacy fingerprint databases are overwhelmingly contact-based, so a contactless device is only useful if it can match reliably against them. Direct fingerphoto-to-fingerprint matching is hard: contactless images carry perspective distortion that contact images don't, and Siamese-style networks (the typical approach in prior work) are built for same-domain similarity, not cross-domain mapping.

This repository is the implementation of **CpGAN (Coupled GAN)**, a coupled conditional-GAN framework that instead learns to project both domains — contactless fingerphoto and contact-based fingerprint — into a shared low-dimensional embedding subspace, where matching becomes a simple distance comparison. The same framework can be extended to **multi-finger score-level fusion**, combining multiple fingers from the same subject for substantially more reliable verification.

## Highlights

- A coupled cGAN architecture that learns a shared embedding for cross-domain (contact ↔ contactless) fingerprint matching, instead of direct image-to-image comparison.
- A dedicated preprocessing pipeline (skin segmentation, histogram equalization, rotation correction, reliability-based quality filtering, core-point ROI cropping) that closes much of the domain gap before the network ever sees an image.
- A multi-finger score-fusion model: per-finger CpGAN verifiers plus a jointly-trained multi-finger verifier, combined via min-max normalization and averaging.
- Outperforms two commercial off-the-shelf matchers (Verifinger 12.0, Innovatrics) and prior state-of-the-art (Multi-Siamese CNN, Minutiae Attention) across three datasets, with **perfect verification (AUC = 100%, EER = 0%) when fusing four fingers**.

## Architecture

<p align="center"><img src="assets/architecture.png" alt="CpGAN architecture"></p>

Each domain (fingerphoto, fingerprint) has its own conditional GAN sub-network — a generator built as a U-Net-style encoder-decoder, paired with a discriminator that drives the adversarial loss. The two encoders are tied together via a **contrastive loss**, which pulls genuine pairs together and pushes impostor pairs apart in a shared 1,024-dimensional embedding space, and an **identity loss**, computed from the same embeddings, that sharpens the decision boundary between genuine and impostor pairs. Each generator additionally reconstructs its own domain's image (fingerphoto → fingerphoto, fingerprint → fingerprint) under an L2 reconstruction loss and the adversarial loss from its discriminator. The full objective is:

```
L_total = L_contrastive + λ1 · L_identity + λ2 · L_adversarial + λ3 · L2
```

For multi-finger verification, the same architecture is reused per finger position, plus one additional verifier trained on all fingers concatenated channel-wise:

## Preprocessing

To reduce sensor-induced variation before matching, every image is passed through skin/background segmentation, grayscale conversion, histogram equalization, and rotation correction; fingerphotos additionally undergo orientation/reliability estimation (discarding images with poorly defined ridge edges) followed by core-point detection and ROI cropping. All images are resized to 256×256 at a normalized 500 DPI, with random rotation, horizontal flipping, and random cropping applied as augmentation during training.

## Repository Structure

```
CoupledVerifier/
├── nets/                              # Generator / discriminator backbones
│   ├── unet.py                        # Plain U-Net generator
│   ├── attunet.py                     # Attention U-Net generator (A2)
│   ├── resnet.py, resnet_unet.py      # ResNet / ResNet-UNet generators
│   ├── mapper.py                      # ResNet18/DenseNet "Mapper" wrapper (A1, A5) + Discriminator
│   └── coatnet.py, network_utils.py   # Additional backbone / shared building blocks
├── model.py                           # Architecture dispatch (get_model), checkpoint loading,
│                                       #   single→multi-finger weight conversion
├── args.py                            # Command-line argument parser
├── config.py                          # Global experiment config (paths, hyperparameters)
├── dataset_pretrain.py                # Pretraining dataset loader
├── dataset_wvu.py / dataset_wvu_test.py  # WVU Multimodal / Non-Contact dataset loaders
├── train.py                           # Single-/multi-finger CpGAN training (fine-tuning stage)
├── train_pretrain_coupled.py          # Coupled-GAN pretraining
├── train_weighted_fusion.py           # Learned weighted score-fusion head
├── test_wvu.py, test_pretrain*.py     # Evaluation entry points
├── score_fusion.py / score_fusion_per_finger_model.py  # Min-max normalized score fusion
├── GenerateRocCurves.py, plot_roc.py  # ROC/DET curve generation (Fig. 5–6 style)
├── utils/                             # Dataset preparation & result-compilation scripts
├── utils_wvu_new.py / utils_wvu_old.py  # Dataset-specific helpers (AverageMeter, save/load, etc.)
├── checkpoints/                       # Saved model weights land here (gitignored)
└── experiments.sh                     # Runnable example commands for the full pipeline
```

## Installation

```bash
git clone https://github.com/Mahedi-61/CoupledVerifier.git
cd CoupledVerifier

conda create -n coupledverifier python=3.9
conda activate coupledverifier

pip install -r requirements.txt
```

## Datasets

| Dataset | Subjects / Fingers / Impressions | Used For | Notes |
|---|---|---|---|
| Multimodal-2012 (train) / Multimodal-2013 (test) | 714 / 2,106 / 2,106 (train); 286 / 1,218 / 1,218 (test) | Contact ↔ contactless fine-tuning and evaluation | In-house WVU dataset; 6 fingers per subject (right index/middle/ring, left index/middle/ring) |
| Multimodal-2009 + Multimodal-2012 + NIST 302 | 2,089 / 20,810 / 61,086 | CpGAN pretraining (contact ↔ contactless) | Compiled pretraining set |
| Multimodal-2009 + Multimodal-2012 + Multimodal-2013 | 2,175 / 21,670 / 69,934 | CpGAN pretraining (commercial fingerphoto ↔ Crossmatch Guardian) | Compiled pretraining set |
| Non-Contact Fingerprint Dataset-v1 | 129 / 516 / 516 | Commercial fingerphoto vs. Crossmatch Guardian matching | Left index/middle/ring/little fingers |
| [PolyU Cross-domain Fingerprint Dataset](https://www4.comp.polyu.edu.hk/~csajaykr/fingerphoto.htm) | 320 fingers, 2,880 pairs | Comparison with prior state-of-the-art | Standard 160/160 finger train/test split, 12/6 impressions |

These are in-house WVU datasets (Multimodal, Non-Contact Fingerprint Dataset-v1) plus the publicly available PolyU dataset. Place data under `../datasets/<train_dataset>/{photo,print}/` and `../datasets/<test_dataset>/{photo,print}/`, matching the paths built in `config.py` / `args.py`.

## Usage

See [`experiments.sh`](experiments.sh) for the full pipeline. Architecture codes (`--w_name` suffix): `A1` = ResNet-18, `A2` = Attention U-Net, `A3` = EfficientNet-V2, `A4` = ResNet-UNet, `A5` = DenseNet.

**1. Pretrain** a single-finger coupled GAN:
```bash
python train_pretrain_coupled.py \
    --dataset pretrain --pretrain_type gr \
    --w_name gr_F1_D3_A1 --num_fingers 1 --margin 60 --epochs 200
```

**2. Fine-tune** on a target dataset (e.g. WVU-Old), initializing from the pretrained weights:
```bash
python train.py \
    --dataset wvu_old --w_name gr_F1_D3_A1 --save_w_name gr_F1_D3_A1_wvuold \
    --num_fingers 1 --margin 65 --finetune --load_pretrain_weights \
    --conversion_type PvsO --epochs 200
```

**3. Test** single-finger verification:
```bash
python test_wvu.py \
    --dataset wvu_old --w_name gr_F1_D3_A1_wvuold \
    --num_fingers 1 --margin 65 --test --load_model
```

**4. Multi-finger fusion** — train and test on a finger combination (e.g. fingers 2 & 3):
```bash
python train.py \
    --dataset wvu_old --w_name gr_F2_D3_A1 --save_w_name gr_F2_D3_A1_wvuold \
    --num_fingers 2 --fnums 2 3 --margin 65 --finetune \
    --load_pretrain_weights --conversion_type PvsO --epochs 200

python test_wvu.py \
    --dataset wvu_old --w_name gr_F2_D3_A1_wvuold \
    --num_fingers 2 --fnums 2 3 --margin 65 --test --load_model
```

**5. Weighted score fusion** (learned fusion head over multiple checkpoints):
```bash
python train_weighted_fusion.py \
    --dataset wvu_old --w_name gr_F1_D3_A1_wvuold --load_model \
    --num_fusion_models 10 --save_fusion_model --epochs 500
```

## Results

### Individual finger matching (Table 5) — Multimodal-2013 Dataset

| Generator | AUC (%) | EER (%) | vs. Verifinger 12.0 | vs. Innovatrics |
|---|---|---|---|---|
| ResNet-18 | 99.55 | 2.38 | — | — |
| **U-Net** | **99.59** | **2.38** | 96.73 / 4.83 | 98.64 / 4.33 |
| DenseNet | 99.45 | 2.38 | — | — |

CpGAN (U-Net) beats Verifinger 12.0 by **+2.95% AUC** and Innovatrics by **+0.96% AUC**, with EER **50.72%** and **45.03%** lower than the two commercial matchers, respectively.

### Multi-finger score fusion (Table 6) — WVU Multimodal Dataset

| Fingers fused | Proposed Fusion AUC / EER (%) | Innovatrics AUC / EER (%) |
|---|---|---|
| 2 (index, middle) | 99.70 / 1.72 | 98.96 / 3.03 |
| 3 (index, middle, ring) | 99.90 / 1.68 | 97.29 / 2.92 |
| **4 (index, middle, ring, left-ring)** | **100.0 / 0.00** | **100.0 / 0.00** |

Verification performance improves monotonically with finger count, reaching perfect separation (AUC = 100%, EER = 0%) at four fingers.

### Comparison with state-of-the-art (Table 9) — PolyU Cross-Domain Dataset

| Method | EER (%) |
|---|---|
| Verifinger 12.0 | 19.31 |
| Multi-Siamese CNN | 7.11 |
| Minutiae Attention | 4.13 |
| **Proposed CpGAN** | **3.76** |

An **8.9% lower EER** than the previous best published method (Minutiae Attention) on the standard PolyU split.

## Sample Data

<p align="center"><img src="assets/dataset_samples.png" alt="Contact/contactless fingerprint pairs across three datasets"></p>

Example contact–contactless pairs from (a) the WVU Multimodal Dataset, (b) the Non-Contact Fingerprint Dataset-v1, and (c) the PolyU Cross-Domain Database — illustrating the perspective distortion and appearance gap that motivates the coupled embedding approach.

## Status

This release is a **reference implementation**. A few things to know before using it:

- The in-house **WVU Multimodal** and **Non-Contact Fingerprint Dataset-v1** are not publicly distributable; only the dataset loader code and PolyU-compatible paths are provided. You will need equivalent contact/contactless fingerprint pairs to train or evaluate.
- The generator backbones available in this release (`A1`–`A5` in `model.py`) are ResNet-18, Attention U-Net, EfficientNet-V2, ResNet-UNet, and DenseNet. The **plain U-Net** generator used for the paper's headline Table 5 result (99.59% AUC) is defined in `nets/unet.py`.

## Citation

If you build on this work, please cite:

```bibtex
@INPROCEEDINGS{hasan_couplegan_2022,
  author={Hasan, Md Mahedi and Nasrabadi, Nasser and Dawson, Jeremy},
  booktitle={2022 International Conference of the Biometrics Special Interest Group (BIOSIG)},
  title={Deep Coupled GAN-Based Score-Level Fusion for Multi-Finger Contact to Contactless Fingerprint Matching},
  year={2022},
  pages={1-7},
  doi={10.1109/BIOSIG55365.2022.9897056}}
```

## Acknowledgment

This material is based upon work supported by the Center for Identification Technology Research and the National Science Foundation under Grant 1650474.

## Contact

For questions or issues with this repository, please open an issue on GitHub or contact [@Mahedi-61](https://github.com/Mahedi-61).
