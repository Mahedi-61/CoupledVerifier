#!/usr/bin/env bash
# Reproducible experiment commands for CoupledVerifier.
#
# Architecture codes (last segment of --w_name):
#   A1 = ResNet-18  |  A2 = Attention U-Net  |  A5 = DenseNet
#
# Pretrain-type codes (first segment of --w_name):
#   gr = Groll  |  g = G  |  bin = Binary
#
# Finger counts:  --num_fingers 1/2/3/4
# Margin:         60 for pretrain/wvu_new, 65 for wvu_old (paper default)

# ---------------------------------------------------------------------------
# 1. PRE-TRAIN on Groll dataset (single finger, ResNet-18)
# ---------------------------------------------------------------------------
python train_pretrain_coupled.py \
    --dataset pretrain \
    --pretrain_type gr \
    --w_name gr_F1_D3_A1 \
    --num_fingers 1 \
    --margin 60 \
    --epochs 200

# ---------------------------------------------------------------------------
# 2. TEST the pretrained model (evaluates on wvu_new_combine test split)
# ---------------------------------------------------------------------------
python test_pretrain.py \
    --dataset pretrain \
    --pretrain_type gr \
    --w_name gr_F1_D3_A1 \
    --num_fingers 1 \
    --margin 60 \
    --test \
    --load_model

# ---------------------------------------------------------------------------
# 3a. FINE-TUNE on WVU-Old  (pretrain → wvu_old, single finger)
# ---------------------------------------------------------------------------
python train.py \
    --dataset wvu_old \
    --w_name gr_F1_D3_A1 \
    --save_w_name gr_F1_D3_A1_wvuold \
    --num_fingers 1 \
    --margin 65 \
    --finetune \
    --load_pretrain_weights \
    --conversion_type PvsO \
    --epochs 200

# ---------------------------------------------------------------------------
# 3b. TEST on WVU-Old (single finger, ResNet-18, with test-aug + ensemble)
# ---------------------------------------------------------------------------
python test_wvu.py \
    --dataset wvu_old \
    --w_name gr_F1_D3_A1_wvuold \
    --num_fingers 1 \
    --margin 65 \
    --test \
    --load_model

# ---------------------------------------------------------------------------
# 4a. FINE-TUNE on WVU-New  (pretrain → wvu_new, single finger)
# ---------------------------------------------------------------------------
python train.py \
    --dataset wvu_new \
    --w_name gr_F1_D3_A1 \
    --save_w_name gr_F1_D3_A1_wvunew \
    --num_fingers 1 \
    --margin 60 \
    --finetune \
    --load_pretrain_weights \
    --conversion_type OvsVFP \
    --epochs 200

# ---------------------------------------------------------------------------
# 4b. TEST on WVU-New (single finger)
# ---------------------------------------------------------------------------
python test_wvu.py \
    --dataset wvu_new \
    --w_name gr_F1_D3_A1_wvunew \
    --num_fingers 1 \
    --margin 60 \
    --test \
    --load_model

# ---------------------------------------------------------------------------
# 5. MULTI-FINGER: train 2-finger model on WVU-Old (fingers 2 & 3)
# ---------------------------------------------------------------------------
python train.py \
    --dataset wvu_old \
    --w_name gr_F2_D3_A1 \
    --num_fingers 2 \
    --fnums 2 3 \
    --margin 65 \
    --finetune \
    --load_pretrain_weights \
    --conversion_type PvsO \
    --save_w_name gr_F2_D3_A1_wvuold \
    --epochs 200

# Test multi-finger on WVU-Old
python test_wvu.py \
    --dataset wvu_old \
    --w_name gr_F2_D3_A1_wvuold \
    --num_fingers 2 \
    --fnums 2 3 \
    --margin 65 \
    --test \
    --load_model

# ---------------------------------------------------------------------------
# 6. ALL standard finger-pair combinations (wvu_old, 2 fingers)
# ---------------------------------------------------------------------------
python test_wvu.py \
    --dataset wvu_old \
    --w_name gr_F2_D3_A1_wvuold \
    --num_fingers 2 \
    --margin 65 \
    --all_pairs \
    --test \
    --load_model

# ---------------------------------------------------------------------------
# 7. WEIGHTED FUSION  (train then test)
# ---------------------------------------------------------------------------
# train fusion head
python train_weighted_fusion.py \
    --dataset wvu_old \
    --w_name gr_F1_D3_A1_wvuold \
    --load_model \
    --num_fusion_models 10 \
    --save_fusion_model \
    --epochs 500

# evaluate with fusion head
python train_weighted_fusion.py \
    --dataset wvu_old \
    --w_name gr_F1_D3_A1_wvuold \
    --load_model \
    --num_fusion_models 10 \
    --do_test

# ---------------------------------------------------------------------------
# 8. PRETRAIN score-fusion test (per-finger score fusion on pretrained model)
# ---------------------------------------------------------------------------
python test_pretrain_score_fusion.py \
    --dataset pretrain \
    --pretrain_type gr \
    --w_name gr_F1_D3_A1 \
    --num_fingers 2 \
    --fnums 7 8 \
    --margin 60 \
    --test \
    --load_model
