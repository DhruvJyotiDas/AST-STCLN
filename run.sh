#!/bin/bash
# AST-STCLN — STCLN paper protocol (crop-level splits)
# Single GPU recommended (A16 partitions have NCCL P2P issues)

set -e
cd "/home/omkar/CROP MAPPING/AST-STCLN"

# ────────────────────────────────────────────────────────────────────────
# STEP 0 — Kill any old runs (A-STCLN or similar) before starting
# ────────────────────────────────────────────────────────────────────────
# pkill -f pretrain.py || true
# pkill -f finetune.py || true
# pkill -f torchrun    || true
# sleep 3

# ────────────────────────────────────────────────────────────────────────
# STEP 1 — Data sanity check  (run once)
# ────────────────────────────────────────────────────────────────────────
echo "=== Step 1: Data sanity check ==="
CUDA_VISIBLE_DEVICES=0 python3 check_data.py

# Should print:
#   Pretrain crop pool: 7936
#   Finetune split: train 152, val 152, test 7632
#   ✓ All checks passed.

# ────────────────────────────────────────────────────────────────────────
# STEP 2 — Pretrain (~30-50 hours on single A16)
#     7936 crops, batch=16 → 496 batches/epoch × 100 epochs
# ────────────────────────────────────────────────────────────────────────
echo "=== Step 2: Pretrain ==="
nohup bash -c 'CUDA_VISIBLE_DEVICES=0 python3 pretrain.py' \
  > pretrain_log.txt 2>&1 &
echo "Pretrain PID: $!"

# Monitor with:
#   tail -f pretrain_log.txt
#   ls -lh "/home/omkar/CROP MAPPING/checkpoints/pretrain/"

# ────────────────────────────────────────────────────────────────────────
# STEP 3 — Finetune (~2-3 hours; runs after pretrain finishes)
#     152 train crops, batch=4 → 38 batches/epoch × 100 epochs
# ────────────────────────────────────────────────────────────────────────
# nohup bash -c 'CUDA_VISIBLE_DEVICES=0 python3 finetune.py \
#   --pretrain_pth "/home/omkar/CROP MAPPING/checkpoints/pretrain/checkpoint_99.utae.tar"' \
#   > finetune_log.txt 2>&1 &

# ────────────────────────────────────────────────────────────────────────
# STEP 4 — Evaluate on 7632 test crops
# ────────────────────────────────────────────────────────────────────────
# CUDA_VISIBLE_DEVICES=0 python3 evaluate.py \
#   --ckpt "/home/omkar/CROP MAPPING/checkpoints/finetune/model_best.tar"
