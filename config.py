"""AST-STCLN configuration — STCLN paper protocol (crop-level splits)."""
from pathlib import Path

# ─── Paths ──────────────────────────────────────────────────────────────────
PASTIS_ROOT   = Path("/home/omkar/CROP MAPPING/PASTIS")
DATA_S2_DIR   = PASTIS_ROOT / "DATA_S2"
ANNOT_DIR     = PASTIS_ROOT / "ANNOTATIONS"
META_PATH     = PASTIS_ROOT / "metadata.geojson"
NORM_PATH     = PASTIS_ROOT / "NORM_S2_patch.json"

CKPT_DIR_PRE  = Path("/home/omkar/CROP MAPPING/checkpoints/pretrain")
CKPT_DIR_FT   = Path("/home/omkar/CROP MAPPING/checkpoints/finetune")

# ─── Model dimensions ───────────────────────────────────────────────────────
N_CHANNELS    = 10
D_MODEL       = 256
N_HEADS       = 8
N_CLASSES     = 20
T_PAD         = 48               # LCM of window sizes {4, 8, 16}

# Temporal Swin window schedule
TSE_WINDOWS   = [4, 8, 16]
TSE_SHIFTS    = [0, 4, 0]

# ─── Crop generation (paper protocol) ───────────────────────────────────────
# Each 128×128 patch → 4×4 = 16 crops of 32×32
PATCH_SIZE    = 128
CROP_SIZE     = 32
CROPS_PER_DIM = PATCH_SIZE // CROP_SIZE      # 4
CROPS_PER_PATCH = CROPS_PER_DIM ** 2         # 16

# ─── Fold-5 splits (per STCLN paper, 2% labels) ─────────────────────────────
# Fold 5 has 496 patches → 7936 crops total
# Train: 152 crops · Val: 152 crops · Test: remaining 7632 crops (~2% labelled)
PRETRAIN_FOLD     = [5]
NUM_TRAIN_CROPS   = 152
NUM_VAL_CROPS     = 152
SPLIT_SEED        = 42           # fixed seed → reproducible 152/152/7632 split

# ─── Pretrain hyperparameters ───────────────────────────────────────────────
PRE_EPOCHS    = 100
PRE_BATCH     = 4                # N = B×H×W = 4×32×32 = 4096 temporal seqs — safe on A16
                                 # (B=16 was OOM: N=16384, QKV hits ~1.2 GB in fp16)
PRE_LR        = 1e-4
MASK_RATIO    = 0.4

# ─── Finetune hyperparameters ───────────────────────────────────────────────
FT_EPOCHS     = 100
FT_BATCH      = 2                # conservative for A16; 152/2 = 76 batches/epoch
FT_LR         = 1e-4

# Reference date for real day-of-year encoding
REF_DATE_STR  = "2018-09-01"
