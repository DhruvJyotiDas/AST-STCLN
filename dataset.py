"""
PASTIS dataset loader for AST-STCLN — STCLN paper protocol.

Each dataset item is ONE 32×32 crop (not a whole 128×128 patch).

Workflow:
  1. build_crop_index(folds=[5])      → 7936 (pid, ci, cj) crop indices
  2. build_finetune_split(seed=42)    → 152 train, 152 val, 7632 test crops
  3. PASTISCropDataset(crop_list)     → __getitem__ returns one 32×32 crop
"""
import json
from datetime import datetime
import numpy as np
import torch
from torch.utils.data import Dataset

import config as C

REF_DATE = datetime(*map(int, C.REF_DATE_STR.split("-")))


# ───────────────────────────────────────────────────────────────────────────
# Metadata + normalisation loaders (cached at module level)
# ───────────────────────────────────────────────────────────────────────────
def _date_to_days(date_int):
    s = str(int(date_int))
    y, m, d = int(s[:4]), int(s[4:6]), int(s[6:8])
    return (datetime(y, m, d) - REF_DATE).days


def _load_meta():
    raw = json.load(open(C.META_PATH))
    info = {}
    for feat in raw["features"]:
        p    = feat["properties"]
        pid  = int(p.get("ID_PATCH", p.get("id_patch", -1)))
        fold = int(p.get("Fold",     p.get("fold",     0)))
        dates_dict = p.get("dates-S2", {})
        sorted_dates = sorted(dates_dict.items(), key=lambda x: int(x[0]))
        days = [_date_to_days(v) for _, v in sorted_dates]
        info[pid] = {"fold": fold, "dates": days}
    return info


def _load_norm():
    raw = json.load(open(C.NORM_PATH))
    if "mean" in raw:
        return (np.array(raw["mean"], dtype=np.float32),
                np.array(raw["std"],  dtype=np.float32))
    fold_keys = [k for k in raw if k.startswith("Fold_")]
    means = np.array([raw[k]["mean"] for k in fold_keys], dtype=np.float32)
    stds  = np.array([raw[k]["std"]  for k in fold_keys], dtype=np.float32)
    return means.mean(axis=0), stds.mean(axis=0)


_META = None
_NORM = None

def get_meta():
    global _META
    if _META is None:
        _META = _load_meta()
    return _META

def get_norm():
    global _NORM
    if _NORM is None:
        _NORM = _load_norm()
    return _NORM


# ───────────────────────────────────────────────────────────────────────────
# Crop index builders (paper protocol)
# ───────────────────────────────────────────────────────────────────────────
def build_crop_index(folds):
    """
    Build full crop index for given folds.
      Each patch is split into CROPS_PER_PATCH=16 sub-crops.
      Returns sorted list of (pid, ci, cj) tuples.
      Fold 5 → 496 patches × 16 = 7936 crops.
    """
    meta = get_meta()
    crops = []
    for pid in sorted(meta.keys()):
        if meta[pid]["fold"] in folds:
            for ci in range(C.CROPS_PER_DIM):
                for cj in range(C.CROPS_PER_DIM):
                    crops.append((pid, ci, cj))
    return crops


def build_finetune_split(seed=None, n_train=None, n_val=None):
    """
    Deterministic crop-level split of fold 5 (per STCLN paper):
      train = 152 crops  ·  val = 152 crops  ·  test = 7632 crops
    """
    seed    = C.SPLIT_SEED       if seed    is None else seed
    n_train = C.NUM_TRAIN_CROPS  if n_train is None else n_train
    n_val   = C.NUM_VAL_CROPS    if n_val   is None else n_val

    all_crops = build_crop_index(folds=C.PRETRAIN_FOLD)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(all_crops))

    train = [all_crops[i] for i in perm[:n_train]]
    val   = [all_crops[i] for i in perm[n_train : n_train + n_val]]
    test  = [all_crops[i] for i in perm[n_train + n_val :]]
    return train, val, test


# ───────────────────────────────────────────────────────────────────────────
# Crop-level Dataset
# ───────────────────────────────────────────────────────────────────────────
class PASTISCropDataset(Dataset):
    """Returns ONE 32×32 crop per __getitem__."""

    def __init__(self, crop_list):
        self.crops = crop_list
        self.meta = get_meta()
        self.norm_mean, self.norm_std = get_norm()

    def __len__(self):
        return len(self.crops)

    def __getitem__(self, idx):
        pid, ci, cj = self.crops[idx]
        h = ci * C.CROP_SIZE
        w = cj * C.CROP_SIZE

        # Load + normalise full patch, then crop
        s2_full = np.load(C.DATA_S2_DIR / f"S2_{pid}.npy").astype(np.float32)
        s2_full = (s2_full - self.norm_mean[None, :, None, None]) \
                  / (self.norm_std[None, :, None, None] + 1e-8)
        s2_crop = s2_full[:, :, h:h + C.CROP_SIZE, w:w + C.CROP_SIZE]   # (T,10,32,32)

        # Real dates
        T = s2_crop.shape[0]
        dates_list = self.meta[pid]["dates"][:T]
        dates = torch.tensor(dates_list, dtype=torch.float32)
        if dates.shape[0] < T:
            dates = torch.cat([dates, torch.zeros(T - dates.shape[0])])

        # Semantic target crop (TARGET file: 3×128×128, channel 0 = semantic)
        target = np.load(C.ANNOT_DIR / f"TARGET_{pid}.npy")
        sem_crop = target[0, h:h + C.CROP_SIZE, w:w + C.CROP_SIZE].astype(np.int64)

        return (torch.from_numpy(s2_crop), dates), torch.from_numpy(sem_crop)


# ───────────────────────────────────────────────────────────────────────────
# Collate (handles variable T via padding)
# ───────────────────────────────────────────────────────────────────────────
def collate_fn(batch):
    xs, dates_list, targets = [], [], []
    for (x, d), y in batch:
        xs.append(x)
        dates_list.append(d)
        targets.append(y)

    max_T = max(x.shape[0] for x in xs)

    def pad_T(t):
        pad = torch.zeros(max_T - t.shape[0], *t.shape[1:], dtype=t.dtype)
        return torch.cat([t, pad], dim=0)

    xs_pad    = torch.stack([pad_T(x) for x in xs])
    dates_pad = torch.stack([
        torch.cat([d, torch.zeros(max_T - d.shape[0])]) for d in dates_list
    ])
    targets   = torch.stack(targets)
    return (xs_pad, dates_pad), targets
