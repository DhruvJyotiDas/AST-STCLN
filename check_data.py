"""Sanity check: AST-STCLN data pipeline + paper-protocol splits."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import torch
from torch.utils.data import DataLoader

import config as C
from dataset import (
    PASTISCropDataset, build_crop_index, build_finetune_split,
    get_meta, collate_fn,
)


def main():
    print("=" * 60)
    print(" AST-STCLN PASTIS sanity check (paper protocol)")
    print("=" * 60 + "\n")

    # ── Metadata + dates ──────────────────────────────────────────────────
    meta = get_meta()
    print(f"Total patches in metadata: {len(meta)}")
    sample_pid = list(meta.keys())[0]
    print(f"Sample patch {sample_pid}:")
    print(f"  fold:   {meta[sample_pid]['fold']}")
    print(f"  dates:  {meta[sample_pid]['dates'][:5]} ... {meta[sample_pid]['dates'][-3:]}")
    print(f"  T:      {len(meta[sample_pid]['dates'])}")

    folds = {}
    for v in meta.values():
        folds.setdefault(v["fold"], 0)
        folds[v["fold"]] += 1
    print(f"\nFold distribution:")
    for f in sorted(folds):
        print(f"  Fold {f}: {folds[f]} patches  →  {folds[f] * C.CROPS_PER_PATCH} crops")

    # ── Pretrain crop pool ────────────────────────────────────────────────
    pre_crops = build_crop_index(folds=C.PRETRAIN_FOLD)
    print(f"\nPretrain crop pool (fold {C.PRETRAIN_FOLD}): {len(pre_crops)} crops")
    assert len(pre_crops) == folds[C.PRETRAIN_FOLD[0]] * C.CROPS_PER_PATCH, \
        f"Expected {folds[C.PRETRAIN_FOLD[0]] * C.CROPS_PER_PATCH} crops, got {len(pre_crops)}"
    print(f"  expected: 496 × 16 = 7936  ✓")

    # ── Finetune split (152 / 152 / rest) ─────────────────────────────────
    train, val, test = build_finetune_split()
    print(f"\nFinetune split (seed={C.SPLIT_SEED}):")
    print(f"  train: {len(train)}  (paper: 152)")
    print(f"  val:   {len(val)}    (paper: 152)")
    print(f"  test:  {len(test)}  (remaining ~7632)")
    assert len(train) + len(val) + len(test) == len(pre_crops)
    assert len(set(train) & set(val)) == 0
    assert len(set(train) & set(test)) == 0
    assert len(set(val)   & set(test)) == 0
    print("  splits disjoint  ✓")

    # ── Sample one crop ───────────────────────────────────────────────────
    print("\nLoading sample crop from train split...")
    ds = PASTISCropDataset(train[:1])
    (x, d), y = ds[0]
    print(f"  pid, ci, cj:   {train[0]}")
    print(f"  x shape:       {tuple(x.shape)}  dtype={x.dtype}  range=[{x.min():.2f}, {x.max():.2f}]")
    print(f"  dates:         {d[:5].tolist()} ... {d[-3:].tolist()}")
    print(f"  y shape:       {tuple(y.shape)}  classes={sorted(y.unique().tolist())}")

    # ── DataLoader test ───────────────────────────────────────────────────
    print("\nDataLoader (batch_size=4)...")
    ds_full = PASTISCropDataset(train)
    dl = DataLoader(ds_full, batch_size=4, shuffle=False,
                    num_workers=0, collate_fn=collate_fn)
    (xb, db), yb = next(iter(dl))
    print(f"  batch x:      {tuple(xb.shape)}")
    print(f"  batch dates:  {tuple(db.shape)}")
    print(f"  batch y:      {tuple(yb.shape)}")

    print("\n" + "=" * 60)
    print(" ✓ All checks passed. Ready to train.")
    print("=" * 60)


if __name__ == "__main__":
    main()
