"""
AST-STCLN evaluation — STCLN paper protocol.

Evaluates on the 7632 test crops from fold 5 (the unlabelled-during-finetune set).
Metrics: mIoU (classes 1-18), OA, mF1, Cohen Kappa.
"""
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast
from sklearn.metrics import confusion_matrix, cohen_kappa_score

import config as C
from dataset import PASTISCropDataset, build_finetune_split, collate_fn
from model import UTAE_ASPP, UTAEClassificationDual


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True, help="Path to model_best.tar")
    parser.add_argument("--batch_size", type=int, default=8)
    args = parser.parse_args()

    device = torch.device("cuda:0")

    # ── Test split (7632 crops) ──────────────────────────────────────────
    _, _, test_crops = build_finetune_split()
    print(f"[EVAL] test crops: {len(test_crops)}", flush=True)

    test_ds = PASTISCropDataset(test_crops)
    test_dl = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=2, pin_memory=True, collate_fn=collate_fn,
    )

    # ── Model ─────────────────────────────────────────────────────────────
    encoder = UTAE_ASPP(
        n_channels=C.N_CHANNELS, d_model=C.D_MODEL, n_heads=C.N_HEADS,
        T_pad=C.T_PAD, windows=C.TSE_WINDOWS, shifts=C.TSE_SHIFTS,
    )
    model = UTAEClassificationDual(encoder, d_model=C.D_MODEL, num_classes=C.N_CLASSES).to(device)

    ckpt = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"[EVAL] loaded checkpoint from epoch {ckpt.get('epoch', '?')}, "
          f"val_acc={ckpt.get('val_acc', '?')}", flush=True)

    # ── Inference ─────────────────────────────────────────────────────────
    all_preds, all_labels = [], []
    with torch.no_grad():
        for i, ((x, dates), y) in enumerate(test_dl):
            x     = x.to(device, non_blocking=True)
            dates = dates.to(device, non_blocking=True)
            y     = y.to(device, non_blocking=True)

            with autocast():
                out = model(x, dates)
            pred = out["refined_logits"].argmax(dim=1)

            all_preds.append(pred.cpu().numpy().flatten())
            all_labels.append(y.cpu().numpy().flatten())

            if i % 50 == 0:
                print(f"  eval {i}/{len(test_dl)}", flush=True)

    all_preds  = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)

    # ── Metrics ───────────────────────────────────────────────────────────
    valid = (all_labels > 0) & (all_labels < C.N_CLASSES - 1)
    pv = all_preds[valid]
    lv = all_labels[valid]

    class_ids = list(range(1, C.N_CLASSES - 1))      # 1..18
    cm = confusion_matrix(lv, pv, labels=class_ids)

    diag = np.diag(cm).astype(np.float64)
    sum0 = cm.sum(0).astype(np.float64)
    sum1 = cm.sum(1).astype(np.float64)

    iou = diag / (sum0 + sum1 - diag + 1e-8)
    f1  = (2 * diag) / (sum0 + sum1 + 1e-8)
    miou = iou.mean()
    mf1  = f1.mean()
    oa   = (pv == lv).mean()
    kappa = cohen_kappa_score(lv, pv)

    print("\n" + "=" * 50)
    print(" AST-STCLN evaluation on PASTIS fold-5 test split")
    print("=" * 50)
    print(f"  mIoU  : {miou:.4f}")
    print(f"  OA    : {oa:.4f}")
    print(f"  mF1   : {mf1:.4f}")
    print(f"  Kappa : {kappa:.4f}")
    print("\nPer-class IoU:")
    for c, v in zip(class_ids, iou):
        print(f"  class {c:2d}:  {v:.4f}")


if __name__ == "__main__":
    main()
