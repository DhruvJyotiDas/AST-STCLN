"""
AST-STCLN finetune — STCLN paper protocol.

Train: 152 fold-5 crops · Val: 152 fold-5 crops (deterministic split, seed=42)
Loss : CE(sem) + Lovász(sem) + CE(refined) + Lovász(refined) + 0.5·BCE(bnd)
LR   : OneCycleLR (5% warmup → cosine decay)
"""
import os
import time
import argparse
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
from torch.cuda.amp import autocast, GradScaler
from torch.nn.parallel import DistributedDataParallel as DDP

import config as C
from dataset import PASTISCropDataset, build_finetune_split, collate_fn
from model import UTAE_ASPP, UTAEClassificationDual, compute_boundary_target
from losses import LovaszSoftmaxLoss


def setup_distributed():
    if "RANK" in os.environ:
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        rank       = int(os.environ["RANK"])
        world      = int(os.environ["WORLD_SIZE"])
        torch.cuda.set_device(local_rank)
        return rank, world, local_rank, torch.device(f"cuda:{local_rank}")
    return 0, 1, 0, torch.device("cuda:0")


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrain_pth", type=str, required=True,
                        help="Path to checkpoint_N.utae.tar from pretrain")
    args = parser.parse_args()

    rank, world, local_rank, device = setup_distributed()

    # ── Build crop-level splits (paper protocol) ─────────────────────────
    train_crops, val_crops, _ = build_finetune_split()  # uses C.SPLIT_SEED, 152, 152

    if rank == 0:
        print(f"[FINETUNE] train_crops={len(train_crops)}  val_crops={len(val_crops)}",
              flush=True)

    train_ds = PASTISCropDataset(train_crops)
    val_ds   = PASTISCropDataset(val_crops)

    if world > 1:
        sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=True)
    else:
        sampler = None

    train_dl = DataLoader(
        train_ds, batch_size=C.FT_BATCH, sampler=sampler,
        shuffle=(sampler is None), num_workers=2, pin_memory=True,
        persistent_workers=True, collate_fn=collate_fn, drop_last=True,
    )
    val_dl = DataLoader(
        val_ds, batch_size=C.FT_BATCH, shuffle=False,
        num_workers=2, pin_memory=True, collate_fn=collate_fn,
    )

    # ── Model + pretrained encoder loading ───────────────────────────────
    encoder = UTAE_ASPP(
        n_channels=C.N_CHANNELS, d_model=C.D_MODEL, n_heads=C.N_HEADS,
        T_pad=C.T_PAD, windows=C.TSE_WINDOWS, shifts=C.TSE_SHIFTS,
    )

    if rank == 0:
        print(f"[FINETUNE] loading pretrained encoder: {args.pretrain_pth}", flush=True)
    ckpt = torch.load(args.pretrain_pth, map_location="cpu")
    encoder.load_state_dict(ckpt["model_state_dict"], strict=True)

    network = UTAEClassificationDual(encoder, d_model=C.D_MODEL, num_classes=C.N_CLASSES)
    network = network.to(device)

    if world > 1:
        network = DDP(network, device_ids=[local_rank])

    # ── Losses ────────────────────────────────────────────────────────────
    class_weights = torch.ones(C.N_CLASSES, device=device)
    class_weights[0]              = 0   # background
    class_weights[C.N_CLASSES - 1] = 0  # void / cloud

    ce_loss     = nn.CrossEntropyLoss(weight=class_weights)
    lovasz_loss = LovaszSoftmaxLoss(ignore_index=None)
    bce_loss    = nn.BCEWithLogitsLoss()

    # ── Optimizer + OneCycleLR ───────────────────────────────────────────
    optimizer = torch.optim.Adam(network.parameters(), lr=C.FT_LR, betas=(0.9, 0.95))
    scaler    = GradScaler()
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr            = C.FT_LR,
        epochs            = C.FT_EPOCHS,
        steps_per_epoch   = len(train_dl),
        pct_start         = 0.05,
        div_factor        = 25,
        final_div_factor  = 100,
        anneal_strategy   = "cos",
    )

    if rank == 0:
        n_params = sum(p.numel() for p in network.parameters() if p.requires_grad)
        print(f"[FINETUNE] params={n_params/1e6:.2f}M  steps/epoch={len(train_dl)}  "
              f"total_steps={len(train_dl)*C.FT_EPOCHS}", flush=True)

    # ── Training loop ─────────────────────────────────────────────────────
    os.makedirs(C.CKPT_DIR_FT, exist_ok=True)
    best_val_acc = 0.0

    for epoch in range(C.FT_EPOCHS):
        if sampler is not None:
            sampler.set_epoch(epoch)

        network.train()
        ep_start = time.time()
        ep_loss  = 0.0
        n_steps  = 0

        for it, ((xc, dates), yc) in enumerate(train_dl):
            xc    = xc.to(device, non_blocking=True)
            dates = dates.to(device, non_blocking=True)
            yc    = yc.to(device, non_blocking=True)
            bnd_gt = compute_boundary_target(yc)

            optimizer.zero_grad(set_to_none=True)

            with autocast():
                out = network(xc, dates)

            # Cast to fp32 for loss stability (Lovász cumsum, etc.)
            sem_logits     = out["sem_logits"].float()
            bnd_logits     = out["bnd_logits"].float().squeeze(1)
            refined_logits = out["refined_logits"].float()

            L_sem_ce  = ce_loss(sem_logits, yc)
            L_sem_lov = lovasz_loss(sem_logits, yc)
            L_ref_ce  = ce_loss(refined_logits, yc)
            L_ref_lov = lovasz_loss(refined_logits, yc)
            L_bnd     = 0.5 * bce_loss(bnd_logits, bnd_gt)

            loss = L_sem_ce + L_sem_lov + L_ref_ce + L_ref_lov + L_bnd

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(network.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            ep_loss += loss.item()
            n_steps += 1

            if rank == 0 and it % 5 == 0:
                lr = scheduler.get_last_lr()[0]
                el = time.time() - ep_start
                print(f"  ep {epoch:3d} it {it:3d}/{len(train_dl)}  "
                      f"loss={loss.item():.4f}  lr={lr:.2e}  t={el:.0f}s", flush=True)

        # ── Validation (rank 0 only) ──────────────────────────────────────
        if rank == 0:
            network.eval()
            correct = total = 0
            with torch.no_grad():
                for (xv, dv), yv in val_dl:
                    xv = xv.to(device); dv = dv.to(device); yv = yv.to(device)
                    with autocast():
                        out = network(xv, dv)
                    pred = out["refined_logits"].argmax(dim=1)
                    valid = (yv > 0) & (yv < C.N_CLASSES - 1)
                    correct += ((pred == yv) & valid).sum().item()
                    total   += valid.sum().item()

            val_acc = correct / max(total, 1)
            ep_time = (time.time() - ep_start) / 60
            print(f"[ep {epoch:3d} DONE] loss={ep_loss/n_steps:.4f}  "
                  f"val_acc={val_acc:.4f}  elapsed={ep_time:.1f}min", flush=True)

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                net_to_save = network.module if world > 1 else network
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": net_to_save.state_dict(),
                    "val_acc": val_acc,
                }, C.CKPT_DIR_FT / "model_best.tar")
                print(f"[saved best] val_acc={val_acc:.4f}", flush=True)

    cleanup_distributed()


if __name__ == "__main__":
    main()
