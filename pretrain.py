"""
AST-STCLN pretraining — STCLN paper protocol.

Dataset: 7936 32×32 crops from PASTIS fold-5 (496 patches × 16)
Task: NDVI-aware spatiotemporal masking + MSE reconstruction (no labels)
"""
import os
import time
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
from torch.cuda.amp import autocast, GradScaler
from torch.nn.parallel import DistributedDataParallel as DDP

import config as C
from dataset import PASTISCropDataset, build_crop_index, collate_fn
from model import UTAE_ASPP, UTAEPrediction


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
    rank, world, local_rank, device = setup_distributed()

    # ── Build full fold-5 crop pool (7936 crops) ─────────────────────────
    all_crops = build_crop_index(folds=C.PRETRAIN_FOLD)
    dataset   = PASTISCropDataset(all_crops)

    if world > 1:
        sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True)
    else:
        sampler = None

    train_dl = DataLoader(
        dataset,
        batch_size      = C.PRE_BATCH,
        sampler         = sampler,
        shuffle         = (sampler is None),
        num_workers     = 2,
        pin_memory      = True,
        persistent_workers = True,
        collate_fn      = collate_fn,
        drop_last       = True,
    )

    # ── Model ─────────────────────────────────────────────────────────────
    encoder = UTAE_ASPP(
        n_channels = C.N_CHANNELS,
        d_model    = C.D_MODEL,
        n_heads    = C.N_HEADS,
        T_pad      = C.T_PAD,
        windows    = C.TSE_WINDOWS,
        shifts     = C.TSE_SHIFTS,
    )
    network = UTAEPrediction(
        encoder,
        n_channels = C.N_CHANNELS,
        d_model    = C.D_MODEL,
        mask_ratio = C.MASK_RATIO,
    ).to(device)

    if world > 1:
        network = DDP(network, device_ids=[local_rank])

    optimizer = torch.optim.Adam(network.parameters(), lr=C.PRE_LR, betas=(0.9, 0.95))
    scaler    = GradScaler()

    if rank == 0:
        n_params = sum(p.numel() for p in network.parameters() if p.requires_grad)
        print(f"[PRETRAIN] crops={len(dataset)}  batches/epoch={len(train_dl)}  "
              f"world={world}  batch={C.PRE_BATCH}  params={n_params/1e6:.2f}M",
              flush=True)

    # ── Training loop ─────────────────────────────────────────────────────
    os.makedirs(C.CKPT_DIR_PRE, exist_ok=True)

    for epoch in range(C.PRE_EPOCHS):
        if sampler is not None:
            sampler.set_epoch(epoch)

        network.train()
        ep_start = time.time()
        ep_loss = 0.0
        n_steps = 0

        for it, ((xc, dates), _) in enumerate(train_dl):
            xc    = xc.to(device, non_blocking=True)        # (B, T, 10, 32, 32)
            dates = dates.to(device, non_blocking=True)     # (B, T)

            optimizer.zero_grad(set_to_none=True)

            with autocast():
                recon, recon2, target, mask = network(xc, dates)
                invmask = (1.0 - mask)
                denom   = invmask.sum() + 1e-8
                L_main  = ((recon  - target) ** 2 * invmask).sum() / denom
                L_deep  = ((recon2 - target) ** 2 * invmask).sum() / denom
                loss    = L_main + L_deep

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(network.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

            ep_loss += loss.item()
            n_steps += 1

            if rank == 0 and it % 50 == 0:
                el = time.time() - ep_start
                print(f"  ep {epoch:3d}  it {it:4d}/{len(train_dl)}  "
                      f"loss={loss.item():.4f}  t={el:.0f}s", flush=True)

        if rank == 0:
            ep_time = (time.time() - ep_start) / 60
            print(f"[ep {epoch:3d} DONE] mean_loss={ep_loss/n_steps:.4f}  "
                  f"elapsed={ep_time:.1f}min", flush=True)

            # Save checkpoints
            net_to_save = network.module if world > 1 else network

            if epoch == 0 or (epoch + 1) % 20 == 0 or epoch == C.PRE_EPOCHS - 1:
                ckpt = C.CKPT_DIR_PRE / f"checkpoint_{epoch}.tar"
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": net_to_save.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                }, ckpt)
                ckpt_enc = C.CKPT_DIR_PRE / f"checkpoint_{epoch}.utae.tar"
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": net_to_save.utae.state_dict(),
                }, ckpt_enc)
                print(f"[saved] checkpoint_{epoch}.tar + .utae.tar", flush=True)

    cleanup_distributed()


if __name__ == "__main__":
    main()
