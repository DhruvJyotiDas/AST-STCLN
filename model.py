"""
AST-STCLN model.

  Atrous Spatial Encoder (ASE):     atrous d=1,2,4 stem + 4-branch ASPP + SE-block
  Temporal Swin Encoder (TSE):      hierarchical windows W={4,8,16} + real-date PE
  STA module:                       unchanged from base STCLN
  Dual decoder + Gated refinement:  semantic + boundary heads + gating
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C


# ───────────────────────────────────────────────────────────────────────────
# Positional encoder (sinusoidal — accepts real day-of-year values)
# ───────────────────────────────────────────────────────────────────────────
class PositionalEncoder(nn.Module):
    def __init__(self, d, T=1000, repeat=None):
        super().__init__()
        self.d = d
        self.T = T
        self.repeat = repeat
        denom = torch.pow(T, 2.0 * (torch.arange(d) // 2) / d).float()
        self.register_buffer("denom", denom)

    def forward(self, batch_positions):
        # batch_positions: (..., T) float
        st = batch_positions.unsqueeze(-1) / self.denom
        st = torch.stack([torch.sin(st[..., 0::2]), torch.cos(st[..., 1::2])], dim=-1).flatten(-2)
        if self.repeat is not None:
            st = st.repeat(*([1] * (st.dim() - 1)), self.repeat)
        return st


# ───────────────────────────────────────────────────────────────────────────
# Squeeze-Excitation block (channel attention)
# ───────────────────────────────────────────────────────────────────────────
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        s = self.pool(x).view(b, c)
        s = self.fc(s).view(b, c, 1, 1)
        return x * s


# ───────────────────────────────────────────────────────────────────────────
# 4-branch ASPP — multi-scale context at full resolution
# ───────────────────────────────────────────────────────────────────────────
class ASPP(nn.Module):
    def __init__(self, in_ch=128, out_ch=256):
        super().__init__()
        bch = out_ch // 4
        self.b1 = nn.Conv2d(in_ch, bch, 1)
        self.b2 = nn.Conv2d(in_ch, bch, 3, dilation=4, padding=4)
        self.b3 = nn.Conv2d(in_ch, bch, 3, dilation=8, padding=8)
        self.b4_pool = nn.AdaptiveAvgPool2d(1)
        self.b4_conv = nn.Conv2d(in_ch, bch, 1)
        self.project = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
        )

    def forward(self, x):
        h, w = x.shape[-2:]
        b1 = self.b1(x)
        b2 = self.b2(x)
        b3 = self.b3(x)
        b4 = F.interpolate(self.b4_conv(self.b4_pool(x)), size=(h, w),
                           mode="bilinear", align_corners=False)
        return self.project(torch.cat([b1, b2, b3, b4], dim=1))


# ───────────────────────────────────────────────────────────────────────────
# Atrous Spatial Encoder — replaces STCLN's 2× DoubleConv
# ───────────────────────────────────────────────────────────────────────────
class AtrousSpatialEncoder(nn.Module):
    def __init__(self, in_ch=10, out_ch=256):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch,  32, 3, dilation=1, padding=1), nn.BatchNorm2d(32),  nn.ReLU(inplace=True),
            nn.Conv2d(32,     64, 3, dilation=2, padding=2), nn.BatchNorm2d(64),  nn.ReLU(inplace=True),
            nn.Conv2d(64,    128, 3, dilation=4, padding=4), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
        )
        self.aspp = ASPP(in_ch=128, out_ch=out_ch)
        self.se   = SEBlock(out_ch, reduction=16)

    def forward(self, x):
        x = self.stem(x)
        x = self.aspp(x)
        x = self.se(x)
        return x


# ───────────────────────────────────────────────────────────────────────────
# Temporal windowed self-attention (1D along T)
# ───────────────────────────────────────────────────────────────────────────
class TemporalWindowAttention(nn.Module):
    def __init__(self, d_model, n_heads, window_size, dropout=0.0):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.window_size = window_size
        self.d_head = d_model // n_heads
        self.scale = self.d_head ** -0.5

        self.qkv  = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

        # learnable 1D relative position bias within window
        self.rel_pos_bias = nn.Parameter(torch.zeros(2 * window_size - 1, n_heads))
        nn.init.trunc_normal_(self.rel_pos_bias, std=0.02)

        coords = torch.arange(window_size)
        rel = coords[:, None] - coords[None, :]      # (W, W) range [-(W-1), W-1]
        rel += window_size - 1                        # shift to [0, 2W-2]
        self.register_buffer("rel_index", rel)

    def forward(self, x):
        # x: (B, n_windows, W, D)
        B, nW, W, D = x.shape
        x = x.reshape(B * nW, W, D)

        qkv = self.qkv(x).reshape(B * nW, W, 3, self.n_heads, self.d_head)
        qkv = qkv.permute(2, 0, 3, 1, 4)             # (3, B*nW, heads, W, dh)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale     # (B*nW, heads, W, W)
        rel_b = self.rel_pos_bias[self.rel_index.reshape(-1)] \
                  .reshape(W, W, self.n_heads).permute(2, 0, 1)
        attn = attn + rel_b.unsqueeze(0)
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B * nW, W, D)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x.reshape(B, nW, W, D)


# ───────────────────────────────────────────────────────────────────────────
# Single Temporal Swin block: WindowAttn + FFN, optionally with cyclic shift
# ───────────────────────────────────────────────────────────────────────────
class TemporalSwinBlock(nn.Module):
    def __init__(self, d_model, n_heads, window_size, shift=0, ffn_ratio=4, dropout=0.0):
        super().__init__()
        self.window_size = window_size
        self.shift = shift

        self.norm1 = nn.LayerNorm(d_model)
        self.attn  = TemporalWindowAttention(d_model, n_heads, window_size, dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ffn_ratio, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        B, T_pad, D = x.shape
        residual = x

        x = self.norm1(x)
        if self.shift > 0:
            x = torch.roll(x, shifts=-self.shift, dims=1)

        n_win = T_pad // self.window_size
        x_win = x.reshape(B, n_win, self.window_size, D)
        x_win = self.attn(x_win)
        x = x_win.reshape(B, T_pad, D)

        if self.shift > 0:
            x = torch.roll(x, shifts=self.shift, dims=1)

        x = residual + x
        x = x + self.ffn(self.norm2(x))
        return x


# ───────────────────────────────────────────────────────────────────────────
# Temporal Swin Encoder — hierarchical W={4,8,16} + real date PE
# ───────────────────────────────────────────────────────────────────────────
class TemporalSwinEncoder(nn.Module):
    def __init__(self, d_model=256, n_heads=8, dropout=0.0, T_pad=48,
                 windows=(4, 8, 16), shifts=(0, 4, 0)):
        super().__init__()
        self.T_pad = T_pad
        self.n_heads = n_heads
        self.d_model = d_model

        # Matches LTAE2d's `in_norm = GroupNorm(n_heads, d_model)`
        self.in_norm = nn.GroupNorm(n_heads, d_model)

        # Real-date positional encoder (per-head dim, then tiled)
        self.position_enc = PositionalEncoder(
            d=d_model // n_heads, T=1000, repeat=n_heads
        )

        assert len(windows) == len(shifts)
        self.blocks = nn.ModuleList([
            TemporalSwinBlock(d_model, n_heads, window_size=w, shift=s, dropout=dropout)
            for w, s in zip(windows, shifts)
        ])

    def forward(self, x, pos):
        # x: (B*H*W, T, D) — T varies per batch (collate pads to max_T in batch)
        # pos: (B*H*W, T) real days
        B_HW, T, D = x.shape

        x = self.in_norm(x.permute(0, 2, 1)).permute(0, 2, 1)
        x = x + self.position_enc(pos)

        # Dynamic T_pad: smallest multiple of max window size that covers T.
        # Hardcoded T_pad=48 breaks when fold-5 patches have T>48 (e.g. T=61).
        max_w = max(blk.window_size for blk in self.blocks)   # 16
        T_pad = int(math.ceil(T / max_w) * max_w)             # T=61 → 64, T=43 → 48
        if T_pad > T:
            x = F.pad(x, (0, 0, 0, T_pad - T), mode="constant", value=0.0)

        for blk in self.blocks:
            x = blk(x)

        return x[:, :T, :]   # strip padding → always original T length


# ───────────────────────────────────────────────────────────────────────────
# Dual decoder + gated refinement
# ───────────────────────────────────────────────────────────────────────────
class SemanticDecoder(nn.Module):
    def __init__(self, in_ch=256, mid_ch=128, num_classes=20):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, 3, padding=1), nn.BatchNorm2d(mid_ch), nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, mid_ch, 3, padding=1), nn.BatchNorm2d(mid_ch), nn.ReLU(inplace=True),
        )
        self.classifier = nn.Conv2d(mid_ch, num_classes, 1)

    def forward(self, x):
        feat   = self.conv(x)
        logits = self.classifier(feat)
        return feat, logits


class BoundaryDecoder(nn.Module):
    def __init__(self, in_ch=256, mid_ch=64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, 3, padding=1), nn.BatchNorm2d(mid_ch), nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, mid_ch, 3, padding=1), nn.BatchNorm2d(mid_ch), nn.ReLU(inplace=True),
        )
        self.classifier = nn.Conv2d(mid_ch, 1, 1)

    def forward(self, x):
        feat   = self.conv(x)
        logits = self.classifier(feat)
        return feat, logits


class GatedRefinement(nn.Module):
    def __init__(self, sem_ch=128, bnd_ch=64, mid_ch=128, num_classes=20):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv2d(sem_ch + bnd_ch, mid_ch, 3, padding=1),
            nn.BatchNorm2d(mid_ch), nn.ReLU(inplace=True),
        )
        self.classifier = nn.Conv2d(mid_ch, num_classes, 1)

    def forward(self, sem_feat, bnd_feat):
        return self.classifier(self.fuse(torch.cat([sem_feat, bnd_feat], dim=1)))


# ───────────────────────────────────────────────────────────────────────────
# Full encoder (used inside both pretrain and finetune wrappers)
# ───────────────────────────────────────────────────────────────────────────
class UTAE_ASPP(nn.Module):
    def __init__(self, n_channels=10, d_model=256, n_heads=8, T_pad=48,
                 windows=(4, 8, 16), shifts=(0, 4, 0)):
        super().__init__()
        self.d_model = d_model
        self.spatial_encoder  = AtrousSpatialEncoder(in_ch=n_channels, out_ch=d_model)
        self.temporal_encoder = TemporalSwinEncoder(
            d_model=d_model, n_heads=n_heads, T_pad=T_pad,
            windows=windows, shifts=shifts,
        )

    def forward(self, x, pos):
        # x: (B, T, C, H, W), pos: (B, T) real days
        B, T, C, H, W = x.shape

        # Per-timestep spatial encoding
        x_se = x.reshape(B * T, C, H, W)
        x_se = self.spatial_encoder(x_se)              # (B*T, D, H, W)
        x2   = x_se

        # Reshape for temporal encoder: (B*H*W, T, D)
        D = self.d_model
        x_te = x_se.reshape(B, T, D, H, W).permute(0, 3, 4, 1, 2).reshape(B * H * W, T, D)
        pos_exp = pos.unsqueeze(1).expand(B, H * W, T).reshape(B * H * W, T)

        out = self.temporal_encoder(x_te, pos_exp)     # (B*H*W, T, D)
        out = out.reshape(B, H, W, T, D)
        return out, x2


# ───────────────────────────────────────────────────────────────────────────
# Pretrain wrapper: encoder + NDVI-aware masking + reconstruction heads
# ───────────────────────────────────────────────────────────────────────────
class UTAEPrediction(nn.Module):
    def __init__(self, encoder, n_channels=10, d_model=256, mask_ratio=0.4):
        super().__init__()
        self.utae      = encoder
        self.linear    = nn.Linear(d_model, n_channels)   # main reconstruction
        self.midlinear = nn.Linear(d_model, n_channels)   # deep supervision
        self.mask_ratio = mask_ratio
        self.mask_token = nn.Parameter(torch.zeros(1))

    def forward(self, x, pos):
        # x: (B, T, C, H, W), pos: (B, T)
        target = x.clone()
        B, T, C, H, W = x.shape

        with torch.no_grad():
            # NDVI = (band6 - band2) / (band6 + band2)  (NIR vs Red)
            ndvi = (x[:, :, 6] - x[:, :, 2]) / (x[:, :, 6] + x[:, :, 2] + 1e-8)
            ndvi_mean = ndvi.mean(dim=1)                                 # (B, H, W)
            veg_mask  = (ndvi_mean > 0.2).float().unsqueeze(1).expand(B, T, H, W)
            # F.dropout returns ones×scale on kept, zeros on dropped
            rand_mask = (F.dropout(torch.ones(B, T, H, W, device=x.device),
                                   p=self.mask_ratio, training=True) > 0).float()
            mask = (rand_mask + (1.0 - veg_mask)).clamp(max=1.0)         # 1=visible, 0=masked
            mask_4d = mask.unsqueeze(2).expand(B, T, C, H, W)

        x_masked = x * mask_4d + self.mask_token * (1.0 - mask_4d)

        out, x2 = self.utae(x_masked, pos)             # out:(B,H,W,T,D)  x2:(B*T,D,H,W)

        # Main recon: linear on temporal features
        recon = self.linear(out).permute(0, 3, 4, 1, 2)            # (B,T,C,H,W)

        # Deep supervision: midlinear on spatial features
        recon2 = self.midlinear(x2.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        recon2 = recon2.reshape(B, T, C, H, W)

        return recon, recon2, target, mask_4d


# ───────────────────────────────────────────────────────────────────────────
# Finetune wrapper: encoder + STA + dual decoder + gated refinement
# ───────────────────────────────────────────────────────────────────────────
class UTAEClassificationDual(nn.Module):
    def __init__(self, encoder, d_model=256, num_classes=20):
        super().__init__()
        self.utae    = encoder
        self.d_model = d_model

        # STA module — exact same parameters/math as base STCLN
        self.conv1 = nn.Conv2d(d_model, d_model, 1)
        self.conv2 = nn.Conv2d(d_model, d_model, 1)
        self.conv3 = nn.Conv2d(d_model, d_model, 1)
        self.l     = nn.Parameter(torch.zeros(1))

        # New dual decoder
        self.sem_decoder = SemanticDecoder(in_ch=d_model, mid_ch=128, num_classes=num_classes)
        self.bnd_decoder = BoundaryDecoder(in_ch=d_model, mid_ch=64)
        self.gated       = GatedRefinement(sem_ch=128, bnd_ch=64, mid_ch=128, num_classes=num_classes)

    def forward(self, x, pos):
        out, x2 = self.utae(x, pos)                    # out:(B,H,W,T,D)  x2:(B*T,D,H,W)
        B, H, W, T, D = out.shape
        HW = H * W

        # ── STA cross-attention (identical to STCLN) ─────────────────────
        out_q = self.conv1(out.permute(0, 3, 4, 1, 2).reshape(-1, D, H, W))   # (B*T,D,H,W)
        out_q = out_q.reshape(B, -1, HW).permute(0, 2, 1)                      # (B, HW, T*D)

        out_tp, _ = torch.max(out, dim=3)                                       # (B,H,W,D)

        x2_k = self.conv2(x2).reshape(B, -1, HW)                                # (B, T*D, HW)

        attn = torch.bmm(out_q, x2_k) / math.sqrt(D)                            # (B, HW, HW)
        attn = F.softmax(attn, dim=2)

        v = self.conv3(out_tp.permute(0, 3, 1, 2))                              # (B,D,H,W)
        v_flat = v.reshape(B, D, HW).permute(0, 2, 1)                           # (B, HW, D)

        sta = self.l * torch.bmm(attn, v_flat) + v_flat                         # (B, HW, D)
        sta = sta.permute(0, 2, 1).reshape(B, D, H, W)                          # (B, D, H, W)

        # ── Dual decoder + gated refinement ───────────────────────────────
        sem_feat, sem_logits = self.sem_decoder(sta)
        bnd_feat, bnd_logits = self.bnd_decoder(sta)
        refined_logits       = self.gated(sem_feat, bnd_feat)

        return {
            "sem_logits":     sem_logits,
            "bnd_logits":     bnd_logits,
            "refined_logits": refined_logits,
        }


def compute_boundary_target(target):
    """Free boundary GT: morphological gradient via max-pool / min-pool."""
    t = target.float().unsqueeze(1)                                # (B,1,H,W)
    mx = F.max_pool2d(t, 3, stride=1, padding=1)
    mn = -F.max_pool2d(-t, 3, stride=1, padding=1)
    return (mx != mn).float().squeeze(1)                           # (B,H,W)
