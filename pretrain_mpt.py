# ==============================================================================
#     Self-supervised Masked-Event Pre-Training (ME-MPT) w/ balanced masking
# ==============================================================================

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np, pandas as pd
from torch.utils.data import DataLoader
from pathlib import Path

# === Hyper-parameters =========================================================
MASK_P      = 0.30      # fraction of tokens to mask
PT_EPOCHS   = 50
PT_BATCH    = 256
PT_LR       = 5e-4
PT_OUTFILE  = "mpt_encoder.pt"

# head weights
LAMBDA_F    = 5.0       # flux MSE
LAMBDA_B    = 3.0       # band CE
LAMBDA_DT   = 5.0       # Δt MSE (boosted)

# === Build DataLoader =========================================================
out_dir       = Path(CFG.output_dir)
train_df_full = pd.read_csv(out_dir/"manifest_train.csv")
ds_pt         = PhotoEventDataset(train_df_full, horizon=100)
mean, std     = load_stats(out_dir/CFG.stats_file)
ld_pt         = DataLoader(
    ds_pt, batch_size=PT_BATCH, shuffle=True,
    collate_fn=build_collate(mean, std),
    num_workers=CFG.num_workers, pin_memory=True
)

# === Balanced per-band masking helper =========================================
def mask_batch(x, pad_mask):
    """
    Rather than random k tokens, this will attempt to mask
    k_g/k_r/k_i = (1/3,1/3,1/3) fractions of the k=MASK_P*valid slots.
    """
    masked = torch.zeros_like(pad_mask)
    B, L, _ = x.shape
    for b in range(B):
        valid = (~pad_mask[b]).nonzero(as_tuple=True)[0]
        k = max(int(len(valid)*MASK_P), 3)  # at least 3 so we can split
        # compute how many per band
        num_each = k // 3
        extras   = k - 3*num_each

        bands    = x[b, :, 4:7].argmax(-1)  # 0=g,1=r,2=i
        idxs     = []
        for band in [0,1,2]:
            valid_b = valid[bands[valid]==band]
            if len(valid_b)>0:
                take = min(len(valid_b), num_each)
                perm = torch.randperm(len(valid_b))[:take]
                idxs.append(valid_b[perm])
        # distribute extras randomly among all valid
        if extras>0:
            remaining = torch.cat(idxs)
            pool = valid[~torch.isin(valid, remaining)]
            if len(pool)>0:
                perm = torch.randperm(len(pool))[:extras]
                idxs.append(pool[perm])

        idx = torch.cat(idxs)
        x[b, idx, 2:7] = 0.0       # zero-out [logf,logf_err, one-hot band]
        masked[b, idx] = True

    return masked

# === MPT heads ================================================================
class MPTModel(torch.nn.Module):
    def __init__(self, base_enc):
        super().__init__()
        self.encoder    = base_enc.encoder
        d              = base_enc.in_proj.out_features
        self.head_flux = torch.nn.Linear(d, 1)
        self.head_band = torch.nn.Linear(d, 3)
        self.head_dt   = torch.nn.Linear(d, 1)
    def forward(self, z):
        return (
            self.head_flux(z),    # (B, L, 1)
            self.head_band(z),    # (B, L, 3)
            self.head_dt(z)       # (B, L, 1)
        )

# === Instantiate everything =================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
enc    = BaselineCLS(
             d_model=CFG.d_model, n_heads=CFG.n_heads,
             n_layers=CFG.n_layers, dropout=CFG.dropout,
             max_len=CFG.max_len, num_classes=NUM_CLASSES
         ).to(device)
mpt    = MPTModel(enc).to(device)

opt = AdamW([
    {'params': enc.encoder.parameters(),                'lr': PT_LR * 0.5},
    {'params': list(mpt.head_flux.parameters())
               + list(mpt.head_band.parameters())
               + list(mpt.head_dt.parameters()),        'lr': PT_LR},
], weight_decay=1e-2)
sched = CosineAnnealingLR(opt, T_max=PT_EPOCHS)

flux_losses, band_losses, dt_losses, total_losses = [], [], [], []

# === Pre-training loop ========================================================
for ep in range(1, PT_EPOCHS+1):
    mpt.train()
    ep_f = ep_b = ep_d = ep_t = 0.0

    for x_mask, _, pad_mask in ld_pt:
        x_mask, pad_mask = x_mask.to(device), pad_mask.to(device)
        x_orig           = x_mask.clone()

        # 1) balanced per-band mask
        masked_tok = mask_batch(x_mask, pad_mask)

        # 2) build Transformer inputs
        emb   = enc.in_proj(x_mask)
        te    = F.dropout(enc.time2vec(x_mask[...,0]), p=CFG.p_dropout)
        h_in  = emb + te
        B     = h_in.size(0)
        tok   = enc.cls_tok.expand(B,1,-1)
        h     = torch.cat([tok, h_in], dim=1)
        pad   = torch.cat([pad_mask.new_zeros((B,1)), pad_mask],1)

        # 3) encode & strip CLS
        z_full   = enc.encoder(h, src_key_padding_mask=pad)
        h_masked = z_full[:,1:]

        # 4) predict
        f_hat, b_hat, dt_hat = mpt(h_masked)
        mf = masked_tok.view(-1)

        # —— flux MSE —— 
        true_f = x_orig[...,2].view(-1)
        loss_f = F.mse_loss(f_hat.view(-1)[mf], true_f[mf])

        # —— band CE —— 
        true_b = x_orig[...,4:7].argmax(-1).view(-1)
        loss_b = F.cross_entropy(b_hat.view(-1,3)[mf], true_b[mf])

        # —— time MSE —— 
        dt_gt      = torch.roll(x_orig[...,1], -1, dims=1)
        dt_gt[:,-1] = 0.
        dt_gt      = dt_gt.view(-1)
        loss_dt    = F.mse_loss(dt_hat[...,0].view(-1)[mf], dt_gt[mf])

        # combined
        loss = LAMBDA_F*loss_f + LAMBDA_B*loss_b + LAMBDA_DT*loss_dt

        opt.zero_grad()
        loss.backward()
        opt.step()

        ep_f += loss_f.item()
        ep_b += loss_b.item()
        ep_d += loss_dt.item()
        ep_t += loss.item()

    # scheduler & log
    sched.step()
    n_batches = len(ld_pt)
    flux_losses.append(ep_f/n_batches)
    band_losses.append(ep_b/n_batches)
    dt_losses.append(ep_d/n_batches)
    total_losses.append(ep_t/n_batches)

    print(f"Ep{ep:02d} | flux {flux_losses[-1]:.4f} "
          f"| band {band_losses[-1]:.4f} | dt {dt_losses[-1]:.4f} "
          f"| total {total_losses[-1]:.4f}")

# === Save encoder ============================================================
torch.save(enc.state_dict(), PT_OUTFILE)
print("✅ Saved pretrained encoder to", PT_OUTFILE)
