

# ===============================================================
# Imports & global knobs -------------------------------------
# ===============================================================
import os, math, time
import numpy as np, pandas as pd, torch
import torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt, seaborn as sns

from pathlib import Path
from types   import SimpleNamespace
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.nn.utils.rnn import pad_sequence
from tqdm.auto import tqdm

from sklearn.preprocessing    import label_binarize
from sklearn.metrics          import (
    average_precision_score, roc_auc_score,
    precision_score, recall_score, f1_score, fbeta_score,
    top_k_accuracy_score, roc_curve,
    precision_recall_curve, confusion_matrix,
    classification_report
)
from sklearn.metrics import auc
from matplotlib.ticker        import AutoMinorLocator
from matplotlib               import cm as _cm
from collections import Counter

from datetime import datetime
from pathlib import Path
import random


# -------- configuration  -----------------------------------------
CFG = SimpleNamespace(
    # data --------------------------------------------------------
    output_dir     = '/work/hdd/bcrv/ffontinelenunes/data/AppleCider/photo_events',
    stats_file     = 'feature_stats_day100.npz',
    horizon_days   = 100.0,
    batch_size     = 256, #64,
    sampler_balance= True,
    num_workers    = 8,
    # model -------------------------------------------------------
    d_model        = 128,
    n_heads        = 8,#4,
    n_layers       = 4,#2,
    dropout        = 0.3,#0.40,
    max_len        = 257,#300,#256,#128,#128,
    # optimiser ---------------------------------------------------
    lr             = 5e-6,
    weight_decay   = 1e-2,
    # loss & imbalance -------------------------------------------
    focal_gamma    = 2.0,
    # augmentation -----------------------------------------------
    cut_time_p     = None, #(.25,.25,.25,.25), #None,  # or (.25,.25,.25,.25)
    p_dropout      = 0.1,
    jitter_scale   = 0.10,
    flux_nu        = 8,    
    # training schedule ------------------------------------------
    epochs         = 160,
    patience       = 10,
    # misc --------------------------------------------------------
    seed           = 42
)

CFG.kl_strength = float(os.getenv("PHO_KL", "5e-4"))
CFG.seed        = int(os.getenv("PHO_SEED", str(CFG.seed)))

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
set_seed(CFG.seed)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("Device:", device)
print(f"PHO_KL={CFG.kl_strength} | PHO_SEED={CFG.seed}")

BASE_OUT = "/u/zlyu3/outputs"
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_DIR = Path(BASE_OUT) / f"kl_{CFG.kl_strength}_seed_{CFG.seed}_{RUN_ID}"
RUN_DIR.mkdir(parents=True, exist_ok=True)

# ===============================================================
#     Taxonomy  -------------------------------------------------
# ===============================================================
BROAD_CLASSES = ["SNI", "SNII", "Cataclysmic", "AGN", "TDE"]
ORIG2BROAD = {
    "SN Ia":"SNI","SN Ib":"SNI","SN Ic":"SNI",
    "SN II":"SNII","SN IIP":"SNII","SN IIn":"SNII","SN IIb":"SNII",
    "Cataclysmic":"Cataclysmic","AGN":"AGN","Tidal Disruption Event":"TDE",
}
NUM_CLASSES = len(BROAD_CLASSES)
BROAD2ID = {c:i for i,c in enumerate(BROAD_CLASSES)}
_SUBCLASS_ID2NAME = [
    "SN Ia","SN Ib","SN Ic","SN II","SN IIP","SN IIn","SN IIb",
    "Cataclysmic","AGN","Tidal Disruption Event"
]
ID2BROAD_ID = {i:BROAD2ID[ORIG2BROAD[name]] 
               for i,name in enumerate(_SUBCLASS_ID2NAME)}

# ===============================================================
#     Dataset / collate  ----------------------------------------
# ===============================================================
_BAND_OH = np.eye(3, dtype=np.float32)
def build_event_tensor(arr):                    
    dt  = np.log1p(arr[:,0]);  dt_prev = np.log1p(arr[:,1])
    logf, logfe = arr[:,3], arr[:,4]
    oh   = _BAND_OH[arr[:,2].astype(np.int64)]
    vec4 = np.stack([dt, dt_prev, logf, logfe], 1)
    return torch.from_numpy(np.concatenate([vec4, oh], 1))

class PhotoEventDataset(Dataset):
    def __init__(self, manifest_df, horizon=10.0):
        self.df, self.horizon = manifest_df.reset_index(drop=True), horizon
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        raw = np.load(row.filepath)
        arr = raw['data'] if isinstance(raw, np.lib.npyio.NpzFile) else raw
        if self.horizon:
            arr = arr[arr[:,0] <= self.horizon]
        return build_event_tensor(arr.astype(np.float32)), ID2BROAD_ID[int(row.label)]

def load_stats(path):
    st = np.load(path)
    return (torch.from_numpy(st['mean']),
            torch.from_numpy(st['std']))

def build_collate(mean, std):
    def collate(batch):
        seqs, labels = zip(*batch)
        lens = [s.size(0) for s in seqs]
        pad  = pad_sequence(seqs, batch_first=True)
        mask = torch.stack([
            torch.cat([torch.zeros(l), torch.ones(pad.size(1)-l)])
            for l in lens
        ]).bool()
        cont = (pad[...,:4] - mean) / (std + 1e-8)
        return torch.cat([cont, pad[...,4:]], -1), torch.tensor(labels), mask
    return collate

# ===============================================================
#    Model  -----------------------------------------------------
# ===============================================================

# ==============================================================================
# (NEW) Time2Vec positional encoding
# ==============================================================================
class Time2Vec(nn.Module):
    """
    Time2Vec: map scalar time t -> d_model-dimensional vector.
    v0 = w0 * t + b0  (linear)
    v[i] = sin(w[i] * t + b[i])  for i=1..d_model-1
    """
    def __init__(self, d_model):
        super().__init__()
        # one linear + (d_model-1) periodic features
        self.w0 = nn.Parameter(torch.randn(1))
        self.b0 = nn.Parameter(torch.zeros(1))
        self.w  = nn.Parameter(torch.randn(d_model-1))
        self.b  = nn.Parameter(torch.zeros(d_model-1))

    def forward(self, t):
        """
        t: (B, L)  — scalar "time since first detection" per event
        returns (B, L, d_model)
        """
        # linear term
        v0 = self.w0 * t + self.b0                          # (B, L)
        # periodic terms
        vp = torch.sin(t.unsqueeze(-1) * self.w + self.b)   # (B, L, d_model-1)
        return torch.cat([v0.unsqueeze(-1), vp], dim=-1)    # (B, L, d_model)

# ==============================================================================
# (NEW) Transformer Encoder + class token  
# ==============================================================================
class BaselineCLS(nn.Module):
    def __init__(self, d_model, n_heads, n_layers,
                 num_classes, dropout, max_len=None):
        super().__init__()
        self.in_proj  = nn.Linear(7, d_model)
        self.cls_tok  = nn.Parameter(torch.zeros(1,1,d_model))
        
        # replace SinCos PE with Time2Vec on the dt channel
        
        self.time2vec = Time2Vec(d_model)
        enc_layer      = nn.TransformerEncoderLayer(
                            d_model, n_heads, d_model*4,
                            dropout, batch_first=True)
        self.encoder  = nn.TransformerEncoder(enc_layer, n_layers)
        self.norm     = nn.LayerNorm(d_model)
        self.head     = nn.Linear(d_model, num_classes)

    def forward(self, x, pad_mask):
        """
        x: (B, L, 7)  — the raw event tensor from build_event_tensor
            channels: [ dt, dt_prev, logf, logfe, one-hot-band(3) ]
        pad_mask: (B, L) boolean
        """
        B,L,_ = x.shape

        # project into model dim
        h = self.in_proj(x)                     # (B, L, d_model)
        # extract the *continuous* log1p dt feature
        t = x[..., 0]                           # (B, L)

        # compute the learned time embedding:
        te = self.time2vec(t)                  # (B, L, d_model)

        # add it:
        h = h + te                              # (B, L, d_model)

        # prepend a learned CLS token:
        tok = self.cls_tok.expand(B,-1,-1)      # (B,1,d_model)
        h   = torch.cat([tok, h], dim=1)        # (B, L+1, d_model)

        # adjust padding mask to account for CLS at idx=0
        pad = torch.cat(
            [torch.zeros(B,1,device=pad_mask.device, dtype=torch.bool),
             pad_mask], dim=1
        )

        # encode
        z = self.encoder(h, src_key_padding_mask=pad)  # (B, L+1, d_model)

        # # classification from the CLS token
        # return self.head(self.norm(z[:,0]))            # (B, num_classes)
        
        
        # --- evidential head: produce non-negative evidence ---
        logits   = self.head(self.norm(z[:,0]))      # (B, C)
        evidence = F.softplus(logits)                # >= 0
        alpha    = evidence + 1.0                    # Dirichlet parameters
        return alpha        

    


# ==============================================================================
# Balanced + Augmented Dataset
# ==============================================================================
from scipy.stats import t as student_t

# Augmentation: generate subsections of a light curve (not used now)        
def cut_time(mask, dt_first, probs):
    B,_ = mask.shape
    horizons = np.random.choice([1,3,5,10], size=B, p=probs)
    for b,h in enumerate(horizons):
        mask[b, dt_first[b]>h] = True
        
class BalancedAugDataset(Dataset):
    """
    Wraps PhotoEventDataset, keeps all originals,
    then adds extra TDE copies (with augmentation) up to `target_per_class`.
    """
    def __init__(self, manifest_df, labels, target_per_class,
                 horizon=10.0, p_dropout=0.1, jitter_scale=0.02, flux_nu=4):
        self.base_ds       = PhotoEventDataset(manifest_df, horizon)
        self.df            = manifest_df.reset_index(drop=True)
        self.labels        = labels
        self.target        = target_per_class
        self.horizon       = horizon
        self.p_dropout     = p_dropout
        self.jitter_scale  = jitter_scale
        self.flux_nu       = flux_nu

        # index of raw TDEs
        self.tde_idx       = BROAD2ID["TDE"]
        self.orig_tde_idxs = np.where(labels == self.tde_idx)[0].tolist()
        raw_tde_count      = len(self.orig_tde_idxs)

        # compute extras needed
        extras = max(0, target_per_class - raw_tde_count)
        self.extra_idxs = list(np.random.choice(
            self.orig_tde_idxs, extras, replace=True
        ))

        # final index list: all examples + extras
        self.indices = list(range(len(self.base_ds))) + self.extra_idxs

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        ds_idx = self.indices[i]
        tensor, label = self.base_ds[ds_idx]

        # if this is an extra TDE, rebuild & augment
        if label == self.tde_idx and i >= len(self.base_ds):
            row = self.df.iloc[ds_idx]
            raw = np.load(row.filepath)
            arr = raw['data'] if isinstance(raw, np.lib.npyio.NpzFile) else raw
            arr = arr[arr[:,0] <= self.horizon]
            if len(arr)==0:
                arr = arr[:1]

            # 1. dropout
            keep = np.random.rand(len(arr)) > self.p_dropout
            keep[0] = True
            arr = arr[keep]
            if len(arr)==0:
                arr = arr[:1]

            # 2. dt‐jitter
            t0        = arr[:,0]
            ints      = np.diff(np.concatenate([[0.], t0]))
            noise     = np.random.randn(len(ints)) * (self.jitter_scale * ints)
            ints      = np.clip(ints + noise, 0, None)
            tnew      = np.cumsum(ints)
            arr[:,0]  = tnew
            arr[:,1]  = np.concatenate([[0.], ints[:-1]])

            # 3. flux‐jitter
            logf, logfe = arr[:,3], arr[:,4]
            f, ferr      = np.exp(logf), np.exp(logfe)
            scale        = 0.15 * ferr
            fnew         = student_t(df=self.flux_nu, loc=f, scale=scale).rvs()
            arr[:,3]     = np.log(np.clip(fnew, 1e-8, None))

            tensor = build_event_tensor(arr.astype(np.float32))

        return tensor, label


# ==============================================================================
#  make_loaders() for fine‐tuning
# ==============================================================================
def make_loaders():
    out        = Path(CFG.output_dir)
    train_df   = pd.read_csv(out/"manifest_train.csv")
    val_df     = pd.read_csv(out/"manifest_val.csv")
    test_df    = pd.read_csv(out/"manifest_test.csv")

    orig_labels      = train_df.label.map(ID2BROAD_ID).values
    counts           = np.bincount(orig_labels, minlength=NUM_CLASSES)
    # choose reference to match. SNII is a good one
    ref_idx          = BROAD2ID["SNII"]
    target_per_class = int(counts[ref_idx])

    mean, std = load_stats(out/CFG.stats_file)
    collate   = build_collate(mean, std)

    # train loader with TDE oversampling + augmentation
    train_ds = BalancedAugDataset(
        manifest_df      = train_df,
        labels           = orig_labels,
        target_per_class = target_per_class,
        horizon          = CFG.horizon_days,
        p_dropout        = CFG.p_dropout,
        jitter_scale     = CFG.jitter_scale,
        flux_nu          = CFG.flux_nu
    )

    # == balance batches across all classes via WeightedRandomSampler ==
    # gather per-sample weights = 1 / class_freq
    all_labels = []
    for idx in train_ds.indices:
        all_labels.append(orig_labels[idx])
    freqs = Counter(all_labels)
    # weight per sample inversely proportional to its class frequency
    sample_weights = [1.0 / freqs[lbl] for lbl in all_labels]
    sampler = WeightedRandomSampler(sample_weights,
                                    num_samples=len(sample_weights),
                                    replacement=True)

    train_ld = DataLoader(
        train_ds,
        batch_size        = CFG.batch_size,
        sampler           = sampler,
        num_workers       = CFG.num_workers,
        collate_fn        = collate,
        pin_memory        = True
    )    

    # val & test loaders don't take augmentation
    val_ds  = PhotoEventDataset(val_df, CFG.horizon_days)
    test_ds = PhotoEventDataset(test_df, CFG.horizon_days)
    val_ld  = DataLoader(val_ds,  batch_size=CFG.batch_size, shuffle=False,
                         num_workers=CFG.num_workers, collate_fn=collate, pin_memory=True)
    test_ld = DataLoader(test_ds, batch_size=CFG.batch_size, shuffle=False,
                         num_workers=CFG.num_workers, collate_fn=collate, pin_memory=True)

    return train_ld, val_ld, test_ld


# ===============================================================
#      Loss / metrics / run_epoch -------------------------------
# ===============================================================

import torch
import torch.nn.functional as F
from torch import nn

class EvidentialLoss(nn.Module):
    def __init__(self, annealing_epoch=60, kl_strength=CFG.kl_strength, sup_strength=2e-2, label_smoothing=0.02):
        super().__init__()
        self.anneal = annealing_epoch
        self.kl_strength = kl_strength
        self.sup_strength = sup_strength
        self.label_smoothing = label_smoothing

    def forward(self, evidence, target, epoch=None):
        # evidence is softplus(logits); alpha = evidence + 1
        alpha = evidence + 1.0                  # (B,C)
        S = alpha.sum(dim=1, keepdim=True)      # (B,1)
        C = alpha.size(1)

        #  label smoothing on the Dirichlet NLL
        y = F.one_hot(target, C).float()        # (B,C)
        if self.label_smoothing > 0.0:
            eps = self.label_smoothing
            y = (1 - eps) * y + eps / C

        # Dirichlet expected log-loss
        nll = torch.sum(y * (torch.digamma(S) - torch.digamma(alpha)), dim=1)  # (B,)

        # KL to uniform Dirichlet
        prior = torch.ones_like(alpha)
        kl = torch.distributions.kl_divergence(
            torch.distributions.Dirichlet(alpha),
            torch.distributions.Dirichlet(prior)
        )  # (B,)

        # Misclassification-aware evidence suppressor:
        # high when y and p disagree AND S is large.
        p = alpha / S
        mse = torch.sum((y - p) ** 2, dim=1)           # (B,)
        sup = self.sup_strength * mse * torch.clamp(S.squeeze(1) - C, min=0.0)

        # anneal KL
        a = 1.0 if epoch is None else min(1.0, epoch / float(self.anneal))
        loss = nll + a * self.kl_strength * kl + sup
        return loss.mean()

class EpochAwareLoss:
    def __init__(self, base_loss):
        self.base  = base_loss
        self.epoch = None
    def set_epoch(self, e: int):
        self.epoch = e
    def __call__(self, logits, target):
        return self.base(logits, target, epoch=self.epoch)
        

def run_epoch(model, loader, optimizer, criterion, is_train):
    if is_train:
        model.train()
    else:
        model.eval()

    tot_loss, tot_correct, tot_N = 0.0, 0, 0
    y_true_list, y_prob_list = [], []

    for x, y, m in loader:
        x, y, m = x.to(device), y.to(device), m.to(device)

        if is_train and CFG.cut_time_p is not None:
            dt_first = x[..., 0].exp() - 1
            cut_time(m, dt_first, CFG.cut_time_p)

        alpha = model(x, m)                 # (B, C)
        loss  = criterion(alpha, y)

        if is_train:
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        # --- metrics computed without tracking grads ---
        with torch.no_grad():
            p = alpha / alpha.sum(dim=1, keepdim=True)      # Dirichlet mean
            tot_correct += (p.argmax(1) == y).sum().item()
            y_true_list.append(y.cpu().numpy())
            y_prob_list.append(p.cpu().numpy())             # no grad ⇒ OK

        tot_loss += loss.item() * y.size(0)
        tot_N    += y.size(0)

    y_true = np.concatenate(y_true_list)
    y_prob = np.concatenate(y_prob_list)
    y_true_oh = label_binarize(y_true, classes=np.arange(NUM_CLASSES))
    auprc_macro = average_precision_score(y_true_oh, y_prob, average='macro')

    return tot_loss/tot_N, tot_correct/tot_N, auprc_macro


# ===============================================================
#    Evaluation helpers  ----------------------------------------
# ===============================================================

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.calibration import calibration_curve

import numpy as np, torch
from sklearn.metrics import confusion_matrix

def to_alpha(evidence: torch.Tensor) -> torch.Tensor:
    # evidence = softplus(logits); alpha = evidence + 1
    return (evidence + 1.0).clamp_min(1.0 + 1e-6)

def dirichlet_mean(alpha: torch.Tensor) -> torch.Tensor:
    return alpha / alpha.sum(dim=-1, keepdim=True)

def vacuity(alpha: torch.Tensor) -> torch.Tensor:
    C = alpha.size(-1)
    return C / alpha.sum(dim=-1)  # u = C / Σα

def predictive_entropy(p: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    q = p.clamp_min(eps)
    return -(q * q.log()).sum(dim=-1)

def expected_cat_entropy(alpha: torch.Tensor) -> torch.Tensor:
    S = alpha.sum(dim=-1, keepdim=True)
    return -((alpha / S) * (torch.digamma(alpha + 1.0) - torch.digamma(S + 1.0))).sum(dim=-1)

def mutual_information(alpha: torch.Tensor) -> torch.Tensor:
    p = dirichlet_mean(alpha)
    Ht = predictive_entropy(p)
    Ha = expected_cat_entropy(alpha)
    return Ht - Ha  # epistemic

def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray, C: int) -> float:
    bal = 0.0
    for c in range(C):
        idx = (y_true == c)
        if idx.sum() == 0: continue
        tp = (y_pred[idx] == c).sum()
        bal += tp / idx.sum()
    return bal / C

def ece_mce(p: np.ndarray, y: np.ndarray, n_bins: int = 15):
    conf = p.max(axis=1)
    pred = p.argmax(axis=1)
    correct = (pred == y)
    bins = np.linspace(0., 1., n_bins + 1)
    ece = 0.0; mce = 0.0
    N = len(y)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i+1]
        mask = (conf > lo) & (conf <= hi if i < n_bins-1 else conf <= hi)
        if not mask.any(): continue
        acc_b = correct[mask].mean()
        conf_b = conf[mask].mean()
        gap = abs(acc_b - conf_b)
        ece += gap * (mask.sum() / N)
        mce = max(mce, gap)
    return float(ece), float(mce)

def aurc(u: np.ndarray, y: np.ndarray) -> float:
    # risk–coverage curve area (smaller is better)
    order = np.argsort(u)                 # keep most certain first
    correct = (np.argmax(p_all,1) == y) if 'p_all' in globals() else None
    return np.nan  

def plot_training_curves(hist):
    import matplotlib.pyplot as plt
    E = np.arange(1, len(hist['tr_loss'])+1)
    fig, ax = plt.subplots(1,2, figsize=(13,3.6), dpi=150)
    ax[0].plot(E, hist['tr_loss'], label='train'); ax[0].plot(E, hist['va_loss'], label='val')
    ax[0].set_title('EDL loss'); ax[0].set_xlabel('epoch'); ax[0].legend()
    ax[1].plot(E, hist['tr_acc'], label='train'); ax[1].plot(E, hist['va_acc'], label='val')
    ax[1].set_title('Accuracy'); ax[1].set_xlabel('epoch'); ax[1].legend()
    fig.tight_layout(); plt.show()



from matplotlib.offsetbox import AnchoredText
import seaborn as sns
from sklearn.metrics import average_precision_score

def evaluate_evidential_plus(model, loader, ckpt_path, NUM_CLASSES=5, BROAD_CLASSES=None,
                             u_bins=30, n_bins_ece=15, reject_percentile=95,  run_dir: Path = None):
    import matplotlib as mpl
    import matplotlib.colors as mcolors
    mpl.rcParams['savefig.facecolor'] = 'white'
    mpl.rcParams['figure.facecolor']  = 'white'
    if run_dir is None:
        run_dir = RUN_DIR


    # ---------- helpers (robust text annotations with auto-contrast) ----------
    def _row_norm(mat: np.ndarray) -> np.ndarray:
        s = mat.sum(axis=1, keepdims=True)
        return mat / np.maximum(s, 1e-12)

    def _auto_text_color(value: float, cmap, norm) -> str:
        # perceptual luminance from RGBA
        r, g, b, _ = cmap(norm(value))
        lum = 0.2126*r + 0.7152*g + 0.0722*b
        return 'white' if lum < 0.5 else 'black'

    def _annotate(ax, data, fmt='.3f', cmap_name='Oranges', vmin=None, vmax=None):
        """Write text on every finite cell with contrast-aware color."""
        cmap = mpl.cm.get_cmap(cmap_name)
        if vmin is None: vmin = np.nanmin(data)
        if vmax is None: vmax = np.nanmax(data)
        if not np.isfinite(vmin): vmin = 0.0
        if not np.isfinite(vmax) or vmax == vmin: vmax = vmin + 1.0
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
        nrows, ncols = data.shape
        for i in range(nrows):
            for j in range(ncols):
                val = data[i, j]
                if not np.isfinite(val):
                    continue
                # format: '.3f' for decimals, 'd' for counts
                label = f"{int(val)}" if fmt == 'd' else f"{val:{fmt}}"
                color = _auto_text_color(val, cmap, norm)
                ax.text(j + 0.5, i + 0.5, label,
                        ha='center', va='center', color=color, fontsize=10)

    # ---------- model run ----------
    device = next(model.parameters()).device
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    ys, alphas, us = [], [], []
    with torch.no_grad():
        for xb, yb, mb in loader:
            xb, mb = xb.to(device), mb.to(device)
            evidence = model(xb, mb)           # (B,C) evidence
            alpha = to_alpha(evidence)         # α
            ys.append(yb.cpu().numpy())        # robust if yb is on GPU
            alphas.append(alpha.cpu().numpy())
            us.append(vacuity(alpha).cpu().numpy())

    y = np.concatenate(ys)                     # (N,)
    alpha = np.concatenate(alphas)             # (N,C)
    u = np.concatenate(us)                     # (N,)
    p = alpha / alpha.sum(axis=1, keepdims=True)
    pred = p.argmax(1)
    correct = (pred == y)

    # --- metrics ---
    y_oh = label_binarize(y, classes=np.arange(NUM_CLASSES))
    auprc_macro = average_precision_score(y_oh, p, average='macro')
    bal_acc = balanced_accuracy(y, pred, NUM_CLASSES)
    ece, mce = ece_mce(p, y, n_bins=n_bins_ece)
    brier = np.mean((y_oh - p) ** 2)

    order = np.argsort(u)
    cov = np.arange(1, len(y)+1) / len(y)
    acc_cov = np.cumsum((pred[order] == y[order])) / np.arange(1, len(y)+1)
    risk_cov = 1.0 - acc_cov
    aurc_val = float(np.trapz(risk_cov, cov))

    per_class_u = {BROAD_CLASSES[c]: float(u[y==c].mean()) if (y==c).any() else np.nan
                   for c in range(NUM_CLASSES)}

    with torch.no_grad():
        MI = mutual_information(torch.from_numpy(alpha)).numpy()
    mi_mean = float(np.mean(MI)); mi_95 = float(np.percentile(MI,95))

    stats = dict(
        N=len(y), accuracy=float(correct.mean()), bal_acc=float(bal_acc),
        macro_auprc=float(auprc_macro), ece=float(ece), mce=float(mce),
        brier=float(brier), u_mean=float(u.mean()), u_std=float(u.std()),
        u_95=float(np.percentile(u,95.0)), aurc=aurc_val,
        mi_mean=mi_mean, mi_95=mi_95, per_class_u=per_class_u
    )

    # ---------- Reliability ----------
    from sklearn.calibration import calibration_curve

    prob_pos = p.max(axis=1)
    frac_pos, mean_conf = calibration_curve((pred == y).astype(int), prob_pos, n_bins=10)

    curve_path = run_dir / "reliability_curve.npz"
    np.savez(
    curve_path,
    mean_conf=mean_conf,
    frac_pos=frac_pos,
    seed=CFG.seed,
    kl=CFG.kl_strength,
    n=len(y),
    )

    plt.figure(dpi=150)
    plt.plot(mean_conf, frac_pos, "s-", label=f"Evidential (seed={CFG.seed})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("Mean predicted confidence")
    plt.ylabel("Fraction correct")
    plt.title("Reliability diagram")
    plt.legend()

    save_path = run_dir / "reliability_diagram.png"
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print("saved reliability curve to", curve_path)
    print("saved reliability diagram to", save_path)

    return stats



# ===============================================================================
#                           FINE-TUNING STRATEGIES
# ===============================================================================

# ====== (Evidential) Data loader: build ONCE ======
train_ld, val_ld, test_ld = make_loaders()

# ====== (Evidential) Model + load pretrained encoder ======
model = BaselineCLS(
    CFG.d_model, CFG.n_heads, CFG.n_layers,
    NUM_CLASSES, CFG.dropout, CFG.max_len
).to(device)

MPT_PATH = Path("/u/zlyu3/mpt_encoder.pt")
assert MPT_PATH.exists()
pre = torch.load(MPT_PATH, map_location=device)

sd  = model.state_dict()
for k, v in pre.items():
    if k in sd and not k.startswith("head."):
        sd[k] = v
model.load_state_dict(sd)

# ====== Loss / optimizer ======
evid_loss = EpochAwareLoss(EvidentialLoss(
    annealing_epoch=CFG.patience,
    kl_strength=1e-3
))
opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-2)

# ====== Train loop ======
best_val = float('inf')
patience = 0

for ep in range(1, CFG.epochs + 1):
    evid_loss.set_epoch(ep)
    tr_loss, tr_acc, _ = run_epoch(model, train_ld, opt, evid_loss, is_train=True)

    evid_loss.set_epoch(None)
    va_loss, va_acc, _ = run_epoch(model, val_ld, None, evid_loss, is_train=False)

    if va_loss < best_val:
        best_val, patience = va_loss, 0
        torch.save(model.state_dict(), RUN_DIR / "best_full_evidential.pt")  
    else:
        patience += 1
        if patience >= CFG.patience:
            print(f"Early stopping at ep {ep}, best val loss {best_val:.4f}")
            break

    print(f"EP{ep:02d} | tr loss {tr_loss:.3f} acc {tr_acc:.3f} | va loss {va_loss:.3f} acc {va_acc:.3f}")

# ====== Evaluate + save reliability diagram (absolute paths) ======
ckpt_path = RUN_DIR / "best_full_evidential.pt"
stats = evaluate_evidential_plus(
    model, val_ld, ckpt_path,
    NUM_CLASSES=NUM_CLASSES,
    BROAD_CLASSES=BROAD_CLASSES,
    run_dir=RUN_DIR
)
print(stats)

