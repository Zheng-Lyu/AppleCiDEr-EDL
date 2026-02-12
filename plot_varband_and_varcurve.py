import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

BASE_OUT = Path("/u/zlyu3/outputs")
PATTERN  = "kl_0.0007_seed_*_*/reliability_curve.npz"

OUT_BAND = BASE_OUT / "reliability_mean_varband_kl_0.0007.png"
OUT_VAR  = BASE_OUT / "reliability_pointwise_var_kl_0.0007.png"
OUT_TAB  = BASE_OUT / "reliability_pointwise_stats_kl_0.0007.csv"

npz_files = sorted(BASE_OUT.glob(PATTERN))
print("[INFO] found", len(npz_files), "npz files")
if len(npz_files) == 0:
    raise RuntimeError("No npz files found")

# ---- load all curves ----
Cs = []
Rs = []
seeds = []

for f in npz_files:
    d = np.load(f)
    c = d["mean_conf"]
    r = d["frac_pos"]
    seed = int(d["seed"]) if "seed" in d.files else -1
    Cs.append(c)
    Rs.append(r)
    seeds.append(seed)

Cs = np.array(Cs)   # (N, B)
Rs = np.array(Rs)   # (N, B)

# assume aligned bins
c = Cs[0]           # (B,)
r_mean = Rs.mean(axis=0)           # (B,)
r_var  = Rs.var(axis=0)            # (B,)
r_std  = np.sqrt(r_var)            # (B,)

lower = r_mean - r_std
upper = r_mean + r_std

# columns: c, mean, var, std, lower, upper
import csv
with open(OUT_TAB, "w", newline="") as fp:
    w = csv.writer(fp)
    w.writerow(["c", "r_mean", "r_var", "r_std", "lower", "upper"])
    for j in range(len(c)):
        w.writerow([float(c[j]), float(r_mean[j]), float(r_var[j]), float(r_std[j]),
                    float(lower[j]), float(upper[j])])
print("[DONE] wrote table:", OUT_TAB)


# =========================
plt.figure(figsize=(6,6), dpi=150)

order = np.argsort(seeds)
for idx in order:
    plt.plot(Cs[idx], Rs[idx], linewidth=1.0, alpha=0.25)

# mean curve
plt.plot(c, r_mean, linewidth=2.5, label="mean reliability")

# band
plt.fill_between(c, lower, upper, alpha=0.25, label=r"$\pm 1\,\mathrm{std}$")

# perfect calibration
plt.plot([0,1], [0,1], "k--", linewidth=2, label="perfect calibration")

plt.xlabel("Mean predicted confidence $c$")
plt.ylabel("Fraction correct $r(c)$")
plt.title("Reliability + pointwise std band (KL=7e-4, 10 seeds)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_BAND, dpi=300, bbox_inches="tight")
plt.close()
print("[DONE] saved band figure:", OUT_BAND)

# =========================
plt.figure(figsize=(6,4), dpi=150)
plt.plot(c, r_var, marker="o", linewidth=2)

plt.xlabel("Mean predicted confidence $c$")
plt.ylabel(r"$\mathrm{Var}[r(c)]$")
plt.title("Pointwise variance of reliability (KL=7e-4, 10 seeds)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_VAR, dpi=300, bbox_inches="tight")
plt.close()
print("[DONE] saved variance figure:", OUT_VAR)