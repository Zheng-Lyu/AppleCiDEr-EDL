cat > /u/zlyu3/plot_overlay_reliability.py << 'PY'
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

print("[START] overlay reliability")

BASE_OUT = Path("/u/zlyu3/outputs")
PATTERN  = "kl_0.0007_seed_*_*"
OUT_FIG  = BASE_OUT / "reliability_overlay_kl_0.0007.png"

npz_files = sorted(BASE_OUT.glob(f"{PATTERN}/reliability_curve.npz"))
print("[INFO] found npz:", len(npz_files))

if len(npz_files) == 0:
    raise RuntimeError("No reliability_curve.npz found")

plt.figure(figsize=(6,6), dpi=150)

for npz_path in npz_files:
    data = np.load(npz_path)
    mean_conf = data["mean_conf"]
    frac_pos  = data["frac_pos"]
    seed      = int(data["seed"]) if "seed" in data.files else -1
    print(f"[LOAD] seed={seed} {npz_path}")
    plt.plot(mean_conf, frac_pos, marker="o", linewidth=1.5, alpha=0.7, label=f"seed={seed}")

plt.plot([0,1], [0,1], "k--", linewidth=2, label="perfect calibration")
plt.xlabel("Mean predicted confidence")
plt.ylabel("Fraction correct")
plt.title("Reliability overlay (KL=7e-4, 10 seeds)")
plt.legend(fontsize=8, ncol=2)
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(OUT_FIG, dpi=300, bbox_inches="tight")
plt.close()

print("[DONE] saved to:", OUT_FIG)
PY