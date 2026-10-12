import argparse
import os
import sys
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser(description="Plot evolution progress for a specific Tier.")
parser.add_argument('--tier', type=int, default=0, help="Tier to plot")
parser.add_argument('--window', type=int, default=50, help="Rolling window size for fallback lineage average")
args = parser.parse_args()

csv_file = os.path.join("history", f"history_tier_{args.tier}.csv")
if not os.path.exists(csv_file) and os.path.exists(f"history_tier_{args.tier}.csv"):
    csv_file = f"history_tier_{args.tier}.csv"

if not os.path.exists(csv_file):
    print(f"No {csv_file} found. Make sure headless.py is logging Tier {args.tier}!")
    sys.exit(1)

generations, batch_bests, ema_targets, lineage_avgs = [], [], [], []

with open(csv_file, "r") as f:
    for line in f:
        parts = line.strip().split(",")
        if len(parts) >= 3:
            generations.append(float(parts[0]))
            batch_bests.append(float(parts[1]))
            ema_targets.append(float(parts[2]))
            if len(parts) >= 4:
                lineage_avgs.append(float(parts[3]))
            else:
                lineage_avgs.append(np.nan)

generations = np.array(generations)
batch_bests = np.array(batch_bests)
ema_targets = np.array(ema_targets)
lineage_avgs = np.array(lineage_avgs)

# Fallback reconstruction if CSV column 4 is missing or logged as all zeros
if len(lineage_avgs) > 0 and np.all(np.isnan(lineage_avgs) | (lineage_avgs == 0)):
    window = max(1, min(args.window, len(batch_bests)))
    weights = np.ones(window) / window
    lineage_avgs = np.convolve(batch_bests, weights, mode='same')

plt.figure(figsize=(12, 7))

# --- PROGRESS TRACES ---
plt.plot(generations, batch_bests, label="Batch Best (Triathlon Minimum)", color="lightblue", alpha=0.4, linewidth=1)
plt.plot(generations, ema_targets, label="Global High Watermark (EMA)", color="blue", linewidth=2)
plt.plot(generations, lineage_avgs, label="Lineage Average", color="orange", linewidth=2.5)

plt.title(f"Evolution Engine: Tier {args.tier} Progress")
plt.xlabel("Generation")
plt.ylabel("Frames Lived (Minimum of 3 Lives)")
plt.legend(loc="upper left")
plt.grid(True, alpha=0.3)
plt.tight_layout()

# 1. Always save a static backup snapshot for logging
output_img = f"evolution_chart_tier_{args.tier}.png"
plt.savefig(output_img, dpi=150)
print(f"✅ Chart saved as '{output_img}'.")

# 2. Try to pop out the live interactive GUI window
print("🚀 Attempting to initialize interactive chart viewer...")
try:
    plt.show()
    print("📈 Interactive viewer closed cleanly.")
except Exception:
    print("\n⚠️  Interactive window could not be opened.")
    print("💡 Reason: You are likely running on a headless server or an SSH connection without X11 forwarding enabled.")
    print(f"📂 You can still review the run by inspecting '{output_img}' directly.")
