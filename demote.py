import numpy as np

# Load the current champion
data = np.load("best_worm_64.npz")
weights = data['weights']

# Overwrite the target score to match its actual average intelligence
np.savez("best_worm_64.npz", time=6500, weights=weights)
print("✅ Target score successfully recalibrated to 6,500 frames.")
