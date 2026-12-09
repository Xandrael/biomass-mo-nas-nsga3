from pathlib import Path
import numpy as np


"""Filter the combined biomass dataset by excluding specified subplots.

Inputs : combined NPZ dataset, excluded subplot IDs (EXCLUDED_IDS).
Output : patches_final.npz with filtered X (N,H,W,C), y (N,),
         ids (N,), and band names.
"""




DATA = Path("data")

INPUT = DATA / "patches_merged.npz"
OUTPUT = DATA / "patches_final.npz"

EXCLUDED_IDS = [24,48, 210]

with np.load(INPUT) as data:
    X = data["X"]
    y = data["y"]
    ids = data["ids"]
    bands = data["bands"]

# Exclude unavailable subplots
mask = ~np.isin(ids, EXCLUDED_IDS)

X = X[mask]
y = y[mask]
ids = ids[mask]

# Validate remaining IDs
expected_ids = np.setdiff1d(
    np.arange(1, 301),
    EXCLUDED_IDS
)

assert len(X) == len(y) == len(ids)

assert np.array_equal(
    np.sort(ids),
    expected_ids
), "Unexpected missing or duplicate IDs"

# Save filtered dataset
np.savez_compressed(
    OUTPUT,
    X=X,
    y=y,
    ids=ids,
    bands=bands
)

print("Dataset successfully filtered!")
print("X:", X.shape)
print("y:", y.shape)
print("ids:", ids.shape)
print("bands:", bands)
print("Unique IDs:", len(np.unique(ids)))

print(
    "Excluded IDs:",
    np.setdiff1d(np.arange(1, 301), ids)
)

print("Saved to:", OUTPUT)