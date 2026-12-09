from pathlib import Path
import numpy as np

"""Merge multi-band image patches from all plots into a single dataset.

Inputs : individual plot NPZ files (patches1.npz, ..., patchesN.npz),
         excluded subplot IDs (EXCLUDED_IDS).
Output : combined NPZ dataset with X (N,H,W,C), y (N,), ids (N,),
         and band names.
"""


DATA = Path("data/patches")
OUT = DATA / "patches_merged.npz"

EXCLUDED_IDS = [210]

EXPECTED_IDS = np.setdiff1d(
    np.arange(1, 301),
    EXCLUDED_IDS
)

all_X = []
all_y = []
all_ids = []

reference_bands = None

# Load all 20 NPZ files
for i in range(1, 21):

    path = DATA / f"patches{i}.npz"

    with np.load(path) as data:

        X = data["X"]
        y = data["y"]
        ids = data["ids"]
        bands = data["bands"]

        # Expected IDs for current plot
        expected_plot_ids = np.setdiff1d(
            np.arange((i - 1) * 15 + 1, i * 15 + 1),
            EXCLUDED_IDS
        )

        # Validate sample count
        assert len(X) == len(y) == len(ids), (
            f"Inconsistent array lengths in {path}"
        )

        # Validate subplot IDs
        assert np.array_equal(
            np.sort(ids),
            expected_plot_ids
        ), f"Unexpected IDs in {path}"

        # Validate channel order
        if reference_bands is None:
            reference_bands = bands
        else:
            assert np.array_equal(
                reference_bands, bands
            ), f"Band mismatch in {path}"

        all_X.append(X)
        all_y.append(y)
        all_ids.append(ids)

        print(f"Loaded {path.name}: {X.shape}")


# Merge arrays
X = np.concatenate(all_X, axis=0)
y = np.concatenate(all_y, axis=0)
ids = np.concatenate(all_ids, axis=0)


# Validate global IDs
assert np.array_equal(
    np.sort(ids),
    EXPECTED_IDS
), "Unexpected missing or duplicate IDs"


# Sort all arrays by ID
order = np.argsort(ids)

X = X[order]
y = y[order]
ids = ids[order]


# Save combined NPZ
np.savez_compressed(
    OUT,
    X=X,
    y=y,
    ids=ids,
    bands=reference_bands
)


# Print results
print("\nDataset successfully merged!")
print("X:", X.shape)
print("y:", y.shape)
print("ids:", ids.shape)
print("bands:", reference_bands)
print("Unique IDs:", len(np.unique(ids)))

print(
    "Missing IDs:",
    np.setdiff1d(np.arange(1, 301), ids)
)

print("Saved to:", OUT)