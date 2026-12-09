from pathlib import Path
import numpy as np
import pandas as pd

"""Generate fixed validation splits from the training data of each fold.

Inputs : metadata.csv, validation ratio (20%), random seed (1602).
Output : val_ids.csv with fold IDs and selected validation subplot IDs.
"""

DATA = Path(__file__).resolve().parent / "data"

VAL_RATIO = 0.2
SEED = 1602

metadata = pd.read_csv(DATA / "metadata.csv")

rows = []

for fold_id in sorted(metadata["kfold_id"].unique()):

    fold_data = metadata[
        metadata["kfold_id"] == fold_id
    ]

    train_ids = np.sort(
        fold_data[
            fold_data["role"] == "train"
        ]["subplot_id"].to_numpy()
    )

    test_ids = fold_data[
        fold_data["role"] == "test"
    ]["subplot_id"].to_numpy()

    # Deterministic random split
    rng = np.random.default_rng(SEED)

    shuffled_ids = rng.permutation(train_ids)

    val_size = int(
        np.ceil(len(train_ids) * VAL_RATIO)
    )

    val_ids = np.sort(shuffled_ids[:val_size])

    # Validate selection
    assert set(val_ids).issubset(set(train_ids))
    assert not set(val_ids) & set(test_ids)

    for subplot_id in val_ids:

        rows.append({
            "kfold_id": fold_id,
            "subplot_id": subplot_id
        })

    print(
        f"Fold {fold_id}: "
        f"train={len(train_ids) - len(val_ids)}, "
        f"val={len(val_ids)}, "
        f"test={len(test_ids)}"
    )

# Save validation IDs
val_metadata = pd.DataFrame(rows)

val_metadata.to_csv(
    DATA / "val_ids.csv",
    index=False
)

print("\nValidation IDs saved successfully!")
print("Total rows:", len(val_metadata))