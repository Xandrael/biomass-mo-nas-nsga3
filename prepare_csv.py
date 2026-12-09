from pathlib import Path
import numpy as np
import pandas as pd


"""Combine biomass measurements, soil types and cross-validation splits.

Inputs : dataframe_dry_season_biomass.csv,
         data_split_train_test_5folds_10repeats.csv.
Output : metadata.csv with subplot IDs, plot IDs, soil types,
         biomass values, fold IDs and train/test assignments.
"""


DATA = Path(__file__).resolve().parent / "data"

EXCLUDED_IDS = [24, 210]

# Load files
biomass = pd.read_csv(
    DATA / "dataframe_dry_season_biomass.csv"
)

splits = pd.read_csv(
    DATA / "data_split_train_test_5folds_10repeats.csv"
)

with np.load(DATA / "patches_final.npz") as data:
    ids = data["ids"]
    y = data["y"]


# Rename ID column
splits = splits.rename(
    columns={"biomass_sample_id": "subplot_id"}
)


# Exclude unavailable subplots
biomass = biomass[
    ~biomass["subplot_id"].isin(EXCLUDED_IDS)
].copy()

splits = splits[
    ~splits["subplot_id"].isin(EXCLUDED_IDS)
].copy()


# Remove repeat_id
assert splits["repeat_id"].eq(1).all(), (
    "Unexpected repeat_id values"
)

splits = splits.drop(columns=["repeat_id"])


# Normalize role names
splits["role"] = (
    splits["role"].str.strip().str.lower()
)


# Validate IDs
# Validate IDs
npz_ids = set(ids.tolist())
biomass_ids = set(biomass["subplot_id"])
split_ids = set(splits["subplot_id"])

print("\n========== ID VALIDATION ==========")

print("NPZ samples:", len(ids))
print("NPZ unique IDs:", len(npz_ids))

print("Biomass CSV rows:", len(biomass))
print("Biomass CSV unique IDs:", len(biomass_ids))

print("Split CSV rows:", len(splits))
print("Split CSV unique IDs:", len(split_ids))

print("\nID data types:")
print("NPZ:", ids.dtype)
print("Biomass CSV:", biomass["subplot_id"].dtype)
print("Split CSV:", splits["subplot_id"].dtype)

print("\nIDs in NPZ but not in biomass CSV:")
print(npz_ids - biomass_ids)

print("\nIDs in biomass CSV but not in NPZ:")
print(biomass_ids - npz_ids)

print("\nIDs in NPZ but not in split CSV:")
print(npz_ids - split_ids)

print("\nIDs in split CSV but not in NPZ:")
print(split_ids - npz_ids)

print("\nDuplicate biomass IDs:")
print(
    biomass[
        biomass.duplicated("subplot_id", keep=False)
    ]
)

assert biomass["subplot_id"].is_unique
assert biomass_ids == npz_ids
assert split_ids == npz_ids

# Merge CSV files
metadata = splits.merge(
    biomass,
    on="subplot_id",
    how="left",
    validate="many_to_one"
)


# Reorder columns
metadata = metadata[
    [
        "subplot_id",
        "plot_id",
        "soil",
        "biomass_dry_weight_g_m2",
        "kfold_id",
        "role"
    ]
]


# Check missing values
assert not metadata.isna().any().any(), (
    "Missing values in metadata"
)


# Compare biomass values in CSV and NPZ
csv_y = (
    biomass.set_index("subplot_id")
    .loc[ids, "biomass_dry_weight_g_m2"]
    .to_numpy(dtype=np.float64)
)

assert np.isfinite(y).all(), (
    "Invalid biomass targets"
)

assert np.allclose(
    y, csv_y, rtol=1e-5, atol=1e-5
), "Biomass values do not match"


# Check duplicate assignments
duplicates = metadata[
    metadata.duplicated(
        subset=["subplot_id", "kfold_id", "role"],
        keep=False
    )
]

print("\nDuplicate assignments:", len(duplicates))

if not duplicates.empty:
    print(duplicates.head(20))


# Check overlap between roles
role_counts = metadata.groupby(
    ["subplot_id", "kfold_id"]
)["role"].nunique()

conflicts = role_counts[role_counts > 1]

print("\nConflicting role assignments:", len(conflicts))

if not conflicts.empty:
    print(conflicts.head(20))


# Sort metadata
metadata = metadata.sort_values(
    ["kfold_id", "subplot_id", "role"]
).reset_index(drop=True)


# Save metadata
metadata.to_csv(
    DATA / "metadata.csv",
    index=False
)


# Summary
print("\n========== METADATA SUMMARY ==========")

print("Total rows:", len(metadata))
print("Unique subplots:", metadata["subplot_id"].nunique())
print("Unique plots:", metadata["plot_id"].nunique())
print("Excluded IDs:", EXCLUDED_IDS)

print("\nFolds:")
print(metadata["kfold_id"].unique())

print("\nRoles:")
print(metadata["role"].unique())

print("\nSoil types:")
print(biomass["soil"].value_counts())

print("\nBiomass statistics:")
print(biomass["biomass_dry_weight_g_m2"].describe())

print("\nSplit distribution:")
print(
    metadata.groupby(["kfold_id", "role"])
    .size()
    .unstack(fill_value=0)
)

print("\nUnique samples per fold and role:")
print(
    metadata.groupby(["kfold_id", "role"])
    ["subplot_id"]
    .nunique()
    .unstack(fill_value=0)
)

print("\nSaved to:", DATA / "metadata.csv")