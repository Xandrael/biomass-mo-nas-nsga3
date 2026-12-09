"""Extract one aligned multi-band patch per biomass subplot.

Inputs : MS mosaic (5 cm), CHM (5 cm), optional RGB orthomosaic (0.9 cm),
         subplot polygons (shp), biomass table (xlsx).
Output : patches.npz with X (N,H,W,C), y (N,), ids (N,), band names,
         plus a per-subplot summary CSV.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.windows import from_bounds
from rasterio.enums import Resampling

# ---------------- paths ----------------
#MS = "data/drone_data_kapiti/Plot_14_shared_dataset/plot_14_MS_uncalib.tif"
#CHM = "data/drone_data_kapiti/Plot_14_shared_dataset/plot_14_CHM_clean.tif"
#RGB = "data/drone_data_kapiti/Plot_14_shared_dataset/orthomosaic_plot_14.tif"  # e.g. "orthomosaic_plot_1.tif"; None = skip
#SHP = "data/drone_data_kapiti/Plot_14_shared_dataset/subplots_14.shp"
#XLSX = "data/drone_data_kapiti/Plot_14_shared_dataset/plot_14_subplot_biomass.xlsx"
#OUT = "data/drone_data_kapiti/Plot_14_shared_dataset/patches14.npz"

RES = 0.05      # target pixel size (m)
PATCH = 24      # patch size in px -> 1.2 m; subplot is 0.5 m (~10 px), rest is context
ALPHA_MIN = 1   # alpha >= this counts as valid


def read_patch(path, cx, cy, bands, size, res, resampling, out_dtype="float32"):
    """Read a size x size patch centred on (cx, cy) on a grid of `res` metres.
    Reads straight from the source with resampling -> no full-raster warp needed.
    Pixels outside the raster are returned as NaN."""
    half = size * res / 2
    with rasterio.open(path) as src:
        win = from_bounds(cx - half, cy - half, cx + half, cy + half, src.transform)
        arr = src.read(
            bands, window=win, out_shape=(len(bands), size, size),
            resampling=resampling, boundless=True, fill_value=0,
        ).astype(out_dtype)
        nodata = src.nodata
    if nodata is not None:
        arr[arr == nodata] = np.nan
    return arr


def main(plot_id):
    # ---------------- paths ----------------
    BASE = f"data/drone_data_kapiti/Plot_{plot_id}_shared_dataset"

    MS = f"{BASE}/plot_{plot_id}_MS_uncalib.tif"
    CHM = f"{BASE}/plot_{plot_id}_CHM_clean.tif"
    RGB = f"{BASE}/orthomosaic_plot_{plot_id}.tif"
    SHP = f"{BASE}/subplots_{plot_id}.shp"
    XLSX = f"{BASE}/plot_{plot_id}_subplot_biomass.xlsx"


    OUT_DIR = Path("data/patches")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT = OUT_DIR / f"patches{plot_id}.npz"

    # ---- labels: drop the notes rows at the bottom of the sheet ----
    df = pd.read_excel(XLSX)
    df.columns = ["id", "biomass"]
    df["id"] = pd.to_numeric(df["id"], errors="coerce")
    df = df.dropna(subset=["id", "biomass"]).astype({"id": int})

    polys = gpd.read_file(SHP)[["id", "geometry"]]
    polys = polys.merge(df, on="id", how="inner", validate="1:1")
    assert len(polys) == len(df), "id mismatch between shapefile and xlsx"

    with rasterio.open(MS) as r:
        assert polys.crs.to_epsg() == r.crs.to_epsg(), f"CRS mismatch: {polys.crs} vs {r.crs}"

    names = ["Green", "Red", "RedEdge", "NIR", "CHM"]
    X, y, ids, rows = [], [], [], []
    for _, row in polys.iterrows():
        c = row.geometry.centroid
        ms = read_patch(MS, c.x, c.y, [1, 2, 3, 4, 5], PATCH, RES, Resampling.average)
        chm = read_patch(CHM, c.x, c.y, [1], PATCH, RES, Resampling.average)
        valid = ms[4] >= ALPHA_MIN            # alpha band of the MS mosaic
        ms = ms[:4]
        ms[:, ~valid] = np.nan
        layers = [ms, chm]
        if RGB:
            # 0.9 cm -> 5 cm: average-resample down to the common grid
            rgb = read_patch(RGB, c.x, c.y, [1, 2, 3], PATCH, RES, Resampling.average)
            layers.append(rgb)
        patch = np.concatenate(layers, axis=0)  # (C,H,W)
        X.append(np.moveaxis(patch, 0, -1))
        y.append(row.biomass)
        ids.append(row.id)
        rows.append({
            "id": row.id, "biomass": row.biomass,
            "chm_mean": np.nanmean(chm), "nir_mean": np.nanmean(ms[3]),
            "nan_frac": float(np.isnan(patch).mean()),
        })

    if RGB:
        names += ["R", "G", "B"]
    X = np.stack(X)
    y = np.array(y, dtype="float32")
    np.savez(OUT, X=X, y=y, ids=np.array(ids), bands=np.array(names))
    summ = pd.DataFrame(rows).sort_values("id")
    summ.to_csv(f"{BASE}subplot_summary.csv", index=False)
    print(f"X {X.shape}  y {y.shape}  bands {names}")
    print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    n=20

    for plot_id in range(1, n + 1):
        main(plot_id)