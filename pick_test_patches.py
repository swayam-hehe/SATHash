"""
pick_test_patches.py
--------------------
Picks 20 real BigEarthNet validation patches covering diverse land-cover types
and copies them to a folder you can drag-and-drop into the Streamlit app.

These patches ARE in metadata.parquet, so the green/red label-match
badges in Streamlit will work correctly — unlike the synthetic Indian patches.

Run this once from any folder. Edit VAL_PATH if needed.
"""

import os, shutil, random, json
import pandas as pd

# ── Paths — edit if yours differ ──────────────────────────────────────────────
VAL_PATH  = r"D:\Projects\others\image-hashing\dataset\big-earth-net\BigEarthNet-S2\validation"
META_PATH = r"D:\Projects\others\image-hashing\dataset\big-earth-net\metadata.parquet"
OUT_DIR   = r"D:\Projects\others\image-hashing\streamlit_test_patches"
# ─────────────────────────────────────────────────────────────────────────────

os.makedirs(OUT_DIR, exist_ok=True)

# Load metadata to find patches by land-cover label
print("Loading metadata...")
meta = pd.read_parquet(META_PATH)

# Keep only validation split
val_meta = meta[meta["split"] == "validation"].copy()
print(f"Validation patches in metadata: {len(val_meta):,}")

# Build label → list of patch_ids mapping
label_to_patches = {}
for _, row in val_meta.iterrows():
    for lbl in row["labels"]:
        lbl = str(lbl).strip()
        label_to_patches.setdefault(lbl, []).append(str(row["patch_id"]).strip())

# Target labels — pick one patch per land-cover type for diversity
target_labels = [
    "Arable land",
    "Broad-leaved forest",
    "Coniferous forest",
    "Mixed forest",
    "Urban fabric",
    "Industrial or commercial units",
    "Pastures",
    "Complex cultivation patterns",
    "Land principally occupied by agriculture, with significant areas of natural vegetation",
    "Transitional woodland, shrub",
    "Inland waters",
    "Inland wetlands",
    "Natural grassland",
    "Moors and heathland",
    "Beaches, dunes, sands",
    "Coastal wetlands",
    "Sclerophyllous vegetation",
    "Permanently irrigated land",
    "Rice fields",
    "Vineyards",
]

copied  = []
missing = []

random.seed(42)

print(f"\nPicking one patch per land-cover type...")
print(f"{'Land cover':<55s} {'Patch ID':<50s} {'Status'}")
print("-" * 120)
