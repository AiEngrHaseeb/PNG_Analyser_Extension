"""Step 1: load the feature table, clean the labels and prepare the 59 PNG features."""
import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# The 59 PNG features from the thesis: 47 numeric + 12 categorical.
NUMERIC = [
    # basic PNG structure (9)
    "has_gama", "has_iccp", "has_sbit", "has_itxt", "has_exif", "has_phys",
    "Max", "Total IDAT chunks", "Average size",
    # metadata (20)
    "pHYs_x", "pHYs_y", "phys_unit_code", "gamma", "srgb_intent",
    "chrm_white_x", "chrm_white_y", "chrm_red_x", "chrm_red_y",
    "chrm_green_x", "chrm_green_y", "chrm_blue_x", "chrm_blue_y",
    "icc_profile_size", "icc_version_major", "icc_version_minor",
    "icc_rendering_intent", "icc_illuminant_x", "icc_illuminant_y", "icc_illuminant_z",
    # encoding (18)
    "bit_depth", "png_color_type", "interlace", "idat_median_size", "idat_size_cv",
    "idat_mode_size", "idat_mode_fraction", "idat_last_previous_ratio",
    "idat_compressed_raw_ratio", "filter_transition_rate", "filter_entropy_bits",
    "zlib_window_bits", "zlib_flevel", "filter_0_fraction", "filter_1_fraction",
    "filter_2_fraction", "filter_3_fraction", "filter_4_fraction",
]
CATEGORICAL = [
    "icc_profile_name", "icc_description", "icc_cmm", "icc_device_class",
    "icc_color_space", "icc_pcs", "icc_primary_platform", "icc_device_manufacturer",
    "icc_device_model", "icc_creator", "png_software", "chunk_order_normalized",
]

# Browser platform -> one of 4 OS groups. macOS, iPhone and iPad are one Apple group.
OS_GROUPS = {
    "Win32": "windows",
    "MacIntel": "apple_os", "iPhone": "apple_os", "iPad": "apple_os",
    "Linux armv81": "android",
    "Linux x86_64": "linux",
}

# Reported model name -> plain brand name. The first match wins.
BRAND_RULES = [
    ("motorola", r"motorola|\bmoto\b"),
    ("lenovo", r"lenovo|think\s?pa[dg]|idea\s?(pad|tab)|\byoga\b|\blegion\b|\bloq\b"),
    ("apple", r"iphone|ipad|macbook"),
    ("dell", r"\bdell\b|inspiron|precision|latitude|\bxps\b"),
    ("hp", r"\bhp\b|pavilion|probook|elitebook|z\s?book"),
    ("asus", r"\basus\b|\brog\b|vivobook|zenbook"),
    ("msi", r"\bmsi\b|prestige \d+"),
    ("microsoft", r"surface"),
    ("huawei", r"huawei|matebook"),
    ("xiaomi", r"xiaomi|redmi"),
    ("samsung", r"samsung|galaxy"),
    ("google", r"\bpixel\b"),
    ("schenker", r"schenker"),
]


def clean_brand(original_label, model_name):
    """Use the brand named in the model text; otherwise keep the original label."""
    text = str(model_name).strip().lower()
    for brand, pattern in BRAND_RULES:
        if re.search(pattern, text):
            return brand
    label = str(original_label).strip().lower().replace("custom.pc", "custom_pc")
    return "unknown" if label == "else" else label


def load_data(path):
    """Return one row per submission (its full screenshot) with clean OS and brand labels."""
    df = pd.read_csv(path)
    df = df[df["capture_type"] == "full"].reset_index(drop=True)

    df["label_original"] = df["label_manufacturer"].str.strip().str.lower()
    df["brand"] = [clean_brand(l, m) for l, m in zip(df["label_original"], df["label_model"])]
    df["os_group"] = df["platform"].map(OS_GROUPS)
    if df["os_group"].isna().any():
        raise ValueError(f"Unknown platform: {df.loc[df['os_group'].isna(), 'platform'].unique()}")

    df[NUMERIC] = df[NUMERIC].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    df[CATEGORICAL] = df[CATEGORICAL].astype(object).where(df[CATEGORICAL].notna(), np.nan)
    return df


def build_features(df):
    """Turn the 59 features into numbers. Labels are never used here."""
    numeric = make_pipeline(
        SimpleImputer(strategy="constant", fill_value=-1, keep_empty_features=True),  # -1 = missing
        StandardScaler(),
    )
    categorical = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="NA", keep_empty_features=True),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )
    pipeline = make_pipeline(
        ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)]),
        PCA(n_components=0.9, random_state=0),  # keep 90% of the variance
    )
    return pipeline.fit_transform(df[NUMERIC + CATEGORICAL])
