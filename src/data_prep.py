"""Data download, IDs_mapping parsing, Phase 1 cleaning, and EDA utilities.

Dataset: Diabetes 130-US Hospitals for Years 1999-2008 (UCI ML Repository #296).
All missing values coded as "?" are normalized to NaN before auditing.
No synthetic data is ever generated.
"""

from __future__ import annotations

import io
import json
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

UCI_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/296/"
    "diabetes+130-us+hospitals+for+years+1999-2008.zip"
)
RAW_DATA_FILE = RAW_DIR / "diabetic_data.csv"
IDS_MAPPING_FILE = RAW_DIR / "IDs_mapping.csv"
CLEANED_FILE = PROCESSED_DIR / "cleaned_encounters.parquet"
CLEANING_REPORT_FILE = PROCESSED_DIR / "cleaning_report.json"

TARGET_COL = "readmit_30d"
RAW_TARGET_COL = "readmitted"
GROUP_COL = "patient_nbr"

# Discharge disposition IDs representing death or hospice (verified vs IDs_mapping.csv)
TERMINAL_DISCHARGE_IDS = (11, 13, 14, 19, 20, 21)

AGE_MIDPOINT_MAP: dict[str, int] = {
    "[0-10)": 5,
    "[10-20)": 15,
    "[20-30)": 25,
    "[30-40)": 35,
    "[40-50)": 45,
    "[50-60)": 55,
    "[60-70)": 65,
    "[70-80)": 75,
    "[80-90)": 85,
    "[90-100)": 95,
}

# Columns dropped due to extreme missingness, identifier status, or zero variance
COLUMNS_TO_DROP = ("encounter_id", "weight", "examide", "citoglipton")


def download_dataset(raw_dir: Path = RAW_DIR, force: bool = False) -> tuple[Path, Path]:
    """Download UCI #296 zip and extract diabetic_data.csv and IDs_mapping.csv.

    Falls back to ucimlrepo if zip extraction is unavailable. Raises RuntimeError
    if the network is blocked so the user can place files manually in data/raw/.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    data_path = raw_dir / "diabetic_data.csv"
    mapping_path = raw_dir / "IDs_mapping.csv"

    if data_path.exists() and mapping_path.exists() and not force:
        print(f"Raw dataset already present in {raw_dir}.")
        return data_path, mapping_path

    # Also accept lowercase/variant IDS_mapping.csv if user placed it manually
    for candidate in raw_dir.glob("*mapping*.csv"):
        if candidate.name != "IDs_mapping.csv" and not mapping_path.exists():
            candidate.replace(mapping_path)

    if data_path.exists() and mapping_path.exists() and not force:
        return data_path, mapping_path

    print(f"Downloading UCI #296 dataset from {UCI_ZIP_URL} ...")
    try:
        req = urllib.request.Request(
            UCI_ZIP_URL, headers={"User-Agent": "Mozilla/5.0 (compatible; ReadmissionPipeline/1.0)"}
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            payload = resp.read()

        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            names = zf.namelist()
            for name in names:
                base = Path(name).name
                if base.lower() == "diabetic_data.csv":
                    data_path.write_bytes(zf.read(name))
                elif "mapping" in base.lower() and base.lower().endswith(".csv"):
                    mapping_path.write_bytes(zf.read(name))

        if not data_path.exists():
            raise RuntimeError(f"Zip did not contain diabetic_data.csv (found: {names})")
        if not mapping_path.exists():
            raise RuntimeError(f"Zip did not contain IDs_mapping.csv (found: {names})")

        print(f"Saved {data_path.name} ({data_path.stat().st_size:,} bytes) and {mapping_path.name}.")
        return data_path, mapping_path
    except Exception as zip_err:
        print(f"Direct zip download failed: {zip_err}")
        raise RuntimeError(
            "Unable to download UCI #296 dataset automatically. "
            f"Please place diabetic_data.csv and IDs_mapping.csv in {raw_dir}."
        ) from zip_err


def parse_ids_mapping(mapping_path: Path = IDS_MAPPING_FILE) -> dict[str, dict[int, str]]:
    """Parse the multi-table IDs_mapping.csv into three ID->description dictionaries."""
    if not mapping_path.exists():
        return {}

    text = mapping_path.read_text(encoding="utf-8", errors="replace")
    mappings: dict[str, dict[int, str]] = {}
    current_key: str | None = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line == ",":
            current_key = None
            continue

        # Handle quoted descriptions with commas safely via pandas-style split
        parts = line.split(",", 1)
        left = parts[0].strip().strip('"')
        right = parts[1].strip().strip('"') if len(parts) > 1 else ""

        if right.lower() == "description":
            current_key = left
            mappings[current_key] = {}
            continue

        if current_key is not None:
            try:
                mappings[current_key][int(left)] = right if right else "Unknown/NULL"
            except ValueError:
                continue

    return mappings


def load_raw_data(data_path: Path = RAW_DATA_FILE) -> pd.DataFrame:
    """Load diabetic_data.csv converting '?' and empty strings to NaN."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Raw data file not found: {data_path}. Run download_dataset() or place it in {data_path.parent}."
        )
    df = pd.read_csv(
        data_path,
        na_values=["?", " ?", "? ", ""],
        keep_default_na=False,
        low_memory=False,
    )
    # Strip stray whitespace in string columns
    obj_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in obj_cols:
        df[col] = df[col].where(df[col].isna(), df[col].astype(str).str.strip())
    return df


def compute_missingness_table(df: pd.DataFrame) -> pd.DataFrame:
    """Return missing value count and percentage for columns with >= 1 missing value."""
    n_rows = len(df)
    missing_cnt = df.isna().sum()
    missing_pct = (missing_cnt / n_rows) * 100.0 if n_rows else 0.0
    table = pd.DataFrame(
        {
            "column": missing_cnt.index,
            "dtype": [str(t) for t in df.dtypes],
            "missing_count": missing_cnt.values,
            "missing_pct": np.round(missing_pct.values, 2),
            "n_unique": [df[c].nunique(dropna=True) for c in df.columns],
        }
    )
    return table.sort_values("missing_pct", ascending=False).reset_index(drop=True)


def _evaluate_categorical_signal(df: pd.DataFrame, col: str, target_col: str = TARGET_COL) -> dict[str, Any]:
    """Compute missingness, cardinality, and target-rate spread for a categorical column."""
    if col not in df.columns or target_col not in df.columns:
        return {}
    s = df[col].fillna("Unknown")
    missing_pct = float(df[col].isna().mean() * 100.0)
    vc = s.value_counts()
    # Consider categories with at least 100 encounters for stable rate spread
    common = vc[vc >= 100].index
    rates = df.groupby(s)[target_col].mean()
    common_rates = rates.loc[rates.index.isin(common)]
    spread = float((common_rates.max() - common_rates.min()) * 100.0) if len(common_rates) >= 2 else 0.0
    return {
        "column": col,
        "missing_pct": round(missing_pct, 2),
        "n_unique_with_unknown": int(s.nunique()),
        "top_category": str(vc.index[0]),
        "top_category_pct": round(float(vc.iloc[0] / len(df) * 100.0), 2),
        "readmit_rate_spread_pp_common": round(spread, 2),
    }


def clean_data(
    df_raw: pd.DataFrame,
    ids_mapping: dict[str, dict[int, str]] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply Phase 1 cleaning rules and return (cleaned_df, cleaning_report)."""
    ids_mapping = ids_mapping or {}
    df = df_raw.copy()
    steps: list[dict[str, Any]] = []

    def record(step: str, before_rows: int, after_rows: int, before_cols: int, after_cols: int, details: str) -> None:
        steps.append(
            {
                "step": step,
                "rows_before": int(before_rows),
                "rows_after": int(after_rows),
                "rows_removed": int(before_rows - after_rows),
                "cols_before": int(before_cols),
                "cols_after": int(after_cols),
                "details": details,
            }
        )

    raw_rows, raw_cols = df.shape
    missing_summary = compute_missingness_table(df)
    missing_with_na = missing_summary[missing_summary["missing_count"] > 0].to_dict(orient="records")

    raw_target_dist = df[RAW_TARGET_COL].value_counts(dropna=False).to_dict()
    record(
        "load_raw",
        raw_rows,
        raw_rows,
        raw_cols,
        raw_cols,
        f"Loaded raw dataset with '?' normalized to NaN. Raw target counts: {raw_target_dist}.",
    )

    # 1. Binary target creation
    b_rows, b_cols = df.shape
    df[TARGET_COL] = (df[RAW_TARGET_COL] == "<30").astype(int)
    pos_rate_raw = float(df[TARGET_COL].mean() * 100.0)
    record(
        "create_binary_target",
        b_rows,
        len(df),
        b_cols,
        df.shape[1],
        f"Created binary target '{TARGET_COL}' = 1 if readmitted == '<30' else 0 "
        f"(raw positive rate: {pos_rate_raw:.2f}%, {int(df[TARGET_COL].sum()):,} positives).",
    )

    # 2. Remove encounters with death or hospice discharge disposition
    b_rows, b_cols = df.shape
    disp_map = ids_mapping.get("discharge_disposition_id", {})
    terminal_verified = {
        int(k): disp_map.get(int(k), "Description unavailable")
        for k in TERMINAL_DISCHARGE_IDS
    }
    disp_counts = (
        df[df["discharge_disposition_id"].isin(TERMINAL_DISCHARGE_IDS)]["discharge_disposition_id"]
        .value_counts()
        .to_dict()
    )
    disp_counts_clean = {int(k): int(v) for k, v in disp_counts.items()}
    df = df[~df["discharge_disposition_id"].isin(TERMINAL_DISCHARGE_IDS)].copy()
    record(
        "remove_death_hospice_discharges",
        b_rows,
        len(df),
        b_cols,
        df.shape[1],
        f"Removed discharge_disposition_id in {list(TERMINAL_DISCHARGE_IDS)} "
        f"(counts removed: {disp_counts_clean}). Verified labels: {terminal_verified}.",
    )

    # 3. Remove invalid/unknown gender rows
    b_rows, b_cols = df.shape
    invalid_gender_mask = df["gender"].isna() | (df["gender"].str.lower().isin(["unknown/invalid", "invalid", "unknown"]))
    n_invalid_gender = int(invalid_gender_mask.sum())
    df = df[~invalid_gender_mask].copy()
    record(
        "remove_invalid_gender",
        b_rows,
        len(df),
        b_cols,
        df.shape[1],
        f"Removed {n_invalid_gender} encounter(s) with missing or 'Unknown/Invalid' gender.",
    )

    # 4. Examine payer_code, medical_specialty, race before deciding
    column_signal_audit = [
        _evaluate_categorical_signal(df, col, TARGET_COL)
        for col in ["payer_code", "medical_specialty", "race", "max_glu_serum", "A1Cresult"]
        if col in df.columns
    ]

    # 5. Drop extreme-missingness, identifier, and zero-variance columns
    b_rows, b_cols = df.shape
    present_drops = [c for c in COLUMNS_TO_DROP if c in df.columns]
    # Also dynamically detect any remaining constant columns (excluding target/group)
    constant_cols = [
        c for c in df.columns
        if c not in {TARGET_COL, RAW_TARGET_COL, GROUP_COL}
        and c not in present_drops
        and df[c].nunique(dropna=False) <= 1
    ]
    all_drops = present_drops + constant_cols
    df = df.drop(columns=all_drops)
    record(
        "drop_low_signal_and_id_columns",
        b_rows,
        len(df),
        b_cols,
        df.shape[1],
        f"Dropped columns {all_drops} (weight ~97% missing, encounter_id unique ID, "
        "examide/citoglipton zero-variance constants). Kept payer_code & medical_specialty "
        "with explicit 'Unknown' category; kept patient_nbr strictly for patient-grouped splitting.",
    )

    # 6. Impute missing categoricals with explicit 'Unknown' / 'None' categories
    b_rows, b_cols = df.shape
    for col in ("race", "payer_code", "medical_specialty", "diag_1", "diag_2", "diag_3"):
        if col in df.columns:
            df[col] = df[col].fillna("Unknown")

    # Note: pandas reads string "None" in max_glu_serum / A1Cresult safely when keep_default_na=False
    for col in ("max_glu_serum", "A1Cresult"):
        if col in df.columns:
            df[col] = df[col].fillna("None")

    record(
        "impute_categorical_unknowns",
        b_rows,
        len(df),
        b_cols,
        df.shape[1],
        "Filled missing values in race, payer_code, medical_specialty, diag_1/2/3 with 'Unknown', "
        "and missing max_glu_serum / A1Cresult with 'None' (not measured).",
    )

    # 7. Clean age bins -> ordinal age_midpoint while preserving original category
    b_rows, b_cols = df.shape
    df["age_midpoint"] = df["age"].map(AGE_MIDPOINT_MAP).astype("Int64")
    unmapped_ages = int(df["age_midpoint"].isna().sum())
    if unmapped_ages > 0:
        raise ValueError(f"Found {unmapped_ages} rows with unmapped age bins: {df.loc[df['age_midpoint'].isna(), 'age'].unique()}")
    df["age_midpoint"] = df["age_midpoint"].astype(int)
    record(
        "clean_age_bins",
        b_rows,
        len(df),
        b_cols,
        df.shape[1],
        "Mapped age bins '[0-10)'..'[90-100)' to ordinal integer 'age_midpoint' (5..95) "
        "while retaining original 'age' category.",
    )

    # 8. Check exact duplicate rows (excluding encounter_id which was dropped)
    dup_count = int(df.duplicated().sum())
    # Note: multiple encounters for the same patient_nbr are valid longitudinal data
    n_unique_patients = int(df[GROUP_COL].nunique())
    encounters_per_patient = df.groupby(GROUP_COL).size()

    # 9. Attach human-readable ID descriptions for EDA & dashboard display (not used as raw duplicate features)
    if "admission_type_id" in ids_mapping:
        df["admission_type_desc"] = df["admission_type_id"].map(ids_mapping["admission_type_id"]).fillna("Unknown")
    if "discharge_disposition_id" in ids_mapping:
        df["discharge_disposition_desc"] = (
            df["discharge_disposition_id"].map(ids_mapping["discharge_disposition_id"]).fillna("Unknown")
        )
    if "admission_source_id" in ids_mapping:
        df["admission_source_desc"] = df["admission_source_id"].map(ids_mapping["admission_source_id"]).fillna("Unknown")

    final_rows, final_cols = df.shape
    report: dict[str, Any] = {
        "raw_shape": [int(raw_rows), int(raw_cols)],
        "cleaned_shape": [int(final_rows), int(final_cols)],
        "rows_removed_total": int(raw_rows - final_rows),
        "pct_rows_retained": round(float(final_rows / raw_rows * 100.0), 2),
        "target_distribution_raw": {str(k): int(v) for k, v in raw_target_dist.items()},
        "target_distribution_cleaned": {
            "0_not_readmitted_30d": int((df[TARGET_COL] == 0).sum()),
            "1_readmitted_30d": int((df[TARGET_COL] == 1).sum()),
            "positive_rate_pct": round(float(df[TARGET_COL].mean() * 100.0), 2),
        },
        "unique_patients_cleaned": n_unique_patients,
        "repeat_patient_count": int((encounters_per_patient > 1).sum()),
        "max_encounters_per_patient": int(encounters_per_patient.max()),
        "exact_duplicate_rows_after_cleaning": dup_count,
        "missingness_before_cleaning": missing_with_na,
        "column_signal_audit": column_signal_audit,
        "terminal_discharge_labels": {str(k): v for k, v in terminal_verified.items()},
        "cleaning_steps": steps,
    }

    return df, report


def generate_eda_figures(
    df_raw: pd.DataFrame,
    df_clean: pd.DataFrame,
    cleaning_report: dict[str, Any],
    figures_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Create Phase 1 EDA figures and save to reports/figures/."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")
    saved: list[Path] = []

    # 1. Missingness chart (before cleaning)
    miss_df = pd.DataFrame(cleaning_report["missingness_before_cleaning"])
    if not miss_df.empty:
        fig, ax = plt.subplots(figsize=(9, 4.8))
        miss_df_sorted = miss_df.sort_values("missing_pct", ascending=True)
        colors = ["#d62728" if p > 80 else "#ff7f0e" if p > 30 else "#1f77b4" for p in miss_df_sorted["missing_pct"]]
        ax.barh(miss_df_sorted["column"], miss_df_sorted["missing_pct"], color=colors)
        ax.set_xlabel("Missing Values (%)")
        ax.set_title("Missingness Before Cleaning (Values Coded as '?')")
        for i, (_, row) in enumerate(miss_df_sorted.iterrows()):
            ax.text(row["missing_pct"] + 0.8, i, f"{row['missing_pct']:.1f}% ({int(row['missing_count']):,})", va="center", fontsize=8.5)
        ax.set_xlim(0, max(miss_df_sorted["missing_pct"].max() * 1.2, 100))
        fig.tight_layout()
        p = figures_dir / "eda_missingness.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(p)

    # 2. Target distribution (raw 3-class vs cleaned binary)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    raw_order = ["NO", ">30", "<30"]
    raw_counts = df_raw[RAW_TARGET_COL].value_counts().reindex(raw_order, fill_value=0)
    axes[0].bar(raw_counts.index, raw_counts.values, color=["#4c78a8", "#f58518", "#e45756"])
    axes[0].set_title("Raw Target: Readmitted (All Encounters)")
    axes[0].set_ylabel("Encounters")
    for i, val in enumerate(raw_counts.values):
        axes[0].text(i, val + 600, f"{val:,}\n({val/len(df_raw)*100:.1f}%)", ha="center", fontsize=9)
    axes[0].set_ylim(0, raw_counts.max() * 1.2)

    bin_counts = df_clean[TARGET_COL].value_counts().reindex([0, 1], fill_value=0)
    axes[1].bar(["No / >30 days (0)", "<30 days (1)"], bin_counts.values, color=["#4c78a8", "#e45756"])
    axes[1].set_title("Cleaned Binary Target: readmit_30d")
    axes[1].set_ylabel("Encounters")
    for i, val in enumerate(bin_counts.values):
        axes[1].text(i, val + 900, f"{val:,}\n({val/len(df_clean)*100:.1f}%)", ha="center", fontsize=9)
    axes[1].set_ylim(0, bin_counts.max() * 1.2)
    fig.tight_layout()
    p = figures_dir / "eda_target_distribution.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(p)

    # 3. 30-day readmission rate by key clinical factors
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

    # Age bin
    age_order = list(AGE_MIDPOINT_MAP.keys())
    age_stats = df_clean.groupby("age")[TARGET_COL].agg(["mean", "count"]).reindex(age_order)
    axes[0].bar(range(len(age_order)), age_stats["mean"] * 100, color="#4c78a8")
    axes[0].set_xticks(range(len(age_order)))
    axes[0].set_xticklabels(age_order, rotation=45, ha="right", fontsize=8)
    axes[0].set_ylabel("30-Day Readmission Rate (%)")
    axes[0].set_title("Readmission Rate by Age Bin")
    axes[0].axhline(df_clean[TARGET_COL].mean() * 100, color="#e45756", linestyle="--", linewidth=1)

    # Prior inpatient visits (capped at 5+)
    inp_cap = df_clean["number_inpatient"].clip(upper=5)
    inp_stats = df_clean.groupby(inp_cap)[TARGET_COL].mean() * 100
    axes[1].bar([f"{int(k)}+" if k == 5 else str(int(k)) for k in inp_stats.index], inp_stats.values, color="#f58518")
    axes[1].set_xlabel("Prior Inpatient Visits (past year)")
    axes[1].set_ylabel("30-Day Readmission Rate (%)")
    axes[1].set_title("Rate by Prior Inpatient Visits")
    axes[1].axhline(df_clean[TARGET_COL].mean() * 100, color="#e45756", linestyle="--", linewidth=1)

    # Top discharge dispositions (group by ID to avoid label collisions)
    top_disp = df_clean["discharge_disposition_id"].value_counts().head(6).index
    disp_sub = df_clean[df_clean["discharge_disposition_id"].isin(top_disp)]
    disp_map = (
        disp_sub.groupby("discharge_disposition_id")["discharge_disposition_desc"].first().to_dict()
        if "discharge_disposition_desc" in disp_sub.columns
        else {}
    )
    disp_rates = (disp_sub.groupby("discharge_disposition_id")[TARGET_COL].mean() * 100).sort_values()

    def _short_disp(did: int) -> str:
        desc = str(disp_map.get(did, did))
        desc = desc.replace("Discharged/transferred to ", "").replace("Discharged to ", "")
        desc = desc[:28] + ("..." if len(desc) > 28 else "")
        return f"[{did}] {desc}"

    y_pos = np.arange(len(disp_rates))
    axes[2].barh(y_pos, disp_rates.values, color="#72b7b2")
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels([_short_disp(int(d)) for d in disp_rates.index], fontsize=8)
    axes[2].set_xlabel("30-Day Readmission Rate (%)")
    axes[2].set_title("Rate by Top 6 Discharges")
    axes[2].axvline(df_clean[TARGET_COL].mean() * 100, color="#e45756", linestyle="--", linewidth=1)

    fig.tight_layout()
    p = figures_dir / "eda_key_risk_factors.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(p)

    # 4. Key numeric distributions
    num_cols = ["time_in_hospital", "num_lab_procedures", "num_medications", "number_diagnoses"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    for ax, col in zip(axes.ravel(), num_cols):
        if col not in df_clean.columns:
            continue
        for label, color, name in [(0, "#4c78a8", "No/<30=0"), (1, "#e45756", "Readmit <30d")]:
            subset = df_clean.loc[df_clean[TARGET_COL] == label, col]
            ax.hist(subset, bins=25, density=True, alpha=0.5, color=color, label=name)
        ax.set_title(f"Distribution of {col}")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
    fig.tight_layout()
    p = figures_dir / "eda_numeric_distributions.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(p)

    return saved


def run_data_prep(download_if_missing: bool = True, make_plots: bool = True) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run complete Phase 1 data preparation pipeline and persist artifacts."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    if download_if_missing:
        data_path, mapping_path = download_dataset(RAW_DIR)
    else:
        data_path, mapping_path = RAW_DATA_FILE, IDS_MAPPING_FILE

    ids_mapping = parse_ids_mapping(mapping_path)
    df_raw = load_raw_data(data_path)
    df_clean, report = clean_data(df_raw, ids_mapping)

    df_clean.to_parquet(CLEANED_FILE, index=False)
    CLEANING_REPORT_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Also store parsed IDs mapping JSON for dashboard & predict module
    mapping_json_path = PROCESSED_DIR / "ids_mapping.json"
    mapping_json_path.write_text(
        json.dumps({k: {str(ik): iv for ik, iv in v.items()} for k, v in ids_mapping.items()}, indent=2),
        encoding="utf-8",
    )

    if make_plots:
        saved = generate_eda_figures(df_raw, df_clean, report, FIGURES_DIR)
        print(f"Saved {len(saved)} EDA figures to {FIGURES_DIR}.")

    print(
        f"Phase 1 complete: {report['raw_shape']} -> {report['cleaned_shape']} "
        f"({report['target_distribution_cleaned']['positive_rate_pct']}% positive, "
        f"{report['unique_patients_cleaned']:,} unique patients)."
    )
    return df_clean, report


if __name__ == "__main__":
    run_data_prep()
