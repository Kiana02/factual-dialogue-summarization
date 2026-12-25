
"""Reproducible SAMSum dataset preparation pipeline."""

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import py7zr


# ============================================================
# Configuration
# ============================================================

SEED = 42
SUBSET_SIZES = [1000, 3000]

DATASET_URL = "https://arxiv.org/src/1911.12237v2/anc/corpus.7z"

# Expected SHA-256 checksum of the original archive
DATASET_SHA256 = "a97674c66726f66b98a08ca5e8868fb8af9d4843f2b05c4f839bc5cfe91e8899"

PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_DIR / "data" / "raw"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"
RESULTS_DIR = PROJECT_DIR / "results"


# ============================================================
# Dataset Download and Loading
# ============================================================

def download_dataset():
    """Download, verify, and extract the original SAMSum dataset."""

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    archive_path = RAW_DIR / "corpus.7z"

    # Download the dataset if necessary
    if not archive_path.exists():
        urllib.request.urlretrieve(DATASET_URL, archive_path)
        print("Dataset downloaded successfully.")

    # Verify the archive checksum before extraction
    actual_checksum = hashlib.sha256(
        archive_path.read_bytes()
    ).hexdigest()

    if actual_checksum != DATASET_SHA256:
        raise ValueError("Dataset checksum mismatch.")

    print("Dataset checksum verification passed.")

    # Extract the verified dataset archive
    with py7zr.SevenZipFile(archive_path, mode="r") as archive:
        archive.extractall(path=RAW_DIR)


def load_dataset():
    """Load the official dataset splits."""

    return {
        "train": pd.read_json(RAW_DIR / "train.json"),
        "validation": pd.read_json(RAW_DIR / "val.json"),
        "test": pd.read_json(RAW_DIR / "test.json")
    }


# ============================================================
# Data Validation and Cleaning
# ============================================================

def validate_dataset(datasets):
    """Check data quality and overlapping sample IDs."""

    records = []

    for name, df in datasets.items():

        records.append({
            "Split": name,
            "Samples": len(df),
            "Missing IDs": df["id"].isna().sum(),
            "Missing Dialogues": df["dialogue"].isna().sum(),
            "Missing Summaries": df["summary"].isna().sum(),
            "Duplicate Rows": df.duplicated().sum(),
            "Duplicate IDs": df["id"].duplicated().sum()
        })

        assert not df.isna().any().any()
        assert df["id"].is_unique

    train_ids = set(datasets["train"]["id"])
    val_ids = set(datasets["validation"]["id"])
    test_ids = set(datasets["test"]["id"])

    assert not train_ids & val_ids
    assert not train_ids & test_ids
    assert not val_ids & test_ids

    pd.DataFrame(records).to_csv(
        RESULTS_DIR / "samsum_data_quality.csv",
        index=False
    )


def clean_training_data(df):
    """Remove training samples containing empty text."""

    valid_mask = (
        df["dialogue"].str.strip().ne("") &
        df["summary"].str.strip().ne("")
    )

    cleaned_df = df.loc[valid_mask].reset_index(drop=True)

    print(f"Removed samples: {len(df) - len(cleaned_df)}")

    return cleaned_df


# ============================================================
# Training Subset Generation
# ============================================================

def create_subsets(df):
    """Generate nested and reproducible training subsets."""

    assert len(df) >= max(SUBSET_SIZES)

    shuffled_df = df.sample(
        frac=1,
        random_state=SEED
    ).reset_index(drop=True)

    return {
        size: shuffled_df.head(size).copy()
        for size in SUBSET_SIZES
    }


# ============================================================
# Dataset Export
# ============================================================

def export_datasets(datasets):
    """Export standardized JSONL files."""

    for name, df in datasets.items():

        export_df = df[["id", "dialogue", "summary"]].rename(
            columns={"dialogue": "text"}
        )

        path = OUTPUT_DIR / f"{name}.jsonl"

        export_df.to_json(
            path,
            orient="records",
            lines=True,
            force_ascii=False
        )

        print(f"Saved {name}: {len(export_df):,} samples")


# ============================================================
# Statistical Analysis
# ============================================================

def generate_statistics(datasets):
    """Calculate descriptive text-length statistics."""

    records = []

    for name, df in datasets.items():

        dialogue_lengths = df["dialogue"].str.split().str.len()
        summary_lengths = df["summary"].str.split().str.len()

        records.append({
            "Dataset": name,
            "Samples": len(df),
            "Avg Dialogue Words": dialogue_lengths.mean(),
            "Std Dialogue Words": dialogue_lengths.std(),
            "Avg Summary Words": summary_lengths.mean(),
            "Std Summary Words": summary_lengths.std()
        })

    pd.DataFrame(records).to_csv(
        RESULTS_DIR / "samsum_statistics.csv",
        index=False,
        float_format="%.4f"
    )


# ============================================================
# Data Visualization
# ============================================================

def generate_visualizations(datasets):
    """Visualize dialogue and summary length distributions."""

    plt.style.use("seaborn-v0_8-whitegrid")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    columns = ["dialogue", "summary"]
    bins_count = [40, 30]

    for ax, column, count in zip(axes, columns, bins_count):

        max_length = (
            datasets["Full Train"][column]
            .str.split()
            .str.len()
            .max()
        )

        bins = np.linspace(0, max_length, count)

        for name, df in datasets.items():

            lengths = df[column].str.split().str.len()

            ax.hist(
                lengths,
                bins=bins,
                density=True,
                histtype="step",
                linewidth=2,
                label=name
            )

        ax.set_title(f"{column.capitalize()} Length Distribution")
        ax.set_xlabel("Number of Words")
        ax.set_ylabel("Density")
        ax.legend()

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / "samsum_length_distribution.svg",
        bbox_inches="tight"
    )

    fig.savefig(
        RESULTS_DIR / "samsum_length_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# Integrity and Reproducibility Checks
# ============================================================

def verify_integrity(datasets):
    """Verify exported dataset structure and sample counts."""

    for name, df in datasets.items():

        loaded_df = pd.read_json(
            OUTPUT_DIR / f"{name}.jsonl",
            lines=True,
            dtype={"id": str}
        )

        assert len(loaded_df) == len(df)
        assert list(loaded_df.columns) == ["id", "text", "summary"]
        assert loaded_df["id"].is_unique
        assert not loaded_df.isna().any().any()

        print(f"{name}: Integrity check passed.")


def verify_reproducibility(clean_train_df):
    """Check byte-level reproducibility of exported subsets."""

    repeated_subsets = create_subsets(clean_train_df)

    for size, df in repeated_subsets.items():

        json_text = df[["id", "dialogue", "summary"]].rename(
            columns={"dialogue": "text"}
        ).to_json(
            orient="records",
            lines=True,
            force_ascii=False
        )

        original_hash = hashlib.sha256(
            (OUTPUT_DIR / f"train_{size}.jsonl").read_bytes()
        ).hexdigest()

        repeated_hash = hashlib.sha256(
            json_text.encode("utf-8")
        ).hexdigest()

        assert original_hash == repeated_hash

        print(f"Train-{size}: Reproducibility check passed.")


# ============================================================
# Main Pipeline
# ============================================================

def main():
    """Execute the complete SAMSum preparation pipeline."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Download and load the dataset
    download_dataset()
    datasets = load_dataset()

    # Validate and clean the training data
    validate_dataset(datasets)
    clean_train_df = clean_training_data(datasets["train"])

    # Generate training subsets
    subsets = create_subsets(clean_train_df)

    # Prepare the final dataset splits
    final_datasets = {
        "train_1000": subsets[1000],
        "train_3000": subsets[3000],
        "validation": datasets["validation"],
        "test": datasets["test"]
    }

    # Export processed datasets
    export_datasets(final_datasets)

    # Generate statistical results
    generate_statistics({
        "Full Train (Cleaned)": clean_train_df,
        "Train-1000": subsets[1000],
        "Train-3000": subsets[3000],
        "Validation": datasets["validation"],
        "Test": datasets["test"]
    })

    # Generate visualizations
    generate_visualizations({
        "Full Train": clean_train_df,
        "Train-1000": subsets[1000],
        "Train-3000": subsets[3000]
    })

    # Verify integrity and reproducibility
    verify_integrity(final_datasets)
    verify_reproducibility(clean_train_df)

    print("\nSAMSum preparation completed successfully.")


if __name__ == "__main__":
    main()
