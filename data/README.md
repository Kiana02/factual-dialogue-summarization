# SAMSum Data Preparation

This directory contains the data preparation pipeline
for the SAMSum dialogue summarization dataset.

## Requirements

Install the required dependencies:

```bash
pip install numpy pandas matplotlib py7zr
```

## Usage

Run the following command from the repository root:

```bash
python data/prepare_samsum.py
```

The script automatically downloads, extracts, validates,
cleans, and prepares the dataset.

## Data Cleaning

- Removed one training sample containing an empty dialogue.
- Checked missing values, duplicate rows, and duplicate IDs.
- Verified that sample IDs do not overlap between splits.
- Preserved the official validation and test splits.

## Training Subsets

A fixed random seed of 42 is used to generate two
reproducible, nested training subsets.

The 1,000-sample subset is fully contained within
the 3,000-sample subset.

## Generated Files

| File | Samples |
|---|---:|
| train_1000.jsonl | 1,000 |
| train_3000.jsonl | 3,000 |
| validation.jsonl | 818 |
| test.jsonl | 819 |

All JSONL files contain three fields: `id`, `text`, and `summary`.

Processed datasets are saved in `data/processed/`.
Statistics and visualizations are saved in `results/`.

## Reproducibility

Two independent pipeline executions produced identical
JSONL files, verified using SHA-256 hashes.

## Documentation

See [Step 3 documentation](../docs/step-3.md) for
methodology, results, tested software versions, and limitations.

## Dataset License

SAMSum Corpus: CC BY-NC-ND 4.0.

Raw and processed dataset files are generated locally
and are not committed to this repository.

Source: https://arxiv.org/abs/1911.12237
