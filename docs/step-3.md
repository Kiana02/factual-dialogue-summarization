
# Step 3 — SAMSum Data Preparation

**Main Contributor:** Kosar Amini  
**Reviewer:** Sphoorthi Madutha  

## Objective

Prepare clean, standardized, and reproducible SAMSum dataset
splits for dialogue summarization experiments.

## Methodology

The original SAMSum dataset was downloaded from the authors'
published corpus. The official training, validation, and test
splits were preserved. One training sample containing an empty
dialogue was removed.

Two nested training subsets of 1,000 and 3,000 samples were
generated using a fixed random seed of 42.

## Results

| Dataset | Samples |
|---|---:|
| Original Train | 14,732 |
| Cleaned Train | 14,731 |
| Train-1000 | 1,000 |
| Train-3000 | 3,000 |
| Validation | 818 |
| Test | 819 |

No missing values, duplicate rows, duplicate IDs, or overlapping
sample IDs between splits were detected.

Both subsets showed text-length distributions similar to the
original training dataset.

## Reproducibility

All exported datasets passed integrity checks. Two executions
of the standalone pipeline produced identical SHA-256 hashes
for all four JSONL files.

### Tested Notebook Environment

- Google Colab (CPU)
- Python 3.13.18
- NumPy 2.4.6
- Pandas 2.2.3
- Matplotlib 3.10.0
- Py7zr 1.1.4
- Random seed: 42

Compatibility with the team's Python 3.10 training environment
has not yet been verified.

## Execution

Install the data preparation dependencies:

    pip install numpy pandas matplotlib py7zr

Run from the repository root:

    python data/prepare_samsum.py

The processed datasets are generated locally in `data/processed/`.
Statistics and visualizations are saved in `results/`.

## Limitations

The subset analysis focuses on text-length distributions and
uses a single random seed.

## Data License

SAMSum Corpus is licensed under CC BY-NC-ND 4.0.
The raw and processed dataset files are not committed
to the public repository.

Source: https://arxiv.org/abs/1911.12237
