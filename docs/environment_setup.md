# Environment setup and authors' code check

## Goal
Run the authors' three training scripts (MLE, MarginContrast, PairContrast) with `google/flan-t5-base`
on a free GPU, so that all later experiments start from a working, reproducible setup.
`notebooks/authors_code_check.ipynb` does this: it downloads the authors' code at a fixed commit,
installs the pinned libraries (`requirements.txt`), fixes the broken imports and runs each script for
20 steps on a small sample. All three scripts finish on a Colab T4 GPU (also confirmed independently
on a fresh runtime). The metrics of these 20-step runs are not results.

## Fixes to the authors' code
The published code does not run as it is. Four imports are broken; no training or loss code is changed.

1. `finetuning/run_summarization.py` imports `src.finetuning.trainer`, but the repository has no `src/` folder.
   We create `src/` with links to the existing folders.
2. `margin_contrast/margin_contrast_models.py` imports `print_gpu_usage` from `utils`, which is missing.
   We add a small function that prints the allocated GPU memory.
3. `margin_contrast_train.py` imports `MarginContrastTrainer`, but the class is published as
   `SeqUnlikelihoodTrainer`. It takes the same arguments and implements the margin loss, so we add an alias.
4. `pair_contrast_train.py` imports `ContrastiveTrainer` from `pair_contrast_model`, but it is defined in
   `pair_contrast_trainer`. We correct the import.

## Version problems
The code needs `transformers 4.30.2` (mid-2023), which only installs on Python 3.10, so the notebook creates
a Python 3.10 environment. Newer releases of several libraries are incompatible with it:

| Error | Cause | Pin |
|---|---|---|
| `No module named 'pkg_resources'` | the new environment has no `setuptools` | `setuptools<70` |
| `unexpected keyword argument 'use_auth_token'` | `datasets` too new for the training script | `datasets==2.12.0` |
| `module 'pyarrow' has no attribute 'PyExtensionType'` | `pyarrow` too new for `datasets 2.12.0` | `pyarrow<15` |
| `'DownloadConfig' object has no attribute 'token'` | `evaluate` too new for `datasets 2.12.0` | `evaluate==0.4.0` |
| `WandbCallback requires wandb to be installed` | the scripts always create a wandb callback | `wandb<0.18` (logging stays disabled) |

`datasets 2.12.0` also needs older `fsspec` and `huggingface_hub` (`fsspec<=2023.6.0`, `huggingface_hub<0.26`).

## Data format
The MLE script requires every data split to have exactly the columns `text` and `summary`. The SAMSum
files also contain an `id` column, which has to be dropped for that script. The two contrastive scripts
read the authors' format (`dialogue`, `reference_summary`, `summaries`).

## Platform
Kaggle was tried first, but the GPU accelerator could not be enabled in the notebook session, so the
setup was done on Colab (T4). The notebook uses Colab paths (`/content`). Running it on Kaggle would
require changing these paths to `/kaggle/working`.
