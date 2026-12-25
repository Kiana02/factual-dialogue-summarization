# Step 7 — Factuality and Summary Quality Evaluation

**Author:** Kosar Amini  
**Course:** Deep Natural Language Processing  
**University:** Politecnico di Torino

## 1. Objective

Implement and validate AlignScore and UniEval for automatic
dialogue summarization evaluation.

## 2. Experimental Setup

- Dataset: Official SAMSum test set
- Samples: 819
- GPU: NVIDIA Tesla T4
- Python: 3.10.22
- PyTorch: 1.12.1+cu116
- Transformers: 4.30.2
- Random seed: 42

Independent Python environments were used to avoid
dependency conflicts.

## 3. AlignScore Configuration

- Model: roberta-base
- Checkpoint: AlignScore-base.ckpt
- Evaluation mode: nli_sp
- Batch size: 8

AlignScore measures factual consistency between the source
dialogue and the candidate summary.

## 4. UniEval Configuration

- Model: MingZhong/unieval-sum
- Task: Summarization
- Dimensions: Coherence, Fluency, Relevance

## 5. Experimental Results

| Metric | Our Result | Paper Result | Absolute Difference |
|---|---:|---:|---:|
| AlignScore | 0.6929 | 0.8000 | 0.1071 |
| Coherence | 0.9199 | 0.9200 | 0.0001 |
| Fluency | 0.9251 | 0.9300 | 0.0049 |
| Relevance | 0.9661 | 0.9700 | 0.0039 |

All scores were calculated using human reference summaries.

UniEval reproduced the published scores at two-decimal precision.

AlignScore did not reproduce the published benchmark value.
However, comparison with the original authors' implementation
on 50 samples produced identical scores.

The exact cause of the benchmark discrepancy remains unresolved.

## 6. Execution Time

| Evaluation | Samples | Time (seconds) |
|---|---:|---:|
| AlignScore | 819 | 83.76 |
| UniEval | 819 | 172.50 |

## 7. Preprocessing Sensitivity

| Preprocessing | Mean AlignScore |
|---|---:|
| Original | 0.6817 |
| Normalized Newlines | 0.6858 |
| Flattened Whitespace | 0.7026 |

This experiment was conducted on 50 samples.
The original preprocessing was retained.

## 8. Pipeline Integration

AlignScore was integrated into evaluation/evaluate.py.

UniEval was implemented in evaluation/evaluate_unieval.py
using a separate Python environment.

Both implementations use the standardized JSONL format:

- id
- dialogue
- reference
- prediction

## 9. Usage

Follow the environment and model setup instructions in
the Step 7 notebook.

Activate the corresponding environment before execution.

AlignScore evaluation:

    ALIGNSCORE_CHECKPOINT=/path/to/AlignScore-base.ckpt python evaluation/evaluate.py --pred /path/to/predictions.jsonl --metrics rouge,length,alignscore --out results/step7/metrics.csv

UniEval evaluation:

    python evaluation/evaluate_unieval.py --pred /path/to/predictions.jsonl --unieval-dir /path/to/UniEval --device cuda:0 --out results/step7/unieval_metrics.csv

## 10. Reproducibility

| Verification | Samples | Status |
|---|---:|---|
| Original AlignScore implementation | 50 | PASSED |
| Integrated AlignScore pipeline | 819 | PASSED |
| UniEval script verification | 16 | PASSED |

Dependency versions and experimental metadata are provided.

The complete notebook has not yet been independently rerun
from a clean runtime after the final edits.

Raw datasets and model checkpoints are not committed.

## 11. Deliverables

- notebooks/Step7_Factuality_Evaluation.ipynb
- evaluation/evaluate.py
- evaluation/evaluate_unieval.py
- evaluation/requirements-alignscore.txt
- evaluation/requirements-unieval.txt
- results/step7/
- docs/step-7.md

## 12. Conclusions

AlignScore and UniEval were successfully implemented and tested.

UniEval reproduced the reported benchmark precision.
The AlignScore benchmark discrepancy remains unresolved.

The evaluation pipeline provides a standardized framework
for evaluating subsequent summarization experiments.
