# Step 6: Timing test and budget

**Owner:** Sphoorthi Madutha · **Reviewer:** Victor

## What
Timed the MLE, MarginContrast and PairContrast scripts with `flan-t5-base` on a Colab Tesla T4, recorded GPU memory, and froze the training settings in `configs/base.yaml`.

## Why
Every training run has to fit in one free GPU session, and all strategies should use the same subset, seed and update size.

## Method
Each script ran once for 10 steps and once for 110 steps. The time difference gives 100 training steps without model loading. Memory is the highest `nvidia-smi` reading. Generation was timed separately (96 test dialogues, 5 beams, minimum length 40).

## Result

| Script | Batch x accumulation | s / 100 steps | Peak memory (MiB) |
|---|---|---:|---:|
| MLE | 4 x 2 | 49.6 | 9325 |
| MarginContrast | 2 x 4 | 265.6 | 11981 |
| PairContrast | 2 x 4 | 224.3 | 10869 |

Generation: 0.488 s per summary. MLE with batch 8 took 79.0 s and 14303 MiB, too close to the T4 limit, so batch 4 was chosen. Numbers are in `results/step6/timing.csv`; package versions are in `results/step6/requirements_freeze.txt`. Seed: 42.

**Decisions**
- Subset: 1,000 dialogues, because Step 5 has teacher summaries for exactly this set.
- 3 epochs. SeqDistill and both contrastive scripts use 4 targets per dialogue (4,000 examples).
- During training, evaluate every 500 steps on 200 dev dialogues only.

**Budget per run** (estimated; final dev + test generation is about 13 minutes)

| Strategy | Steps | Training | Total with generation |
|---|---:|---:|---:|
| MLE | 375 | 3 min | 16 min |
| SeqDistill | 1500 | 12 min | 31 min |
| MarginContrast | 1500 | 66 min | 85 min |
| PairContrast | 1500 | 56 min | 74 min |

The full dev searches take about 8.5 hours (MarginContrast, 6 runs) and 3.7 hours (PairContrast, 3 runs), so they need several sessions.

## Problems and limitations
- Timings vary between Colab sessions: an earlier run gave 65.9 s for MLE, 252.0 s for MarginContrast and 207.3 s for PairContrast. Memory was identical.
- Timing used the authors' 200-example contrast file, not our Step 5 positives and Step 8 negatives.
- SeqDistill is estimated from the MLE script. The hybrid loss was not timed.
- MLE gets fewer updates than the other strategies because it has one target per dialogue.
- The first MLE run failed: the authors' script needs `--do_predict` (added).
