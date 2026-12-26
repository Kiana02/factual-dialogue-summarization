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
| MLE | 4 x 2 | 65.9 | 9325 |
| MarginContrast | 2 x 4 | 252.0 | 11981 |
| PairContrast | 2 x 4 | 207.3 | 10869 |

Generation: 0.454 s per summary. MLE with batch 8 took 75.0 s and 14303 MiB, too close to the T4 limit, so batch 4 was chosen.

**Decisions**
- Subset: 1,000 dialogues, because Step 5 has teacher summaries for exactly this set.
- 3 epochs. SeqDistill and both contrastive scripts use 4 targets per dialogue (4,000 examples).
- During training, evaluate every 500 steps on 200 dev dialogues only.

**Budget per run** (estimated; final dev + test generation is about 12 minutes)

| Strategy | Steps | Training | Total with generation |
|---|---:|---:|---:|
| MLE | 375 | 4 min | 17 min |
| SeqDistill | 1500 | 16 min | 33 min |
| MarginContrast | 1500 | 63 min | 80 min |
| PairContrast | 1500 | 52 min | 69 min |

The full dev searches take about 8 hours (MarginContrast, 6 runs) and 3.5 hours (PairContrast, 3 runs), so they need several sessions.

## Problems and limitations
- Each timing was measured once.
- Timing used the authors' 200-example contrast file, not our Step 5 positives and Step 8 negatives.
- SeqDistill is estimated from the MLE script. The hybrid loss was not timed.
- MLE gets fewer updates than the other strategies because it has one target per dialogue.
- The first MLE run failed: the authors' script needs `--do_predict` (added).
