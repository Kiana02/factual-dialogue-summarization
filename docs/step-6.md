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
- Evaluate once, at the final step, on the full dev set (818). The authors' trainers also generate the whole test set (819) at every evaluation.
- All strategies decode with 4 beams. The contrastive trainers hardcode this; MLE and SeqDistill need `--num_beams 4`.

**Checkpoint and final numbers**
- Every run uses the final-step model (375 for MLE, 1500 for the others). There is no selection between steps.
- theta, alpha and the PairContrast weight are chosen by dev AlignScore at the final step. Test is scored only for the chosen setting.
- Test summaries: `STEP-N_test_generated_summaries.json`. Dev summaries: `STEP-N_generated_summaries.json` for MLE and SeqDistill, `STEP-N_oridev_generated_summaries.json` for the contrastive scripts.
- The contrastive scripts require a contrastive dev file. We pass 20 examples and do not use its output.

**Budget per run** (estimated; model loading not included)

| Strategy | Steps | Summaries generated | Training | Total with generation |
|---|---:|---:|---:|---:|
| MLE | 375 | 2456 | 3 min | 23 min |
| SeqDistill | 1500 | 2456 | 12 min | 32 min |
| MarginContrast | 1500 | 1657 | 66 min | 80 min |
| PairContrast | 1500 | 1657 | 56 min | 70 min |

MLE and SeqDistill generate test twice (at evaluation and for `--do_predict`, which the script needs). The contrastive scripts generate 20 contrastive dev, 819 test and 818 dev summaries. The full dev searches take about 8 hours (MarginContrast, 6 runs) and 3.5 hours (PairContrast, 3 runs), so they need several sessions.

## Problems and limitations
- Timings vary between Colab sessions: an earlier run gave 65.9 s for MLE, 252.0 s for MarginContrast and 207.3 s for PairContrast. Memory was identical.
- The paper trains for 15,000 steps with batch size 32 and evaluates on dev every 500 steps. We use 375 to 1,500 steps, 8 examples per update and one evaluation, so our scores are not directly comparable.
- Generation was timed with 5 beams and minimum length 40; the runs use 4 beams and set no minimum length, so the generation estimate is approximate.
- The authors' scripts reject the `.jsonl` extension: copy the data files to `.json` (same content) before training.
- Timing used the authors' 200-example contrast file, not our Step 5 positives and Step 8 negatives.
- SeqDistill is estimated from the MLE script. The hybrid loss was not timed.
- MLE gets fewer updates than the other strategies because it has one target per dialogue.
- The first MLE run failed: the authors' script needs `--do_predict` (added).
