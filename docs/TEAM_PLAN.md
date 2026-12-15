# Team Work Plan: Factual Dialogue Summarization

**Team:** Kiana, Sphoorthi, Kosar, Victor
**Paper:** Zhu, Lau, Qi, *Factual Dialogue Summarization via Learning from Large Language Models*, COLING 2025: https://aclanthology.org/2025.coling-main.302/
**Authors' code (Apache-2.0):** https://github.com/731935354/symbolic_distill_contrastive_summ
**Our submission target:** Friday 15 January 2027 (official deadline: 13 February 2027)

---

## 1. How we are graded (10 points)

| Criterion | Points | What the professor's rules ask for | Covered by |
|---|---|---|---|
| Report | 2 | Clear problem statement and methodology, experiments, analysis, conclusions | Steps 24 to 27 |
| Reproducibility | 1 | Source code, GitHub repo setup, reproducible code, live demo if applicable | Steps 1, 2, 17, 28 |
| Oral discussion | 2 | Mandatory. Defend your own work, know the whole project | Reviews, Step 31 |
| Extensions | 3 | Analyses not in the paper, max 1.5 each, judged on complexity and completeness | Steps 13 to 16 and 18 to 23 |
| Individual contribution | 2 | Clear main contributor per part, no overlap, part of **each** extension | Section 7 |

## 2. What we build

**Task:** input is a chat dialogue; output is a short summary that states only facts found in the dialogue.

**Pipeline:** data preparation, teacher summaries (correct and wrong), student fine-tuning with 4 strategies, evaluation, extensions.

| Item | Paper | Ours |
|---|---|---|
| Student | BART, PEGASUS, Flan-T5 (large) | `google/flan-t5-base` |
| Data | SAMSum and DialogSum, full training sets | SAMSum subset, 1,000 to 3,000 dialogues (fixed in Step 6) |
| Teacher | gpt-3.5-turbo | Released summaries if available, otherwise a free open LLM |
| Strategies | MLE, SeqDistill, MarginContrast, PairContrast | Same four, plus zero-shot and our hybrid |
| Metrics | AlignScore, G-Eval, UniEval, ROUGE, human evaluation | AlignScore, ROUGE, length; UniEval if it installs; small manual study |

**Extension A, hybrid loss:** `loss = MLE + a * MarginContrast + b * PairContrast`.
**Extension B, generalization:** test SAMSum-trained models on another dialogue domain, check whether gains come from longer summaries, and label factual errors by hand.

The paper already has an ablation of PairContrast (Table 3), so repeating it does not count as an extension.

**Paper reference numbers (Flan-T5-large on SAMSum test).** We will not match them; we compare the ordering and trend.

| Strategy | AlignScore | ROUGE-1 | ROUGE-2 |
|---|---|---|---|
| MLE | 0.82 | 0.52 | 0.28 |
| SeqDistill | 0.88 | 0.40 | 0.17 |
| MarginContrast | 0.90 | 0.42 | 0.20 |
| PairContrast | 0.91 | 0.38 | 0.16 |

## 3. How every step works

**Relay order:** Kiana, Sphoorthi, Kosar, Victor, then again.
**Review pairs:** Kosar reviews Kiana, Victor reviews Sphoorthi, Sphoorthi reviews Kosar, Kiana reviews Victor.

**Flow:** issue, branch, work, pull request, review, fixes, merge, log in `CONTRIBUTIONS.md`.

- One issue per step. Board: To do, In progress, In review, Done.
- Branch name: `step3-data-kosar`. Commit from your own account.
- `main` is protected: 1 approval, no direct pushes.
- The next person may start from the owner's branch while the review is still open.
- Every run saves its config, seed, package versions, GPU type, run time and predictions.
- Tune on the dev set only. The test set is for final numbers.
- The owner writes half a page in `docs/step-<number>.md`: what, why, result, problems. These notes become the report.

**Every reviewer checks:** it runs from a clean notebook; numbers in the notes match the result files; no dataset, API key or large checkpoint is committed; you can explain the work yourself.

## 4. Cycle 1: foundations (13 to 22 December)

| Step | Task | What to do | Owner | Reviewer | Due / Review by |
|---|---|---|---|---|---|
| 1 | Repository and workflow | Create the public repo with `data/ src/ evaluation/ configs/ results/ demo/ docs/`.<br>Add README skeleton, `.gitignore`, `LICENSE`, credit to the authors, `CONTRIBUTIONS.md`.<br>Protect `main`, create the board, issues and a pull request checklist.<br>**Done when:** a pull request cannot be merged without approval. | Kiana | Kosar | 14 Dec / 15 Dec |
| 2 | Kaggle setup and authors' code | Set up Kaggle (Colab as backup) with `transformers 4.30.2`; pin versions in `requirements.txt`.<br>Set `PYTHONPATH` and run the MLE, MarginContrast and PairContrast scripts for a few steps on `data/samsum_contrast_200.jsonl`.<br>Note every error and code change.<br>**Done when:** all three scripts finish a short run. | Sphoorthi | Victor | 16 Dec / 17 Dec |
| 3 | SAMSum data | Write `data/prepare_samsum.py`: download, clean, make seeded subsets of 1,000 and 3,000, keep official dev and test.<br>Output JSON lines with `text` and `summary`.<br>Make a statistics table and length histogram.<br>License is CC BY-NC-ND 4.0: commit the script, not the data.<br>**Done when:** two runs give identical files. | Kosar | Sphoorthi | 16 Dec / 17 Dec |
| 4 | Evaluation: ROUGE and length | Fix one predictions format: `id, dialogue, reference, prediction`.<br>Write `evaluation/evaluate.py` for ROUGE-1, ROUGE-2 and average length, with a 5-example test.<br>**Done when:** reference against itself gives ROUGE 1.0. | Victor | Kiana | 16 Dec / 17 Dec |
| 5 | Correct summaries | Look in the authors' `data/` folder for the full teacher summaries (the README names only a 200-example file).<br>If missing, generate 3 per dialogue with a free open LLM and the prompt *"Summarize the following dialogue in less than 4 sentences: {dialog}"*.<br>Save model, prompt, temperature, seed; cache outputs.<br>**Done when:** every subset dialogue has 3 positives. | Kiana | Kosar | 19 Dec / 20 Dec |
| 6 | Timing test and budget | Time 100 steps of each script with `flan-t5-base`; record memory.<br>Fix subset size, steps, batch size and accumulation so one run fits one free GPU session.<br>Reduce generation every 500 steps if it slows training.<br>Write `configs/base.yaml` and a budget table.<br>**Done when:** the config is frozen. | Sphoorthi | Victor | 19 Dec / 20 Dec |
| 7 | Evaluation: factuality | Install AlignScore in its own environment and add it to `evaluate.py`.<br>Check that SAMSum test references score near the paper's 0.80.<br>Try UniEval for at most one day; if it fails, record why.<br>**Done when:** one command outputs a results table. | Kosar | Sphoorthi | 20 Dec / 21 Dec |
| 8 | Wrong summaries and quality check | From each positive, make 1 wrong version with the paper's prompt: hard-to-notice factual errors, replace phrases, explain the errors.<br>Build the JSONL in the exact format of `samsum_contrast_200.jsonl`; filter empty or unchanged outputs.<br>Hand-check 50 pairs and note error types.<br>**Done when:** files and quality table are ready. | Victor | Kiana | 21 Dec / 22 Dec |

**Gate, 22 December:** data, config and evaluation are merged. Email the teachers for a consulting session to confirm both extensions.

## 5. Cycle 2: reproduction and extension building (23 December to 1 January)

Steps 9 to 12 use `configs/base.yaml`, the same seed and subset. Each reports dev and test metrics, training curve and run time.

| Step | Task | What to do | Owner | Reviewer | Due / Review by |
|---|---|---|---|---|---|
| 9 | Zero-shot and MLE | Evaluate untrained `flan-t5-base`, then fine-tune on human references only.<br>**Done when:** two table rows and predictions are committed. | Kiana | Kosar | 26 Dec / 27 Dec |
| 10 | SeqDistill | Fine-tune on the reference plus 3 positives as separate targets.<br>Compare with MLE on AlignScore, ROUGE, length; add 5 examples.<br>**Done when:** row, predictions and examples are committed. | Sphoorthi | Victor | 26 Dec / 27 Dec |
| 11 | MarginContrast | Loss: `max(0, theta + max S(neg) - min S(pos))`, `S` = length-normalized log-likelihood.<br>Dev search: theta {15, 30}, alpha {0.5, 1, 2}; reduce if budget requires.<br>Check how the code scales `S` and whether theta fits that scale.<br>**Done when:** search table and test row are committed. | Kosar | Sphoorthi | 29 Dec / 30 Dec |
| 12 | PairContrast | Pull correct summaries together and away from wrong ones (cosine similarity, temperature 1).<br>Dev search on the weight {0.5, 1, 2}; the authors' script calls it `--theta`, the paper calls it alpha.<br>**Done when:** search table and test row are committed. | Victor | Kiana | 29 Dec / 30 Dec |
| 13 | Ext A: hybrid loss | State the hypothesis: the losses act on different signals (sequence scores and hidden representations), so combining them may help.<br>Implement `src/hybrid_train.py` with weights `a`, `b`; write pseudocode.<br>**Done when:** `b = 0` matches MarginContrast and `a = 0` matches PairContrast, within noise. | Kiana | Kosar | 31 Dec / 1 Jan |
| 14 | Ext B: length analysis code | Plot AlignScore against summary length per model.<br>Add matched-length buckets and a test with the same maximum length for all models.<br>**Done when:** it produces a table and plot for MLE and SeqDistill. | Sphoorthi | Victor | 31 Dec / 1 Jan |
| 15 | Ext B: error study protocol | Error types: wrong person, action, time or number, invented fact, negation, unclear pronoun.<br>Pick 50 test dialogues with a fixed seed; make a blind, shuffled sheet and a one-page guide.<br>**Done when:** two people label 10 items and agreement is computed. | Kosar | Sphoorthi | 31 Dec / 1 Jan |
| 16 | Ext B: new-domain data | Prepare the DialogSum test set in the same format; TweetSumm (customer service) optional.<br>Compare domains: length, turns, speakers, vocabulary; note licenses.<br>**Done when:** one script builds the files. | Victor | Kiana | 31 Dec / 1 Jan |

**Gate, 1 January:** reproduction table complete, hybrid code merged.

## 6. Cycle 3: extension experiments and report (2 to 12 January)

| Step | Task | What to do | Owner | Reviewer | Due / Review by |
|---|---|---|---|---|---|
| 17 | Live demo | Gradio app: paste a chat, choose a model, see the summary.<br>Built on Cycle 2 models; add the hybrid when ready.<br>**Done when:** it runs from the README instructions. | Kiana | Kosar | 3 Jan / 4 Jan |
| 18 | Ext A: tune weights | Search `a` and `b` in {0.5, 1} on dev AlignScore; report ROUGE and length too.<br>**Done when:** one setting is chosen and justified. | Sphoorthi | Victor | 3 Jan / 4 Jan |
| 19 | Ext A: final runs | Train the chosen hybrid, with 3 seeds if budget allows; same seeds for the best single loss.<br>**Done when:** mean and spread are reported. | Kosar | Sphoorthi | 5 Jan / 6 Jan |
| 20 | Ext A: comparison and analysis | Table of all strategies, bootstrap significance test on test AlignScore, 10 win or loss examples.<br>**Done when:** the text says whether the hypothesis held (a negative result is acceptable). | Victor | Kiana | 7 Jan / 8 Jan |
| 21 | Ext B: cross-domain experiments | Run MLE, SeqDistill, both contrastive models and the hybrid on the new domain without retraining.<br>Report each model's drop from SAMSum.<br>**Done when:** table, plot and explanation are committed. | Kiana | Kosar | 7 Jan / 8 Jan |
| 22 | Ext B: length analysis results | Run the Step 14 code on all final models.<br>**Done when:** we can answer "is the factuality gain only length?" | Sphoorthi | Victor | 8 Jan / 9 Jan |
| 23 | Ext B: manual error study | Label the 50 dialogues for MLE, best contrastive and hybrid.<br>**Done when:** error counts and agreement with AlignScore are reported. | Kosar | Sphoorthi | 8 Jan / 9 Jan |

### Report writing

| Step | Task | What to write | Owner | Reviewer | Due / Review by |
|---|---|---|---|---|---|
| 24 | Methodology and setup | Pipeline figure, each module, pseudocode; hardware, software, execution times. | Victor | Kiana | 10 Jan / 12 Jan |
| 25 | Abstract and problem | Abstract of about 250 words (context, method, extensions, results).<br>Formal problem statement: expected input, task, output. Brief related work. | Kiana | Kosar | 10 Jan / 12 Jan |
| 26 | Results | Performance metrics, tables, plots, analysis, limitations. | Sphoorthi | Victor | 10 Jan / 12 Jan |
| 27 | Data and conclusions | Data description, experimental design, validation method.<br>Conclusions: main outcomes, challenges, lessons learnt. | Kosar | Sphoorthi | 10 Jan / 12 Jan |

Extension owners also write about their own part inside these sections.

**Format:** LaTeX, English, IEEE conference template on Overleaf. Max 4 pages, plus bibliography and appendices (max 3 pages), plus the individual-contribution statement (max 1 page) as the last page. Link the public repo.

## 7. Individual contributions (no overlapping main roles)

| Member | Foundations and reproduction | Extension A | Extension B |
|---|---|---|---|
| Kiana | Repository, correct summaries, MLE, demo | Design and code (13) | Cross-domain experiments (21) |
| Sphoorthi | Kaggle setup, budget, SeqDistill | Weight tuning (18) | Length analysis (14, 22) |
| Kosar | Data, factuality evaluation, MarginContrast | Final runs (19) | Manual error study (15, 23) |
| Victor | ROUGE evaluation, wrong summaries, PairContrast | Comparison and analysis (20) | New-domain data (16) |

Reviewing is not a main contribution. In Step 23 the second labeller helps, but Kosar is the main contributor.

## 8. Final delivery

| Step | Task | What to do | Owner | Reviewer | Date |
|---|---|---|---|---|---|
| 28 | Clean rerun | Rerun from a fresh notebook using only the README; every table must have a command that produces it. | Victor | Kiana | 13 Jan |
| 29 | Final read | Read the full report, confirm the contribution statement, check page limits and repo link. | All | All | 14 Jan |
| 30 | Submit | Submit the report, then email to schedule the oral. | Kiana | Kosar | 15 Jan |
| 31 | Oral preparation | About 5 minutes each: your part first, then the whole project. Say who did what.<br>Quiz each other on the losses, metrics, why ROUGE can fall while factuality rises, and limitations. | All | All | After submission |

Everyone must be available for the winter session presentation.

## 9. If we fall behind

- Say so in the group at least one day before your due date.
- Check in every Sunday and Wednesday.
- Cut in this order: TweetSumm, UniEval, extra seeds, smaller search grids. **Never cut an extension, the manual checks or reproducibility.**
- 16 to 31 January is our buffer.
