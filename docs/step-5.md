# Step 5: Correct summaries (teacher positives)

**Owner:** Kiana · **Reviewer:** Kosar · **Due / review:** 19 Dec / 20 Dec

## What
Three factually consistent summaries per dialogue, for the training subset, made by an open teacher model with the paper's prompt. These are the "positives" that SeqDistill, MarginContrast and PairContrast learn from.

## Why
The paper's teacher (gpt-3.5-turbo) is closed and paid. Our training subset (Step 3) needs its own positives, so we generate them with a free open model.

## What the authors released
I cloned their repository (commit `d29d2bc`) and checked `data/`:

- `samsum_contrast_200.jsonl`: **200 dialogues**, each with 3 positive and 3 negative summaries. This is the README's example file.
- `samsum.test.json`: the test set. It is JSON Lines (one object per line), not a single JSON list, even though the README calls it a `.json` file.

The release does **not** cover our subset (1,000 to 3,000 dialogues), so we generate the positives ourselves. We will not mix the authors' 200 examples into our training data: they come from a different teacher and a different run, which would blur what our experiment measures. The file also contains SAMSum text, which we must not redistribute.

## Method
- **Teacher:** `Qwen/Qwen2.5-7B-Instruct` with 4-bit weights (open, Apache-2.0), on a Colab T4 GPU. Chosen after the comparison below.
- **Prompt:** `Summarize the following dialogue in less than 4 sentences: {dialog}`, sent as the user message through the model's chat template.
- **Sampling:** 3 samples per dialogue, temperature 0.7, top-p 0.95, max 160 new tokens, seed 42, batch size 2. The paper does not state its sampling settings, so these are our choices.
- **Environment:** Colab's default Python and libraries, plus `bitsandbytes>=0.46.1`. The pinned `transformers 4.30.2` environment from Step 2 is too old for Qwen2.5.
- **Cache:** one JSON line per dialogue. A restart with the same output file skips completed dialogues.
- **Record:** `<output>.meta.json` stores the model, settings, seed, library versions and GPU.

## Choosing the teacher
Same 10 training dialogues, 30 summaries per setting. "Clear error" means a statement that the dialogue contradicts or does not support. These counts come from a single manual reading by an AI assistant, not from a metric or a second annotator.

| Setting | Summaries with a clear error |
|---|---:|
| Qwen2.5-7B, 4-bit, temperature 0.7 | 4 / 30 |
| Qwen2.5-3B, temperature 0.3 | 14 / 30 |

The 7B model still makes errors, mostly on long dialogues (wrong person or wrong plan). It also sometimes returns identical summaries for one dialogue.

## Done when
Run the coverage check: every dialogue in the subset has 3 non-empty positives.

```bash
python data/generate_positives.py --source data/processed/train_1000.jsonl \
    --out data/processed/positives.jsonl --check
```

It prints `PASS` only if no dialogue is missing and none has fewer than 3 non-empty positives.

## Result
Run on 22 Dec 2026 on a Colab T4 (`transformers` 5.24.1, `torch` 2.14.1+cu130). Generation took about 1 hour.

| Coverage check on `train_1000.jsonl` | Count |
|---|---:|
| Dialogues in the subset | 1,000 |
| With 3 positives | 1,000 |
| Missing | 0 |
| With fewer than 3 non-empty positives | 0 |
| With at least two identical positives | 40 |

**Status: PASS.** All settings are in `results/step5/positives.jsonl.meta.json`.

Input file SHA-256: `89ccdee759ba36cad143b9836926e73de9ce41ddddb85640da9c05292f993546`

The generated file is kept on Google Drive and is not in the repository. The coverage check does not test factual accuracy, and the full set has not been read by hand.

## Problems and open questions
- **Teacher errors:** some "positive" summaries are wrong. Score them with AlignScore in Step 7, and state this in the limitations.
- **Repeats:** 40 dialogues (4%) have at least two identical positives, so they give the student less variety. We keep them as generated.
- **Teacher change:** the paper used gpt-3.5-turbo, so our training material differs from theirs.
- **Licensing:** the generated file contains SAMSum text (CC BY-NC-ND 4.0). It stays out of the public repository. Commit only the script, these notes and the metadata file.

## How to reproduce
1. Create the subset: `python data/prepare_samsum.py`.
2. On a T4 GPU: `pip install "bitsandbytes>=0.46.1"`, then
   `python data/generate_positives.py --source data/processed/train_1000.jsonl --out data/processed/positives.jsonl --model Qwen/Qwen2.5-7B-Instruct --load-4bit --batch-size 2`
3. Run the same command with `--check`.
4. Commit `data/generate_positives.py`, `docs/step-5.md` and `results/step5/positives.jsonl.meta.json`.
