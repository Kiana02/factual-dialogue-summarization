# Step 4: Evaluation

**Owner:** Victor · **Reviewer:** Kiana

This step prepares a common format for model predictions and evaluates the generated summaries.

- `evaluation/to_predictions.py` combines the source dialogues, reference summaries and model outputs into JSONL files. Each line contains `id`, `dialogue`, `reference` and `prediction`.
- `evaluation/evaluate.py` computes ROUGE-1, ROUGE-2 and the average summary length in words. It can evaluate several prediction files and save both overall and per-example results as CSV files.
- `evaluation/tests/` contains five small examples used to check the main cases.

ROUGE scores are computed with Google's `rouge_score` package. The paper uses the Python `evaluate` package 0.4.0 with default parameters (Appendix A.4), so we use the same setting, whose default is no stemming. We report F1 scores averaged over examples. Summary length is measured by splitting on whitespace, so the measure does not depend on a model's tokenizer.

The tests check that a reference compared with itself receives a ROUGE score of 1, that a manually calculated example gives the expected scores, and that the conversion of the authors' output works. Run them with:

```bash
python -m pytest evaluation/tests -q
```

One limitation concerns the authors' `.txt` output: it stores one summary per line. A generated summary containing a line break can therefore affect the alignment with the source examples. The conversion script checks that the number of predictions matches the number of source examples. The authors' JSON output does not have this limitation.
