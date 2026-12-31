"""Evaluate summaries with ROUGE-1, ROUGE-2 and average length."""

import argparse
import csv
import json
import os
import sys
from statistics import mean

REQUIRED_FIELDS = ("id", "dialogue", "reference", "prediction")


def read_predictions(path):
    """Read a JSONL predictions file and check its required fields."""
    records = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            missing = [k for k in REQUIRED_FIELDS if k not in row]
            if missing:
                raise ValueError(f"{path}:{line_no}: missing field(s) {missing}")
            for k in REQUIRED_FIELDS:
                if row[k] is None:
                    raise ValueError(f"{path}:{line_no}: field '{k}' is null")
            row["id"] = str(row["id"])
            records.append(row)
    if not records:
        raise ValueError(f"{path}: no examples")
    ids = [r["id"] for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate ids")
    return records


def n_words(text):
    """Length in whitespace-separated words."""
    return len(text.split())


def compute_rouge(records):
    """Compute ROUGE-1 and ROUGE-2 F1 for each example and their means."""
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2"], use_stemmer=False)
    per_example = []
    for r in records:
        s = scorer.score(r["reference"], r["prediction"])  # (target, prediction)
        per_example.append({"rouge1": s["rouge1"].fmeasure, "rouge2": s["rouge2"].fmeasure})
    corpus = {k: mean(p[k] for p in per_example) for k in ("rouge1", "rouge2")}
    return corpus, per_example


def compute_length(records):
    """Return the average word count for predictions and references."""
    per_example = [{"pred_len": n_words(r["prediction"]), "ref_len": n_words(r["reference"])}
                   for r in records]
    corpus = {"avg_pred_len": float(mean(p["pred_len"] for p in per_example)),
              "avg_ref_len": float(mean(p["ref_len"] for p in per_example))}
    return corpus, per_example



def compute_alignscore(records):
    """Compute overall and per-example factual consistency scores."""

    import math
    import torch
    from alignscore import AlignScore

    # Retrieve checkpoint configuration
    checkpoint = os.environ.get("ALIGNSCORE_CHECKPOINT")

    if not checkpoint or not os.path.isfile(checkpoint):
        raise ValueError("A valid AlignScore checkpoint is required.")

    # Configure the evaluation device
    device = os.environ.get(
        "ALIGNSCORE_DEVICE",
        "cuda:0" if torch.cuda.is_available() else "cpu"
    )

    # Configure inference batch size
    batch_size = int(
        os.environ.get("ALIGNSCORE_BATCH_SIZE", "8")
    )

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    # Initialize the pretrained evaluator
    scorer = AlignScore(
        model="roberta-base",
        batch_size=batch_size,
        device=device,
        ckpt_path=checkpoint,
        evaluation_mode="nli_sp"
    )

    # Prepare evaluation inputs
    contexts = [record["dialogue"] for record in records]
    claims = [record["prediction"] for record in records]

    # Compute factual consistency scores
    scores = scorer.score(
        contexts=contexts,
        claims=claims
    )

    scores = [float(score) for score in scores]

    # Validate evaluation results
    if len(scores) != len(records):
        raise ValueError("Unexpected number of scores.")

    if not all(math.isfinite(s) and 0 <= s <= 1 for s in scores):
        raise ValueError("Invalid AlignScore values.")

    # Prepare overall and per-example results
    corpus = {
        "alignscore": mean(scores)
    }

    per_example = [
        {"alignscore": score}
        for score in scores
    ]

    return corpus, per_example


METRICS = {
    "alignscore": compute_alignscore,
    "rouge": compute_rouge,
    "length": compute_length,
}


def evaluate(records, metrics=("rouge", "length")):
    """Run the selected metrics and return overall and per-example scores."""
    corpus = {"n": len(records)}
    per_example = [{"id": r["id"]} for r in records]
    for name in metrics:
        if name not in METRICS:
            raise ValueError(f"unknown metric '{name}', available: {sorted(METRICS)}")
        scores, rows = METRICS[name](records)
        assert len(rows) == len(records), f"{name} returned {len(rows)} rows for {len(records)} examples"
        corpus.update(scores)
        for out, row in zip(per_example, rows):
            out.update(row)
    return corpus, per_example


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fields = list(rows[0].keys())
    for row in rows[1:]:
        fields += [k for k in row if k not in fields]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def format_table(rows):
    """Format the results as a table for the terminal."""
    fields = list(rows[0].keys())

    def fmt(v):
        return f"{v:.4f}" if isinstance(v, float) else str(v)

    lines = ["| " + " | ".join(fields) + " |", "|" + "---|" * len(fields)]
    lines += ["| " + " | ".join(fmt(r.get(k, "")) for k in fields) + " |" for r in rows]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pred", nargs="+", required=True, help="predictions JSONL file(s)")
    parser.add_argument("--metrics", default="rouge,length",
                        help=f"comma-separated, from {sorted(METRICS)}")
    parser.add_argument("--out", help="CSV with one row per predictions file")
    parser.add_argument("--per-example-dir", help="folder for one per-example CSV per file")
    args = parser.parse_args(argv)

    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    table = []
    for path in args.pred:
        run = os.path.splitext(os.path.basename(path))[0]
        corpus, per_example = evaluate(read_predictions(path), metrics)
        table.append({"run": run, **corpus})
        if args.per_example_dir:
            write_csv(os.path.join(args.per_example_dir, f"{run}.csv"), per_example)

    print(format_table(table))
    if args.out:
        write_csv(args.out, table)
        print(f"\nsaved {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
