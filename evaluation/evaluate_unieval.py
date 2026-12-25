
"""Evaluate dialogue summaries using the pretrained UniEval model."""

import argparse
import math
import sys
from pathlib import Path
from statistics import mean

# Reuse the shared evaluation utilities
from evaluate import read_predictions, write_csv, format_table


def main():
    """Execute UniEval evaluation from the command line."""

    # Define command-line arguments
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--pred", required=True, nargs="+")
    parser.add_argument("--unieval-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", required=True)
    parser.add_argument("--per-example-dir")

    args = parser.parse_args()

    # Locate the official UniEval implementation
    unieval_dir = Path(args.unieval_dir).resolve()

    if not unieval_dir.is_dir():
        raise FileNotFoundError("UniEval repository not found.")

    sys.path.insert(0, str(unieval_dir))

    # Import the official evaluation utilities
    from utils import convert_to_json
    from metric.evaluator import get_evaluator

    # Initialize the pretrained evaluator
    evaluator = get_evaluator(
        task="summarization",
        device=args.device
    )

    dimensions = ["coherence", "fluency", "relevance"]

    overall_results = []

    for prediction_file in args.pred:

        # Read standardized prediction records
        records = read_predictions(prediction_file)

        # Convert records into the UniEval input format
        data = convert_to_json(
            output_list=[r["prediction"] for r in records],
            src_list=[r["dialogue"] for r in records],
            ref_list=[r["reference"] for r in records]
        )

        # Calculate evaluation scores
        scores = evaluator.evaluate(
            data,
            dims=dimensions,
            overall=False
        )

        # Validate returned scores
        if len(scores) != len(records):
            raise ValueError("Unexpected number of UniEval scores.")

        for score in scores:
            for metric in dimensions:
                value = float(score[metric])

                if not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError("Invalid UniEval score.")

        # Calculate corpus-level results
        run_name = Path(prediction_file).stem

        overall_results.append({
            "run": run_name,
            "n": len(records),
            **{
                metric: mean(float(s[metric]) for s in scores)
                for metric in dimensions
            }
        })

        # Save individual sample scores when requested
        if args.per_example_dir:

            rows = [
                {
                    "id": record["id"],
                    **{
                        metric: float(score[metric])
                        for metric in dimensions
                    }
                }
                for record, score in zip(records, scores)
            ]

            output_path = (
                Path(args.per_example_dir) / f"{run_name}.csv"
            )

            write_csv(str(output_path), rows)

    # Export and display overall results
    write_csv(args.out, overall_results)

    print(format_table(overall_results))


if __name__ == "__main__":
    main()
