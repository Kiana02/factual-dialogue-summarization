"""Tests for the evaluation scripts."""

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from evaluate import evaluate, read_predictions  # noqa: E402
from to_predictions import convert, read_generated  # noqa: E402

SAMPLE = os.path.join(HERE, "sample_predictions.jsonl")


def test_reference_against_itself():
    records = read_predictions(SAMPLE)
    for r in records:
        r["prediction"] = r["reference"]

    corpus, _ = evaluate(records)
    assert corpus["rouge1"] == pytest.approx(1.0)
    assert corpus["rouge2"] == pytest.approx(1.0)


def test_scores():
    corpus, per_example = evaluate(read_predictions(SAMPLE))
    rows = {row["id"]: row for row in per_example}

    assert rows["t1"]["rouge1"] == pytest.approx(1.0)

    # Expected ROUGE scores for this example, calculated by hand.
    assert rows["t2"]["rouge1"] == pytest.approx(10 / 11)
    assert rows["t2"]["rouge2"] == pytest.approx(2 / 3)

    assert rows["t3"]["rouge1"] == 0.0
    assert rows["t4"]["rouge1"] == 0.0
    assert corpus["n"] == 5


def test_convert_authors_output():
    source = [
        {"id": "a", "text": "d1", "summary": "s1"},
        {"id": "b", "text": "d2", "summary": "s2"},
    ]

    rows = convert(source, ["p1 ", "p2"])
    assert rows[0] == {
        "id": "a",
        "dialogue": "d1",
        "reference": "s1",
        "prediction": "p1",
    }

    with pytest.raises(ValueError):
        convert(source, ["only one"])


def test_read_generated_with_final_newline(tmp_path):
    for content in ["p1\np2", "p1\np2\n"]:
        path = tmp_path / "generated_predictions.txt"
        path.write_text(content, encoding="utf-8")
        assert read_generated(str(path)) == ["p1", "p2"]
