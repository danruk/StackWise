"""Run the final analysis on one raw snapshot and its reviewed Bloom labels."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from classify_bloom import LEVELS, read_csv, read_overrides, write_csv

ROOT = Path(__file__).resolve().parents[1]


def run_stage(script, **options):
    command = [sys.executable, "-B", str(ROOT / "scripts" / f"{script}.py")]
    for name, value in options.items():
        command.extend((f"--{name.replace('_', '-')}", str(value)))
    subprocess.run(command, check=True)


def write_audit(labels, audit_path, output):
    _, questions = read_csv(
        labels, ("question_id", "title", "clean_text", "bloom_level", "bloom_status")
    )
    if not questions:
        raise ValueError("The final analysis requires at least one collected question.")
    if audit_path is None:
        fields = ("question_id", "title", "clean_text", "level", "rationale")
        write_csv(output / "audit_queue.csv", fields, (
            {field: question.get(field, "") for field in fields} for question in questions
        ))
        return None

    reviews = read_overrides(audit_path, "question_id")
    question_ids = {question["question_id"] for question in questions}
    if set(reviews) != question_ids:
        missing = sorted(question_ids - reviews.keys())
        extra = sorted(reviews.keys() - question_ids)
        raise ValueError(f"Review must cover each question once. Missing IDs: {missing}. Extra IDs: {extra}.")

    audit = []
    overrides = []
    for question in questions:
        identifier = question["question_id"]
        review = reviews[identifier]
        automatic = question["bloom_level"]
        agreed = automatic == review["level"]
        audit.append({
            "question_id": identifier,
            "automatic_level": automatic,
            "automatic_status": question["bloom_status"],
            "reviewed_level": review["level"],
            "agrees": str(agreed).lower() if automatic else "",
            "rationale": review["rationale"],
        })
        if not agreed:
            overrides.append(dict(question_id=identifier, **review))

    write_csv(output / "bloom_audit.csv", tuple(audit[0]), audit)
    write_csv(output / "question_overrides.csv", ("question_id", "level", "rationale"), overrides)
    labeled = [row for row in audit if row["automatic_level"]]
    return {
        "questions_reviewed": len(audit),
        "automatic_labels": len(labeled),
        "agreed_automatic_labels": sum(row["agrees"] == "true" for row in labeled),
        "overrides": len(overrides),
    }


def comparison(directory, audit):
    _, levels = read_csv(
        directory / "toxicity" / "bloom_toxicity.csv",
        ("bloom_level", "answer_count", "scored_answer_count", "mean_toxicity", "median_toxicity"),
    )
    with (directory / "bloom-reviewed" / "question_labels.csv").open(encoding="utf-8", newline="") as file:
        question_counts = Counter(row["bloom_level"] for row in csv.DictReader(file))

    def score(value):
        return f"{float(value):.4f}" if value else "—"

    lines = [
        "# Final dataset analysis",
        "",
        f'Reviewed {audit["questions_reviewed"]} questions. The automatic classifier labeled '
        f'{audit["automatic_labels"]} and agreed with the reviewer on '
        f'{audit["agreed_automatic_labels"]} of those labels. '
        f'The review supplied or corrected {audit["overrides"]} labels.',
        "",
        "| Bloom level | Questions | Answers | Scored answers | Mean | Median | Q1–Q3 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in levels:
        level = row["bloom_level"]
        lines.append(
            f"| {level} | {question_counts[level]} | {row['answer_count']} | "
            f"{row['scored_answer_count']} | {score(row['mean_toxicity'])} | "
            f"{score(row['median_toxicity'])} | {score(row['q1_toxicity'])}–{score(row['q3_toxicity'])} |"
        )
    comparable = [row for row in levels if row["bloom_level"] in LEVELS and row["mean_toxicity"]]
    lines.extend(("", "## Interpretation", ""))
    if len(comparable) > 1:
        low = min(comparable, key=lambda row: float(row["mean_toxicity"]))
        high = max(comparable, key=lambda row: float(row["mean_toxicity"]))
        lines.append(
            f"Observed class means ranged from {score(low['mean_toxicity'])} "
            f"({low['bloom_level']}, {low['scored_answer_count']} scored) to "
            f"{score(high['mean_toxicity'])} ({high['bloom_level']}, "
            f"{high['scored_answer_count']} scored)."
        )
    lines.extend((
        "",
        "This convenience sample is small and Bloom levels may have very different answer counts. "
        "Answers to the same question and answers by the same user can be related. "
        "The quartiles summarize observed scores and do not quantify sampling uncertainty. "
        "Detoxify can misread technical wording or truncate long prose. "
        "Review agreement describes this snapshot and the reviewer’s rubric. "
        "The comparisons are descriptive and support no causal inference.",
    ))
    (directory / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args, directory):
    processed = directory / "processed"
    automatic = directory / "bloom-automatic"
    reviewed = directory / "bloom-reviewed"
    run_stage("clean_data", input_dir=args.input_dir, output_dir=processed)
    questions, answers = processed / "questions.csv", processed / "answers.csv"
    run_stage("classify_bloom", questions=questions, output_dir=automatic)
    audit = write_audit(automatic / "question_labels.csv", args.reviews, directory)
    if audit is not None:
        run_stage("classify_bloom", questions=questions, output_dir=reviewed,
                  question_reviews=directory / "question_overrides.csv")
        labels = reviewed / "question_labels.csv"
        run_stage("build_network", questions=labels, answers=answers, output_dir=directory / "network")
        run_stage("score_toxicity", questions=labels, answers=answers, output_dir=directory / "toxicity")
        comparison(directory, audit)
        for path in (directory / "network" / "network_summary.json",
                     directory / "toxicity" / "toxicity_run.json"):
            metadata = json.loads(path.read_text(encoding="utf-8"))
            for key in ("questions_csv", "answers_csv"):
                metadata[key] = Path(metadata[key]).relative_to(directory).as_posix()
            path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    sources = [args.input_dir / name for name in ("questions.csv", "answers.csv", "pilot_summary.txt")]
    if args.reviews:
        sources.append(args.reviews)
    inputs = []
    for path in sources:
        if path.is_file():
            with path.open("rb") as file:
                inputs.append({"path": str(path.resolve()),
                               "sha256": hashlib.file_digest(file, "sha256").hexdigest()})
    manifest = {"inputs": inputs, "audit": audit}
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-audit", action="store_true", help="Create a label-blind review queue")
    mode.add_argument("--reviews", type=Path, help="Completed question_id,level,rationale CSV")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Choose a new output directory.")
    try:
        args.output_dir.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output_dir.parent) as temp:
            stage = Path(temp) / "analysis"
            stage.mkdir()
            run(args, stage)
            stage.rename(args.output_dir)
    except (OSError, ValueError, csv.Error, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Results saved in {args.output_dir}")


if __name__ == "__main__":
    main()
