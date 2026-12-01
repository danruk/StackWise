"""Label cleaned Stack Overflow questions with Bloom's taxonomy levels."""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stackwise.bloom import LEVELS, METHODS, BloomClassifier

SEEDS = ROOT / "data" / "bloom" / "seed_verbs.csv"
MANUAL_VERBS = ROOT / "data" / "bloom" / "manual_verbs.csv"
LABEL_FIELDS = (
    "bloom_level", "bloom_method", "bloom_status", "bloom_rationale",
    "bloom_evidence",
)
REVIEW_FIELDS = (
    "question_id", "level", "rationale", "title", "clean_text",
    "bloom_status", "bloom_evidence",
)


def read_csv(path, required):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        fields = reader.fieldnames or []
        if not set(required).issubset(fields):
            raise ValueError(f"{path} requires columns: {', '.join(required)}")
        rows = []
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path}, line {reader.line_num}: wrong number of fields")
            rows.append(row)
    return fields, rows


def read_overrides(path, key):
    if path is None:
        return {}
    _, rows = read_csv(path, (key, "level", "rationale"))
    overrides = {}
    for row in rows:
        identifier = row[key].strip()
        if key == "verb":
            identifier = " ".join(identifier.casefold().split())
        level = row["level"].strip()
        rationale = row["rationale"].strip()
        if not level and not rationale:
            continue
        if not identifier or identifier in overrides or level not in LEVELS or not rationale:
            raise ValueError(f"{path}: invalid or duplicate mapping for {key} {identifier!r}")
        overrides[identifier] = {"level": level, "rationale": rationale}
    return overrides


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(questions, output, manual_verbs, question_reviews):
    paths = {
        name: output / name
        for name in ("question_labels.csv", "questions_to_review.csv",
                     "unmatched_verbs.csv", "coverage.json")
    }
    inputs = {path.resolve() for path in (questions, manual_verbs, question_reviews, SEEDS) if path}
    if inputs.intersection(path.resolve() for path in paths.values()):
        raise ValueError("Choose an output directory that keeps input files separate from output files.")

    fields, rows = read_csv(questions, ("question_id", "title", "clean_text"))
    ids = [row["question_id"] for row in rows]
    if any(not identifier.strip() for identifier in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"{questions}: question_id values must be unique and nonempty")

    _, seeds = read_csv(SEEDS, ("level", "verbs"))
    classifier = BloomClassifier(seeds, read_overrides(manual_verbs, "verb"))
    overrides = read_overrides(question_reviews, "question_id")
    unknown = overrides.keys() - set(ids)
    if unknown:
        raise ValueError(f"Question reviews contain unknown IDs: {', '.join(sorted(unknown))}")

    reviews = []
    unmatched = Counter()
    verb_methods = Counter()
    question_methods = Counter()
    statuses = Counter()
    for row in rows:
        level, method, status, evidence = classifier.classify(row["title"], row["clean_text"])
        for item in evidence:
            verb_methods[item["method"]] += 1
            if item["method"] == "unmatched":
                unmatched[item["lemma"]] += 1

        override = overrides.get(row["question_id"])
        rationale = ""
        if override:
            level = override["level"]
            rationale = override["rationale"]
            method, status = "manual_question", "classified"

        evidence_json = json.dumps(evidence, ensure_ascii=False)
        row.update(zip(LABEL_FIELDS, (level, method, status, rationale, evidence_json)))
        if level:
            question_methods[method] += 1
        else:
            reviews.append({key: row.get(key, "") for key in REVIEW_FIELDS})
        statuses[status] += 1

    coverage = {
        "total_questions": len(rows),
        "questions_by_status": {key: statuses[key] for key in ("classified", "ambiguous", "unmatched")},
        "classified_questions_by_method": {
            key: question_methods[key] for key in (*METHODS, "manual_question")
        },
        "verb_occurrences_by_method": {key: verb_methods[key] for key in (*METHODS, "unmatched")},
    }
    output.mkdir(parents=True, exist_ok=True)
    label_fields = list(dict.fromkeys((*fields, *LABEL_FIELDS)))
    write_csv(paths["question_labels.csv"], label_fields, rows)
    write_csv(paths["questions_to_review.csv"], REVIEW_FIELDS, reviews)
    write_csv(
        paths["unmatched_verbs.csv"], ("verb", "occurrences", "level", "rationale"),
        ({"verb": verb, "occurrences": count}
         for verb, count in sorted(unmatched.items(), key=lambda item: (-item[1], item[0]))),
    )
    paths["coverage.json"].write_text(json.dumps(coverage, indent=2) + "\n", encoding="utf-8")
    print(f"Labeled {statuses['classified']} of {len(rows)} questions. "
          f"{len(reviews)} need review. Results are in {output}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    processed = ROOT / "data" / "processed" / "questions.csv"
    pilot = ROOT / "data" / "pilot" / "questions.csv"
    parser.add_argument("--questions", type=Path, default=processed if processed.exists() else pilot)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "bloom-results")
    parser.add_argument("--manual-verbs", type=Path, default=MANUAL_VERBS,
                        help="replacement CSV with verb, level, and rationale")
    parser.add_argument("--question-reviews", type=Path, help="CSV with question_id, level, and rationale")
    args = parser.parse_args()
    try:
        run(args.questions, args.output_dir, args.manual_verbs, args.question_reviews)
    except LookupError:
        parser.exit(1, "Install the NLP data with: "
                    "python3 -m nltk.downloader averaged_perceptron_tagger_eng wordnet\n")
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
