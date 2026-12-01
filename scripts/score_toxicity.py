"""Score answer prose and compare toxicity by directed edge and Bloom level."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from statistics import mean, quantiles
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
MODEL = "original"
CHECKPOINT = "toxic_original-c1212f89.ckpt"
BLOOM_LEVELS = (
    "Remembering", "Understanding", "Applying", "Analyzing", "Evaluating", "Creating",
)
UNCLASSIFIED = "Unclassified"
METRIC_FIELDS = (
    "question_count", "answer_count", "scored_answer_count", "mean_toxicity",
)
DISTRIBUTION_FIELDS = (
    "min_toxicity", "q1_toxicity", "median_toxicity", "q3_toxicity", "max_toxicity",
)
ANSWER_FIELDS = ("asker_id", "bloom_level", "toxicity_score", "toxicity_status")
OUTPUT_FILES = (
    "answer_toxicity.csv", "edge_toxicity.csv", "edge_bloom_toxicity.csv",
    "bloom_toxicity.csv", "toxicity_run.json",
)


@dataclass
class Summary:
    question_ids: set[str] = field(default_factory=set)
    answer_count: int = 0
    scores: list[float] = field(default_factory=list)

    def add(self, question_id, score):
        self.question_ids.add(question_id)
        self.answer_count += 1
        if score is not None:
            self.scores.append(score)

    def metrics(self):
        return dict(zip(METRIC_FIELDS, (
            len(self.question_ids), self.answer_count, len(self.scores),
            mean(self.scores) if self.scores else "",
        )))

    def distribution(self):
        scores = sorted(self.scores)
        if not scores:
            values = [""] * len(DISTRIBUTION_FIELDS)
        elif len(scores) == 1:
            values = scores * len(DISTRIBUTION_FIELDS)
        else:
            values = [scores[0], *quantiles(scores, method="inclusive"), scores[-1]]
        return dict(zip(DISTRIBUTION_FIELDS, values))


def read_csv(path, required, id_field):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        fields = reader.fieldnames or []
        missing = set(required) - set(fields)
        if missing:
            raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")
        if len(fields) != len(set(fields)):
            raise ValueError(f"{path}: duplicate column names")

        rows = {}
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path}, line {reader.line_num}: wrong number of fields")
            identifier = row[id_field].strip()
            if not identifier or identifier in rows:
                raise ValueError(f"{path}, line {reader.line_num}: invalid or duplicate {id_field}")
            rows[identifier] = row
    return fields, rows


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def score_answers(answers, predict, batch_size):
    texts = [(identifier, row["clean_text"].strip()) for identifier, row in answers.items()]
    texts = [(identifier, text) for identifier, text in texts if text]
    scores = {}
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        results = predict([text for _, text in batch])["toxicity"]
        # Detoxify 0.5.4 squeezes singleton batches to a scalar.
        if isinstance(results, (int, float)):
            results = [results]
        if len(results) != len(batch):
            raise ValueError("The model returned a different number of scores than answers.")
        for (identifier, _), result in zip(batch, results):
            score = float(result)
            if not 0 <= score <= 1:
                raise ValueError(f"The model returned an invalid score for answer {identifier}.")
            scores[identifier] = score
    return scores


def summarize(answers, questions, scores):
    edges = defaultdict(Summary)
    edges_by_level = defaultdict(Summary)
    levels = {level: Summary() for level in (*BLOOM_LEVELS, UNCLASSIFIED)}
    graph_exclusions = Counter({"question_missing": 0, "user_id_missing": 0})
    for identifier, row in answers.items():
        question_id = row["question_id"].strip()
        question = questions.get(question_id)
        asker = question["asker_id"].strip() if question else ""
        answerer = row["answerer_id"].strip()
        level = (question or {}).get("bloom_level", "").strip() or UNCLASSIFIED
        score = scores.get(identifier)

        row.update(
            asker_id=asker,
            bloom_level=level,
            toxicity_score=score if score is not None else "",
            toxicity_status="scored" if score is not None else "empty_text",
        )
        levels[level].add(question_id, score)
        if question is None:
            graph_exclusions["question_missing"] += 1
        elif not (asker and answerer):
            graph_exclusions["user_id_missing"] += 1
        else:
            edges[answerer, asker].add(question_id, score)
            edges_by_level[answerer, asker, level].add(question_id, score)

    return edges, edges_by_level, levels, graph_exclusions


def run(args):
    outputs = {args.output_dir / name for name in OUTPUT_FILES}
    inputs = {args.answers.resolve(), args.questions.resolve()}
    if inputs.intersection(path.resolve() for path in outputs):
        raise ValueError("Choose an output directory that keeps input CSVs separate from output CSVs.")

    fields, answers = read_csv(
        args.answers, ("answer_id", "question_id", "answerer_id", "clean_text"), "answer_id",
    )
    question_fields, questions = read_csv(
        args.questions, ("question_id", "asker_id"), "question_id",
    )
    for identifier, row in answers.items():
        if not row["question_id"].strip():
            raise ValueError(f"Answer {identifier} has no question_id.")
    for identifier, row in questions.items():
        level = row.get("bloom_level", "").strip()
        if level and level not in (*BLOOM_LEVELS, UNCLASSIFIED):
            raise ValueError(f"Question {identifier} has an unknown Bloom level: {level!r}")

    model_version = None
    scores = {}
    if any(row["clean_text"].strip() for row in answers.values()):
        from detoxify import Detoxify

        model_version = version("detoxify")
        model = Detoxify(MODEL)
        scores = score_answers(answers, model.predict, args.batch_size)
    edges, edge_levels, levels, exclusions = summarize(answers, questions, scores)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir) as directory:
        stage = Path(directory)
        write_csv(
            stage / "answer_toxicity.csv", list(dict.fromkeys((*fields, *ANSWER_FIELDS))),
            answers.values(),
        )
        write_csv(
            stage / "edge_toxicity.csv", ("answerer_id", "asker_id", *METRIC_FIELDS),
            (dict(answerer_id=answerer, asker_id=asker, **group.metrics())
             for (answerer, asker), group in sorted(edges.items())),
        )
        write_csv(
            stage / "edge_bloom_toxicity.csv",
            ("answerer_id", "asker_id", "bloom_level", *METRIC_FIELDS),
            (dict(answerer_id=answerer, asker_id=asker, bloom_level=level, **group.metrics())
             for (answerer, asker, level), group in sorted(edge_levels.items())),
        )
        write_csv(
            stage / "bloom_toxicity.csv",
            ("bloom_level", *METRIC_FIELDS, *DISTRIBUTION_FIELDS),
            (dict(bloom_level=level, **group.metrics(), **group.distribution())
             for level, group in levels.items()),
        )
        metadata = {
            "model": f"Detoxify {MODEL}",
            "checkpoint": CHECKPOINT,
            "detoxify_version": model_version,
            "text_field": "clean_text",
            "preprocessing": "Strip outer whitespace from cleaned answer prose. The model truncates overlength inputs.",
            "answers_csv": str(args.answers),
            "questions_csv": str(args.questions),
            "has_bloom_labels_column": "bloom_level" in question_fields,
            "batch_size": args.batch_size,
            "answer_count": len(answers),
            "scored_answer_count": len(scores),
            "empty_text_count": len(answers) - len(scores),
            "graph_exclusions": dict(exclusions),
        }
        (stage / "toxicity_run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        for name in OUTPUT_FILES:
            (stage / name).replace(args.output_dir / name)
    print(f"Scored {len(scores)} of {len(answers)} answers. Results are in {args.output_dir}.")
    print(f"{levels[UNCLASSIFIED].answer_count} answers have no Bloom level.")


def first_available(*paths):
    return next((path for path in paths if path.is_file()), paths[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data = ROOT / "data"
    parser.add_argument("--answers", type=Path, default=first_available(
        data / "processed" / "answers.csv", data / "pilot" / "answers.csv",
    ))
    parser.add_argument("--questions", type=Path, default=first_available(
        data / "bloom-results" / "question_labels.csv",
        data / "processed" / "questions.csv", data / "pilot" / "questions.csv",
    ))
    parser.add_argument("--output-dir", type=Path, default=data / "toxicity")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    try:
        run(args)
    except (OSError, ValueError, ImportError, RuntimeError, csv.Error) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
