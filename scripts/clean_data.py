"""Prepare collected Stack Overflow CSVs for text analysis."""

import argparse
import csv
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stackwise.preprocess import split_post_body

POST_FILES = ("questions.csv", "answers.csv")


def clean_csv(source: Path, destination: Path) -> int:
    with source.open(encoding="utf-8-sig", newline="") as raw_file:
        reader = csv.DictReader(raw_file)
        if not reader.fieldnames or "body_html" not in reader.fieldnames:
            raise ValueError(f"{source} must contain a body_html column.")

        fields = list(reader.fieldnames)
        fields.extend(name for name in ("clean_text", "code_text") if name not in fields)
        count = 0
        with destination.open("w", encoding="utf-8", newline="") as cleaned_file:
            writer = csv.DictWriter(cleaned_file, fieldnames=fields)
            writer.writeheader()
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError(f"{source}, line {reader.line_num}: wrong number of fields.")
                row["clean_text"], row["code_text"] = split_post_body(row["body_html"])
                writer.writerow(row)
                count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "data" / "pilot")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "processed")
    args = parser.parse_args()

    sources = [(args.input_dir / name).resolve() for name in POST_FILES]
    destinations = [(args.output_dir / name).resolve() for name in POST_FILES]
    if set(sources).intersection(destinations):
        parser.error("Choose an output directory that does not overwrite the input CSVs.")

    try:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output_dir) as temporary_dir:
            staging_dir = Path(temporary_dir)
            counts = {
                name: clean_csv(args.input_dir / name, staging_dir / name)
                for name in POST_FILES
            }
            for name in POST_FILES:
                (staging_dir / name).replace(args.output_dir / name)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Error: {error}\n")

    for name, count in counts.items():
        print(f"Wrote {count} rows to {args.output_dir / name}")


if __name__ == "__main__":
    main()
