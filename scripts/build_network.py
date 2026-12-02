"""Build and visualize the directed Stack Overflow user interaction network."""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
import networkx as nx
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stackwise.bloom import LEVELS

UNCLASSIFIED = "Unclassified"


def read_posts(path, id_field, *required):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        fields = reader.fieldnames or []
        missing = {id_field, *required} - set(fields)
        if missing:
            raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")
        if len(fields) != len(set(fields)):
            raise ValueError(f"{path}: duplicate column names")
        rows = {}
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path}, line {reader.line_num}: wrong number of fields")
            row = {key: row[key].strip() for key in (id_field, *required, "bloom_level")
                   if key in row}
            identifier = row[id_field]
            if not identifier or identifier in rows:
                raise ValueError(f"{path}, line {reader.line_num}: blank or duplicate {id_field}")
            rows[identifier] = row
    return rows


def build_graphs(questions, answers):
    graph = nx.DiGraph()
    asked = Counter()
    for question_id, question in questions.items():
        level = question.get("bloom_level", "")
        if level and level not in (*LEVELS, UNCLASSIFIED):
            raise ValueError(f"Question {question_id} has an unknown Bloom level: {level!r}")
        if question["asker_id"]:
            asked[question["asker_id"]] += 1
    graph.add_nodes_from(sorted(asked))

    interactions = defaultdict(set)
    exclusions = Counter({"missing_question": 0, "missing_user_id": 0})
    for answer in answers.values():
        question_id = answer["question_id"]
        question = questions.get(question_id)
        if question is None:
            exclusions["missing_question"] += 1
            continue
        asker, answerer = question["asker_id"], answer["answerer_id"]
        if not asker or not answerer:
            exclusions["missing_user_id"] += 1
            continue
        interactions[answerer, asker].add(question_id)

    level_graphs = {level: nx.DiGraph() for level in (*LEVELS, UNCLASSIFIED)}
    for (answerer, asker), question_ids in sorted(interactions.items()):
        graph.add_edge(answerer, asker, weight=len(question_ids))
        counts = Counter(questions[q].get("bloom_level") or UNCLASSIFIED for q in question_ids)
        for level, count in counts.items():
            level_graphs[level].add_edge(answerer, asker, weight=count)

    return graph, level_graphs, asked, exclusions


def hits_scores(graph):
    """Compute unweighted HITS from a uniform start, including disconnected graphs."""
    if graph.number_of_edges() == 0:
        zero = dict.fromkeys(graph, 0.0)
        return zero, zero
    adjacency = nx.to_scipy_sparse_array(graph, weight=None, dtype=float)
    authorities = np.full(len(graph), 1 / len(graph))
    for _ in range(10_000):
        hubs = adjacency @ authorities
        updated = adjacency.T @ hubs
        updated /= updated.sum()
        if np.abs(updated - authorities).sum() <= 1e-10:
            hubs = adjacency @ updated
            hubs /= hubs.sum()
            return dict(zip(graph, hubs.tolist())), dict(zip(graph, updated.tolist()))
        authorities = updated
    raise RuntimeError("HITS did not converge on the full network.")


def user_metrics(graph, asked):
    hubs, authorities = hits_scores(graph)
    denominator = max(len(graph) - 1, 1)
    for user in graph:
        received = graph.in_degree(user, weight="weight")
        answered = graph.out_degree(user, weight="weight")
        # Count other users for normalized degree. Track self-answers in the weights.
        self_answer = int(graph.has_edge(user, user))
        yield {
            "user_id": user,
            "questions_asked": asked[user],
            "questions_answered": answered,
            "activity": asked[user] + answered,
            "weighted_incoming": received,
            "weighted_outgoing": answered,
            "in_degree_centrality": (graph.in_degree(user) - self_answer) / denominator,
            "out_degree_centrality": (graph.out_degree(user) - self_answer) / denominator,
            "hub_score": hubs[user],
            "authority_score": authorities[user],
        }


USER_FIELDS = (
    "user_id", "questions_asked", "questions_answered", "activity",
    "weighted_incoming", "weighted_outgoing", "in_degree_centrality",
    "out_degree_centrality", "hub_score", "authority_score",
)
EDGE_FIELDS = ("answerer_id", "asker_id", "weight")


def edge_rows(graph):
    for answerer, asker, weight in sorted(graph.edges.data("weight")):
        yield dict(answerer_id=answerer, asker_id=asker, weight=weight)


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def draw_graph(graph, positions, sizes, max_weight, title, path):
    fig, ax = plt.subplots(figsize=(11, 9))
    ax.set_title(title, fontsize=17, pad=20)
    nodes = list(positions)
    if nodes:
        node_sizes = [sizes[user] for user in nodes]
        nx.draw_networkx_nodes(graph, positions, nodelist=nodes, node_size=node_sizes,
                               node_color="#d4e8f1", edgecolors="#315a70", ax=ax)
        if graph.number_of_edges():
            widths = [0.8 + 4 * weight / max_weight for _, _, weight in graph.edges.data("weight")]
            nx.draw_networkx_edges(graph, positions, nodelist=nodes, node_size=node_sizes,
                                   width=widths, edge_color="#436779", alpha=0.8,
                                   connectionstyle="arc3,rad=0.14", arrowsize=16, ax=ax)
        nx.draw_networkx_labels(graph, positions, labels={user: user for user in nodes},
                                font_size=8, ax=ax)
        ax.margins(0.18)
    if not graph.number_of_edges():
        ax.text(0.5, 0.03, "No interactions among the displayed users",
                ha="center", transform=ax.transAxes)
    ax.set_axis_off()
    fig.text(0.5, 0.025, "Arrows point from answerer to asker. Node area follows activity, and line width follows edge weight.",
             ha="center", fontsize=9)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def graph_counts(full, shown):
    full_weight = sum(weight for _, _, weight in full.edges.data("weight"))
    shown_weight = sum(weight for _, _, weight in shown.edges.data("weight"))
    return {
        "total_edges": full.number_of_edges(),
        "displayed_edges": shown.number_of_edges(),
        "omitted_edges": full.number_of_edges() - shown.number_of_edges(),
        "total_interactions": full_weight,
        "displayed_interactions": shown_weight,
        "omitted_interactions": full_weight - shown_weight,
    }


def run(args):
    questions = read_posts(args.questions, "question_id", "asker_id")
    answers = read_posts(args.answers, "answer_id", "question_id", "answerer_id")
    graph, level_graphs, asked, exclusions = build_graphs(questions, answers)
    metrics = sorted(user_metrics(graph, asked), key=lambda row: (-row["activity"], row["user_id"]))
    displayed = metrics[:args.display_users]
    selected = [row["user_id"] for row in displayed]
    shown = graph.subgraph(selected)
    # Keep each component together while giving every user room for a label.
    components = sorted((sorted(group) for group in nx.weakly_connected_components(shown)),
                        key=lambda group: (-len(group), group))
    positions = nx.circular_layout([user for group in components for user in group])
    max_activity = displayed[0]["activity"] if displayed else 1
    sizes = {row["user_id"]: 360 + 1900 * row["activity"] / max_activity for row in displayed}
    max_weight = max((weight for _, _, weight in shown.edges.data("weight")), default=1)

    output = args.output_dir
    output_names = {
        "user_metrics.csv", "displayed_user_metrics.csv", "edges.csv", "bloom_edges.csv",
        "network_summary.json", "network.png", *(f"{level.lower()}.png" for level in LEVELS),
    }
    inputs = {args.questions.resolve(), args.answers.resolve()}
    if inputs.intersection((output / name).resolve() for name in output_names):
        raise ValueError("Choose an output directory that keeps inputs separate from results.")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "user_metrics.csv", USER_FIELDS, metrics)
    write_csv(output / "displayed_user_metrics.csv", USER_FIELDS, displayed)
    write_csv(output / "edges.csv", EDGE_FIELDS, edge_rows(graph))
    write_csv(output / "bloom_edges.csv", (*EDGE_FIELDS, "bloom_level"),
              (dict(row, bloom_level=level)
               for level, level_graph in level_graphs.items() for row in edge_rows(level_graph)))

    draw_graph(shown, positions, sizes, max_weight, "Stack Overflow user interaction network",
               output / "network.png")
    level_counts = {}
    for level, level_graph in level_graphs.items():
        level_view = nx.DiGraph(level_graph.subgraph(selected))
        level_view.add_nodes_from(selected)
        level_counts[level] = graph_counts(level_graph, level_view)
        if level != UNCLASSIFIED:
            draw_graph(level_view, positions, sizes, max_weight, f"Bloom’s taxonomy · {level}",
                       output / f"{level.lower()}.png")

    summary = {
        "questions_csv": str(args.questions),
        "answers_csv": str(args.answers),
        "question_count": len(questions),
        "answer_count": len(answers),
        "excluded_answers": dict(exclusions),
        "total_users": len(graph),
        "displayed_users": selected,
        "omitted_users": len(graph) - len(selected),
        "selection_rule": "Descending questions asked plus distinct eligible questions answered; ties by user ID as text.",
        "overall": graph_counts(graph, shown),
        "by_bloom_level": level_counts,
    }
    (output / "network_summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                                encoding="utf-8")
    print(f"Analyzed {len(graph)} users and {graph.number_of_edges()} directed edges. Results: {output}")
    if not any(level_graphs[level].number_of_edges() for level in LEVELS):
        print("No eligible interactions have a Bloom label. The six level plots have no edges.")


def main():
    data = ROOT / "data"

    def first_available(*paths):
        return next((path for path in paths if path.is_file()), paths[-1])

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=first_available(
        data / "bloom-results" / "question_labels.csv",
        data / "processed" / "questions.csv", data / "pilot" / "questions.csv",
    ))
    parser.add_argument("--answers", type=Path, default=first_available(
        data / "processed" / "answers.csv", data / "pilot" / "answers.csv",
    ))
    parser.add_argument("--output-dir", type=Path, default=data / "network")
    parser.add_argument("--display-users", type=int, default=20)
    args = parser.parse_args()
    if args.display_users < 1:
        parser.error("--display-users must be positive")
    try:
        run(args)
    except (OSError, ValueError, RuntimeError, csv.Error) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
