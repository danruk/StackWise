# StackWise


StackWise is a two-person COSC 329 project that builds and analyzes a knowledge network from Stack Overflow. It combines social network analysis and text analysis to study who helps whom, the cognitive levels of questions and the toxicity of answers.


**Start here:** [Final report](docs/final-report.md) · [Testing and reproduction](docs/testing.md) · [Figures](docs/figures/) · [Results and source links](docs/results/) · [Presentation transcript](docs/presentation-transcript.md) . [Presentation video] https://www.youtube.com/watch?v=ZXEqynCVQJc

## Project Goal and Scope
We built a network to see who answers whose Python questions on Stack Overflow. We followed the assignment’s two-person option, which includes the core network and Bloom’s classification tasks, plus verb set expansion and answer toxicity scoring. 

Research questions:

- Which users are active askers, answer providers, hubs and authorities?
- How do user interactions differ across Bloom's taxonomy levels?
- How does answer toxicity vary with the level of questions asked?

## 1. Data Collection and Preparation

- We used the official [Stack Exchange API](https://api.stackexchange.com/) to collect questions and their answers for the `python` tag.
- We ran a pilot collection first, then chose a fixed date window and sample size for the final analysis. The final sample included 25 questions and 27 answers.
- We saved the questions and answers in separate CSV files linked by question_id. The files include post IDs, user IDs, text, timestamps, and accepted-answer information where available.
- We documented the collection settings, how the script fetched multiple pages, and how it handled API limits and wait requests. Answers with missing asker or answerer IDs were excluded from the graph and counted separately.
- We kept the original HTML and split the written text from the code. For Bloom’s classification, we used the question title and cleaned text. For toxicity scoring, we used the cleaned answer text. The extracted code is stored separately in code_text.
- The pilot script collects Python-tagged questions and answers. It saves the original HTML and cleaned text in two CSV files linked by `question_id`.

After installing the dependencies, run these commands from the project folder:

```bash
python3 scripts/collect_data.py
python3 scripts/clean_data.py
```

If already have the pilot CSVs, start with `clean_data.py`. It reads `questions.csv` and `answers.csv` from `data/pilot` and writes processed copies to `data/processed`. Use `--input-dir` and `--output-dir` to choose different directories.

The processed CSVs retain the original `body_html`, question titles, IDs, and other metadata. The `clean_text` column contains case-preserving body prose with HTML entities decoded and whitespace collapsed. Use the question title and `clean_text` for Bloom’s classification, and answer `clean_text` for toxicity scoring. The `code_text` column stores inline and block code in source order, with a blank line between snippets.

## 2. User Interaction Network

- Each node represents a Stack Overflow user. An arrow points from the answerer to the asker, showing who helped whom.
- An arrow’s weight counts how many different questions the answerer answered for that asker. If someone posted two answers to the same question, it counted once toward that arrow’s weight.
- Larger nodes represent users with more asking and answering activity. Thicker arrows represent more questions answered between the same pair of users.
- We calculated the metrics on the full network and used the 20 most active users for the main figure so it was easier to read. The figure only shows arrows between users in that group.
- We reported in-degree and out-degree centrality, HITS hub and authority scores, and weighted interaction totals separately. Incoming links show who answered a user’s questions; outgoing links show whose questions that user answered.
- In our network, a high hub score highlights an answerer connected to high-scoring askers. A high authority score highlights an asker who received answers from high-scoring hubs. These scores describe the connection pattern in our sample; they don’t measure Python expertise.
  
### Run the network analysis

After collecting the CSVs, run the following from the repository root. Generated Bloom’s labels first to populate the six level-specific graphs.

```bash
python3 scripts/build_network.py
```

The script reads `data/bloom-results/question_labels.csv` when available and falls back to processed or pilot questions. It uses processed answers when available and otherwise uses pilot answers. Use `--questions`, `--answers`, `--output-dir`, and `--display-users` to override the defaults. The questions CSV needs `question_id` and `asker_id`, with an optional `bloom_level`. The answers CSV needs `answer_id`, `question_id`, and `answerer_id`.

| Output in `data/network/` | Contents |
| --- | --- |
| `user_metrics.csv` and `displayed_user_metrics.csv` | Full-network metrics for all users and for the displayed subset |
| `edges.csv` and `bloom_edges.csv` | Directed edge weights, overall and by Bloom level |
| `network.png` and six level PNGs | Induced graphs using the same selected users, positions, and size scales |
| `network_summary.json` | Input counts, answer exclusions, user selection, and omitted edge and interaction counts overall and by level |

The network includes identifiable askers, even for questions without eligible answers. Answers without a matching question or both user IDs are counted as exclusions. The display selects the 20 users with the most questions asked plus distinct eligible questions answered, breaking ties by user ID as text. A self-answer contributes to both activity counts, edge weights, and HITS. Degree centrality counts distinct other users and divides by the number of other users in the full network.

Unweighted HITS assigns higher hub scores to answerers who point to high-authority askers, and higher authority scores to askers who receive answers from high-hub answerers. The scores describe the structure of the collected interactions. Blank or unresolved Bloom labels are counted as `Unclassified` in the edge table and summary and still contribute to the overall network.

## 3. Bloom's Taxonomy Classification

- Used the supplied [Bloom's verbs table for computing](https://ccecc.acm.org/assessment/blooms-for-computing) to classify question titles and prose as Remembering, Understanding, Applying, Analyzing, Evaluating, or Creating.
- Looked for action words in each question’s title and text. Use the supplied Bloom’s verb table to label the question as Remembering, Understanding, Applying, Analyzing, Evaluating, or Creating.
- Saved the words that helped you choose the label and how you matched them. If the words suggest different levels or none match, read the whole question and write down the label you chose and why.
- Double-checked a sample of labels. Explain why verbs can be misleading: a question might mention what the asker already tried, while asking for help with something else.
- In the graph, we separated each answerer-to-asker connection by Bloom level. Make the connection thicker when that person answered more different questions at that level. If the graph gets crowded, show one overall graph and six smaller graphs, one per level.

## 4. Verb Set Expansion — Two-Person Requirement

- Checked for an exact match in the table first.
- If there’s no match, used WordNet to try the verb’s basic form, like changing “comparing” to “compare.” If that still doesn’t work, tried synonyms.
- If a word or its synonyms point to multiple levels, used the question’s meaning to decide and document your rule.
- Saved a list of verbs that still don’t match. Made a small lookup table where we added by hand and exported the verbs that still had no match.
- Reported how many matches came from each step: exact matches, basic forms, synonyms, and manual matches.
- Extracted verbs and preserve the matching evidence and classification method for each question.
- Documented a consistent rule for questions matching multiple levels. Manually reviewed ambiguous or unmatched questions and recorded the final label and rationale instead of silently assigning a default level.
- Audited a sample of question labels and discussed the limitations of using verbs as a proxy for cognitive level.
- Created a separate edge for each user pair and Bloom's level, weighted by distinct questions answered at that level. Presented the original network plus six level-specific graphs if parallel edges become cluttered.


### Run the classifier

From the repository root, after installing the requirements and collecting the question CSV:

```bash
python3 -m nltk.downloader averaged_perceptron_tagger_eng wordnet
python3 scripts/classify_bloom.py
```

The script uses `data/processed/questions.csv` when available and otherwise reads `data/pilot/questions.csv`. Use `--questions` and `--output-dir` to supply other paths. The input requires `question_id`, `title`, and `clean_text`.

The classifier checks the title and cleaned body separately and considers verbs and the seed phrase “carry out.” It excludes common forms of *be*, *do*, and *have* to reduce auxiliary matches. For each verb, it tries an exact seed match, a WordNet verb lemma, WordNet verb synonyms, and the manual verb table in that order. Synonym matching uses all available verb senses. A question takes the level supported by its strongest available method. When that method supports multiple levels, the question goes to review with an empty level. Questions with no matches also go to review. Tagging errors, multiple verb senses, and verbs that describe background activity can all affect the proposed level.

The default output is `data/bloom-results/`.

| File | Contents |
| --- | --- |
| `question_labels.csv` | Original question columns, the proposed or reviewed level, method, status, and JSON evidence for each matched or unmatched verb |
| `questions_to_review.csv` | Ambiguous and unmatched questions with blank `level` and `rationale` columns for review |
| `unmatched_verbs.csv` | Unmatched verb lemmas and occurrence counts with blank `level` and `rationale` columns |
| `coverage.json` | Question counts by status and classification method, plus verb occurrence counts by matching method |

The seed vocabulary comes from the [ACM CCECC table](https://ccecc.acm.org/assessment/blooms-for-computing). The default `data/bloom/manual_verbs.csv` includes starter mappings for common Python operations. To add dataset-specific mappings, copy that file, append reviewed entries from `unmatched_verbs.csv`, and rerun with `--manual-verbs path/to/manual_verbs.csv`.

To review a question, copy `questions_to_review.csv` to a separate file, fill in the level and rationale, and rerun with `--question-reviews path/to/reviews.csv`. You can also audit an existing label by adding its `question_id`, corrected `level`, and `rationale` to the review file. The override retains the automatic evidence.

## 5. Answer Toxicity — Two-Person Requirement

- Used a pretrained model such as [Detoxify](https://github.com/unitaryai/detoxify) to score each answer from 0 (neutral) to 1 (toxic). Higher scores mean the model detected stronger signs of toxicity. We did not train the model ourselves.
- Recorded the model and preprocessing procedure. Treat scores as model estimates.
- Computed average answer toxicity for each directed user-pair edge and each user-pair/Bloom's-level edge. Reported the number of scored answers alongside each mean.
- We counted distinct questions for graph weights and individual scored answers for toxicity averages. If someone answered the same question twice, it counted once for the graph weight, but both scores went into the toxicity average.
- We compared scores across Bloom levels alongside the number of answers in each group. The sample was small and uneven, and the model can misread technical language or quoted remarks, so we treated the results as estimates for this sample.

### Run the toxicity analysis

From the repository root, after installing the requirements and collecting the CSVs:

```bash
python3 scripts/score_toxicity.py
```

The first scoring run downloads the Detoxify `original` checkpoint and tokenizer files. The script reads processed answers when available and otherwise uses `data/pilot/answers.csv`. It looks for Bloom’s labels in `data/bloom-results/question_labels.csv`, then falls back to the processed or pilot questions CSV. Use `--answers`, `--questions`, and `--output-dir` to select different paths. The questions CSV supplies `question_id`, `asker_id`, and, when available, `bloom_level`.

The default output is `data/toxicity/`.

| File | Contents |
| --- | --- |
| `answer_toxicity.csv` | Original answer fields, joined asker and Bloom level, toxicity score from 0 to 1, and scoring status |
| `edge_toxicity.csv` | One row per directed answerer-to-asker pair |
| `edge_bloom_toxicity.csv` | One row per directed pair and Bloom level |
| `bloom_toxicity.csv` | Counts, mean, quartiles, and score range for each level |
| `toxicity_run.json` | Model, checkpoint, installed version, input paths, preprocessing, and exclusion counts |

Edge weights count distinct questions. Each scored answer contributes once to the toxicity mean, including when multiple answers come from the same user on the same question. Empty prose has a blank score and still counts as an answer. An answer needs a matching question row and both user IDs to appear in the edge tables. Answers with missing or unresolved Bloom labels go into `Unclassified`. The level comparison includes answers with missing user IDs.

Scores are estimates based on cleaned prose and the model can truncate long answers. A model trained on general comments may misread technical language or quoted remarks. Use scored answer counts to interpret the summaries, especially for sparsely represented levels. The comparisons describe the collected sample.

## Deliverables

- Python scripts for data collection, cleaning, Bloom classification, network analysis, and toxicity scoring.
- Question and answer indexes, collection notes, and a data dictionary. The repository includes the indexes used to reproduce the graph; the original raw post text and individual toxicity exports are not included.
- Bloom seed verbs, a manual lookup table, reviewed question labels, unmatched verbs, and coverage counts.
- One overall network graph and six Bloom-level graphs, along with edge tables and centrality and HITS scores.
- Bloom-level toxicity summaries, automated tests, and instructions for running the tests.
- A final report and presentation covering the methods, results, limitations, and both partners’ contributions.

## Work Plan

| Phase | Work | Completion criterion |
| --- | --- | --- |
| Scope alignment | Agree on the shared proposal and meet the instructor after reading week | Both partners submit the same plan and record instructor feedback |
| Collection | Pilot the API, choose the collection window, and export data | Question/answer CSVs, collection notes, and exclusion counts |
| Network analysis | Build the graph, calculate metrics, and select the display subset | Full-network metrics and a readable approximately 20-user graph |
| Text analysis | Implement Bloom's matching, verb expansion, and manual fallback | Traceable labels, coverage results, and a manually audited sample |
| Toxicity analysis | Score answers and aggregate by edge and Bloom's level | Answer scores, edge means, and comparisons across levels |
| Integration | Combine results and prepare the final deliverables | Reproducible analysis, shared report, and presentation |

## Responsibilities in the original plan

- **Partner 1:** Lead API collection, data documentation, graph construction, network metrics, and visualization.
- **Partner 2:** Lead text preprocessing, Bloom's classification, verb expansion, manual mappings, and toxicity scoring.
- **Both partners:** Agree on schemas and labeling rules, audit classifications, interpret results, integrate the pipeline, and prepare the report and presentation. See the final report for actual contributions.

## Tools Used

We used Python, pandas, NumPy, requests, NetworkX, NLTK/WordNet, Matplotlib, Jupyter, and a pretrained toxicity model such as Detoxify. Dependencies will be updated as the corresponding components are implemented.

## Repository Status
The collection, preprocessing, directed network, Bloom classification and expansion, and toxicity pipeline are implemented. The report demonstrates them with seven figures, network metrics, the review decisions and verb coverage, and recorded toxicity summaries. Legacy search code in `src/stackwise/search.py` belongs to the earlier proposal.

| Feature | Where to find it |
| --- | --- |
| Collection and HTML cleaning | [scripts](scripts/), [data dictionary](docs/final-analysis.md), [post source indexes](docs/results/) |
| Bloom levels and verb expansion | [classifier](src/stackwise/bloom.py), [verb tables and reviews](data/bloom/), [coverage and unmatched verbs](docs/results/) |
| Network, degree and HITS | [network script](scripts/build_network.py), [seven figures](docs/figures/), [edge tables and metrics](docs/results/) |
| Answer scoring and edge-level averages | [scoring script](scripts/score_toxicity.py), [recorded level summaries](docs/results/bloom_toxicity.csv) |
| Verification | [test cases](tests/test_stackwise.py), [test criteria and results](docs/testing.md) |

**Known reproduction limit:** The public repo does not contain the December 2 raw text or recorded answer-level and per-edge score exports. A December 9 query returned 28 answers instead of 27. The checked-in post indexes reproduce the recorded graph; a fresh collection cannot substitute for the archived text when reproducing exact model scores. The first full scoring run needs the pretrained checkpoint and tokenizer downloads.

## Final Report and Presentation

- [Final report](docs/final-report.md)
- [Presentation video] https://www.youtube.com/watch?v=ZXEqynCVQJc and [transcript](docs/presentation-transcript.md)
- [Reproduction protocol and data dictionary](docs/final-analysis.md)

## Getting Started

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

After installation, follow the [reproduction protocol](docs/final-analysis.md) to collect posts, review the Bloom labels, and run the network and toxicity stages on the same snapshot.

## License

This project is for academic and portfolio use. Document source attribution and applicable Stack Overflow content licensing when distributing collected data.
