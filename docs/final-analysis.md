# Final analysis protocol

## Sampling

Collect the 25 newest questions tagged `python` created from November 1, 2026 at 00:00 UTC through November 8, 2026 at 00:00 UTC, with the end excluded. The seven-day window and 25-question cap retain the pilot’s scope and let one reviewer audit every question. The window ended more than three weeks before collection, giving posts time to receive answers. This is a convenience sample. It represents the selected questions and the answers available at retrieval. Answers can have timestamps outside the question window.

The collector queries the Stack Exchange API 2.3 with `site=stackoverflow` and the `withbody` filter. It requests 100 records per page, sorts questions by creation in descending order, and requests all available answers for the selected question IDs. It follows pagination and API backoff and stops if the quota is exhausted before completion. The collection summary records the actual retrieval time, sample counts, and graph eligibility. Preserve the original snapshot and its SHA-256 hashes since posts, user records, and answer counts can change.

## Data dictionary

| File | Fields |
| --- | --- |
| Raw questions | `question_id`, `asker_id`, `title`, comma-separated `tags`, `created_at_unix` in UTC seconds, optional `accepted_answer_id`, `body_html`, and `clean_text` |
| Raw answers | `answer_id`, parent `question_id`, `answerer_id`, `created_at_unix` in UTC seconds, `is_accepted`, `body_html`, `clean_text`, and `usable_for_graph` |
| Processed posts | Raw fields plus `code_text` in source order. `clean_text` contains prose with HTML and code removed and whitespace collapsed. |
| Bloom labels | Processed question fields plus `bloom_level`, `bloom_method`, `bloom_status`, `bloom_rationale`, and JSON `bloom_evidence` |
| Bloom audit | Question ID, initial level and status, reviewed level and rationale, and agreement among questions with an automatic level |
| Network edges | `answerer_id`, `asker_id`, and `weight` counting distinct questions. Bloom edges additionally include `bloom_level`. |
| Network user metrics | User ID, asked and answered question counts, their activity sum, weighted incoming and outgoing counts, normalized in- and out-degree, and unweighted HITS hub and authority scores |
| Answer toxicity | Processed answer fields plus joined asker and reviewed Bloom level, `toxicity_score` in [0, 1], and `toxicity_status`. Empty prose has no score. |
| Toxicity aggregates | Directed user pair, directed pair and Bloom level, or Bloom level alone, with distinct question count, answer count, scored answer count, and mean. Level summaries also contain the median, quartiles, and range. |

Missing user IDs exclude an answer from graph and edge analyses. The Bloom-level toxicity summary can include answers with missing user IDs. Each scored answer contributes once to its mean. A question can contribute to several user-pair edges if several users answered it. The comparison counts all reviewed questions by level, including questions without answers.

## Reproduce the analysis

Install the repository requirements and the NLTK resources described in the README. From the repository root:

```bash
python3 scripts/collect_data.py --start 2026-11-01 --end 2026-11-08 --limit 25 --output-dir data/final/raw
python3 scripts/run_final_analysis.py --input-dir data/final/raw --output-dir data/final/audit --prepare-audit
```

Review each row of `data/final/audit/audit_queue.csv` without looking at the automatic labels. Use the cognitive task the question requests. Recall covers facts or syntax, understanding covers explanations, applying covers using a method in a specific situation, analyzing covers diagnosing a cause or comparing constituent parts, evaluating covers judging alternatives against criteria, and creating covers designing a new solution or system. Choose the primary requested task when the text includes several levels. Save the decisions as a CSV with `question_id,level,rationale`.

```bash
python3 scripts/run_final_analysis.py --input-dir data/final/raw --output-dir data/final/results --reviews data/bloom/final_question_reviews.csv
```

The checked-in review file applies to the recorded 25-question snapshot. Use your own review CSV for a different sample.

Use a new output directory for each run. The pipeline reports agreement on automatically labeled questions, records all review decisions, and applies overrides for disagreements and unresolved questions. Network and toxicity stages use the same reviewed labels and processed answers. See `analysis.md` for the descriptive comparison and `manifest.json` for input hashes. The final run writes the analysis atomically after all stages succeed.

The local output directory contains verbatim Stack Overflow text. Keep it with the analysis snapshot. When redistributing posts, include attribution and source links for each question and answer and follow the applicable content license.

## Recorded run

The December 2, 2026 retrieval returned 25 questions and 27 answers. All answers had a matching question and both user IDs. The network contained 40 users, 25 directed edges, and 27 distinct question interactions across those edges. The 20-user display showed 11 edges and 13 interactions. Full-network metrics cover all 40 users.

| Snapshot file | SHA-256 |
| --- | --- |
| `questions.csv` | `e5be8b7a6997371db228909f2b783d99672f30ae9269d09a52bd87b49706fe3a` |
| `answers.csv` | `6c2dd5bde3692b3a244d0f28444668af51616515d80b67a4caff66a7b1e34561` |

A single AI-assisted review applied the rubric to all 25 questions. Before review, the classifier labeled 11 questions, flagged 13 as ambiguous, and left one unmatched. Two of the 11 automatic labels agreed with the review. The review supplied the 14 unresolved labels and corrected nine others. Across all extracted verb occurrences, 51 matched directly, 51 by lemmatization, 147 by synonyms, 15 by manual fallback, and 173 remained unmatched. Context-dependent judgments are recorded in the [question reviews](../data/bloom/final_question_reviews.csv).

Detoxify `original` scored all 27 cleaned answers with Detoxify 0.5.4, PyTorch 2.15.0, and Transformers 5.25.1.

| Bloom level | Questions | Scored answers | Mean | Median | Q1–Q3 |
| --- | ---: | ---: | ---: | ---: | --- |
| Remembering | 1 | 1 | 0.0007 | 0.0007 | 0.0007–0.0007 |
| Understanding | 0 | 0 | — | — | — |
| Applying | 11 | 9 | 0.0009 | 0.0007 | 0.0006–0.0009 |
| Analyzing | 10 | 13 | 0.0011 | 0.0007 | 0.0007–0.0009 |
| Evaluating | 1 | 1 | 0.0007 | 0.0007 | 0.0007–0.0007 |
| Creating | 2 | 3 | 0.0009 | 0.0007 | 0.0007–0.0011 |

Analyzing had the highest observed mean. Its median was similar to the other populated levels, and two levels had only one scored answer each. The small, uneven sample and single-reviewer rubric limit what can be concluded from the differences. Answers from the same question may be related, and the model can misread technical wording or truncate long answers.

## What can be reproduced from the public repository

See [testing and reproduction](testing.md) for offline tests, the recorded network replay, source post indexes and the results of a fresh API check. The December 9 fetch returned the same question IDs but one newer answer, and neither raw CSV hash matched the recorded snapshot. Use the original archived CSVs for exact reproduction of the historical text and model scores.
