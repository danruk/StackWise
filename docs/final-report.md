# StackWise Final Report

StackWise analyzed a directed question-and-answer network from a fixed sample of 25 Python-tagged Stack Overflow questions and 27 answers. The network contained 40 users and 25 directed edges. Applying and Analyzing accounted for 21 of the 25 reviewed questions. Detoxify scores were low across all populated Bloom levels, and the small, uneven groups support a descriptive comparison only.

## Research questions

1. Which users were active askers, answerers, hubs, and authorities in the sample?
2. How did user interactions differ across the six Bloom levels?
3. How did estimated answer toxicity vary across those levels?

## Data and methods

### Collection and preprocessing

On December 2, 2026, StackWise retrieved the 25 newest questions tagged `python` created from November 1 at 00:00 UTC through November 8 at 00:00 UTC, with the end excluded. It fetched all answers available for those question IDs at retrieval. The collector followed API pagination and backoff and recorded a reusable snapshot. All 27 answers had a matching question and both user IDs. Preprocessing decoded HTML, separated code from prose, and retained the original HTML locally. The [analysis protocol](final-analysis.md) contains exact dates, field definitions, snapshot hashes, and commands. [Stack Exchange API v2.3](https://api.stackexchange.com/docs)

### Directed network

A vertex represents a Stack Overflow user. Each arrow points from answerer to asker, and its weight counts distinct questions the answerer answered for that asker. Unanswered questions can introduce isolated askers. One self-loop covered two self-answered questions and contributed to the weighted counts and HITS. The normalized degree measures count distinct other users and divide by the 39 other users in the full graph. Unweighted HITS gives high hub scores to answerers who point to high-authority askers and high authority scores to askers who receive answers from high-hub answerers.

For display, the script selects the 20 users with the most questions asked plus distinct eligible questions answered, breaking ties by user ID as text. It draws every edge between the selected users. Node size follows activity and edge width follows weight. The Bloom views use the same nodes, positions, and scales. Centrality and HITS scores use all 40 users.

### Bloom classification and audit

The classifier tags verbs in question titles and cleaned prose. It tries the ACM computing verb table, WordNet lemmatization, WordNet verb synonyms, and a manual fallback lookup in that order. It uses the strongest evidence tier available. If candidates at that tier span multiple levels, it sends the question to review. The fallback lookup covers interpretable technical verbs such as `serialize` and `benchmark`. Context-dependent terms and tagging artifacts remain in the unmatched export. [ACM Bloom’s for Computing](https://ccecc.acm.org/assessment/blooms-for-computing) · [NLTK WordNet](https://www.nltk.org/howto/wordnet.html)

One AI-assisted review labeled every question using its primary requested cognitive task. The review used a queue with the automatic labels hidden, recorded one rationale per question, and resolved all ambiguous or unmatched questions. Disagreements were corrected before graph and toxicity grouping. The comparison measures agreement with this reviewer’s rubric on this snapshot. [Question decisions and rationales](../data/bloom/final_question_reviews.csv)

### Answer toxicity

Detoxify `original` 0.5.4 assigned a score from 0 to 1 to each answer’s cleaned prose. For each directed pair and directed pair within a Bloom level, the analysis averaged the individual answer scores and recorded the scored answer count. Edge frequencies continued to count distinct questions. Bloom-level summaries used all scored answers and reported means, medians, and quartiles. We used the pretrained model as supplied; we did not train or fine-tune it. Bloom classification was rule based. [Detoxify model documentation](https://github.com/unitaryai/detoxify)

## Results

### Who helped whom

Twenty accounts asked questions and 21 provided answers. Account `32863643` led the sample with three questions asked and six answered. It also had the highest normalized in-degree (0.103), out-degree (0.077), HITS hub score (0.312), and HITS authority score (0.454). Its six incoming question interactions included four from other users and two self-answers. The full graph had 16 weakly connected components, and the largest contained 10 users. The leading account’s scores reflect its position in this sample’s interaction structure.

The 20-user display preserved 11 of 25 directed edges and 13 of 27 distinct question interactions across those edges. The full-network metrics and edge tables retain the remaining activity. [Full user metrics](results/user_metrics.csv) · [Displayed user metrics](results/displayed_user_metrics.csv) · [Overall edges](results/edges.csv)

![The directed graph induced by the 20 most active users](figures/network.png)

### Cognitive level and interaction

The automatic classifier labeled 11 questions, flagged 13 as ambiguous, and left one unmatched. Two of its 11 labels agreed with the review. The review supplied 14 labels and corrected nine, securing a reviewed label for every question. Of 437 extracted verb occurrences, 51 matched directly, 51 by lemmatization, 147 by synonyms, 15 by manual fallback, and 173 remained unmatched. Verb matches often described what an asker had already tried, while the review focused on what the asker wanted the answerer to do. [Coverage by method](results/coverage.json) · [Unmatched verbs](results/unmatched_verbs.csv)

Analyzing produced the most distinct interactions, with 13 across 13 directed pairs. Applying produced nine interactions across eight directed pairs. The table counts edges within each Bloom layer. A directed pair can occur in more than one layer. [Bloom edge table](results/bloom_edges.csv)

| Bloom level | Questions | Directed pairs | Interactions | Scored answers | Mean toxicity | Median toxicity | Q1–Q3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [Remembering](figures/remembering.png) | 1 | 1 | 1 | 1 | 0.0007 | 0.0007 | 0.0007–0.0007 |
| [Understanding](figures/understanding.png) | 0 | 0 | 0 | 0 | — | — | — |
| [Applying](figures/applying.png) | 11 | 8 | 9 | 9 | 0.0009 | 0.0007 | 0.0006–0.0009 |
| [Analyzing](figures/analyzing.png) | 10 | 13 | 13 | 13 | 0.0011 | 0.0007 | 0.0007–0.0009 |
| [Evaluating](figures/evaluating.png) | 1 | 1 | 1 | 1 | 0.0007 | 0.0007 | 0.0007–0.0007 |
| [Creating](figures/creating.png) | 2 | 3 | 3 | 3 | 0.0009 | 0.0007 | 0.0007–0.0011 |

### Estimated toxicity by level

All 27 answers received scores. Analyzing had the highest observed mean, 0.00109 across 13 answers, and also the highest single score, 0.00495. Its median was 0.00072, close to Applying’s median of 0.00066. Two levels had a single score each and Understanding had no observations. These group sizes and overlapping observed distributions provide little basis for attributing toxicity differences to cognitive level. [Full-precision toxicity summaries](results/bloom_toxicity.csv)

## Discussion and limitations

We expected the verb list to identify explicit requests, and adding synonyms did increase coverage more than any other expansion step. The unexpected result was that only 2 of 11 automatic question labels agreed with the contextual review. More matches can add ambiguity when a verb describes a failed attempt rather than the task being requested. A follow-up could prioritize the title and sentences that state the request, then compare that rule with the current baseline against labels from two independent reviewers.

Applying was the largest category by question count, but Analyzing led by interaction count. These measure different things: one question can draw answers from several users, and other questions draw none. A larger sample from several time windows could compare interactions per question, and a sensitivity check could show how excluding self-answers affects HITS rankings.

The chart's overlapping score ranges and small groups leave little evidence for a stable relationship between toxicity and Bloom level. A follow-up could sample more questions per level, check a subset of scores against independent human judgments of technical prose, and account for replies clustered within the same question when estimating uncertainty.

The convenience sample covers one tag, one short period, and the newest posts within that period. Posts may change after collection. Repeated interactions and answers to the same question can be related. The induced figure omits edges to and between users outside the displayed subset. HITS values are sensitive to the graph’s composition and describe connectivity in the sample.

Technical language, ambiguous verb senses, removed code, and part-of-speech tagging errors can affect the labels. A single AI-assisted review provides one interpretation of each question and gives no estimate of agreement between independent reviewers. Detoxify scores are model estimates. Its comment-trained model can misread technical language, and truncation can remove context. The low observed scores and unequal group sizes limit comparisons.

## Contributions

Repository history attributes the pilot collector, scope documentation, and integration merges to `carmenngoga`. It attributes text preprocessing, Bloom classification and expansion, toxicity scoring, network implementation, and the integrated analysis run to `danruk`. The presentation credits both accounts using these recorded contributions.

## Reproducibility and presentation

The [test cases](../tests/test_stackwise.py) exercised API paging and backoff with mocked responses, preprocessing, Bloom matching and review validation, graph direction and weighting, centrality behavior, toxicity aggregation with fixed model scores, and consistency of the recorded tables. All seven passed. Separately, a fresh API collection reproduced the question IDs and automatic Bloom coverage and found one new answer. Rebuilding the graph with the [question index](results/question_index.csv) and [answer index](results/answer_index.csv) reproduced the recorded Bloom edges and user metrics exactly. The current checks did not rerun Detoxify on the original December 2 text. See the [testing notes](testing.md) for commands, criteria, and access to the test data. The [protocol and data dictionary](final-analysis.md) describe the full pipeline and snapshot requirements.

https://www.youtube.com/watch?v=ZXEqynCVQJc · [Presentation transcript](presentation-transcript.md)
