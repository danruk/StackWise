# Testing and reproduction

Run from the repository root after installing the requirements:

```bash
python -m unittest discover -s tests -v
```

| Check | Test input and pass criterion |
| --- | --- |
| Collection | Mock API pages. Requests advance from page 1 to page 2, honor backoff, and stop at the cap. |
| Preprocessing | Small HTML fixture with inline and block code. Code stays out of prose and is retained in order. |
| Bloom expansion | Controlled WordNet and tagging outputs. Direct, base-form, synonym, manual and unmatched routes behave in priority order; tied levels signal ambiguity. |
| Bloom audit | A review file with the wrong ID is rejected. |
| Network | Directed fixture includes a repeat, self-answer, isolated asker and excluded rows. Verify edge weights, separate Bloom layers and normalized degrees. |
| Toxicity | Fixed model scores of 0.2 and 0.8 on two answers to one question, plus empty text. Verify one distinct question, three answers, two scored answers, mean 0.5 and a blank mean for the unobserved level. |
| Recorded tables | Cross-check the checked-in review, network, coverage and toxicity totals. |

All seven passed on Python 3.12. The synthetic inputs are embedded in [the test file](../tests/test_stackwise.py). Recorded aggregate data and Stack Overflow source links are in [results](results/). The test suite does not download Detoxify model weights or call the Stack Exchange API.

## Rebuild the recorded network

```bash
python scripts/build_network.py --questions docs/results/question_index.csv --answers docs/results/answer_index.csv --output-dir data/final/network-replay
```

The replay reproduced the published Bloom edge table and full user metrics byte for byte. The indexes contain IDs, timestamps, reviewed question levels and source links, without post text. They were constructed from the December 9 API rerun using all 25 reviewed question IDs and excluding answer `80020175`, posted December 3 after the recorded retrieval. The live run produced 28 answers and 26 directed edges; the replay produced 27 answers and 25 edges. The automatic Bloom coverage JSON from the live questions also matched the recorded coverage exactly.

## Reproduce text analysis and model scores

Follow the [analysis protocol](final-analysis.md). For exact December 2 text and toxicity reproduction, use the original `questions.csv` and `answers.csv` from the project's archive and verify the documented hashes first. The indexes provide links to the current source posts, which may have changed. The checked-in toxicity summary is from the recorded run; the automated toxicity test checks scoring and aggregation logic using fixed predictions, not model accuracy.
