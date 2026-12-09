# StackWise presentation transcript

## What we studied

StackWise asks three questions about Python posts on Stack Overflow. Who asks and answers? How do interactions differ by the cognitive task in the question? And how do estimated answer toxicity scores vary across those tasks?

## One fixed sample

We collected the twenty-five newest Python-tagged questions in the first seven days of November 2026, along with twenty-seven answers available on December second. We separated prose from code and used the same snapshot for the graph, question labels, and toxicity analysis. This was a small convenience sample.

## Who helped whom

The graph had forty users and twenty-five directed edges. An arrow points from the answerer to the asker. Its weight counts distinct questions. The twenty-user figure retained eleven edges. The most active account asked three questions and answered six. It also had the highest hub and authority scores in this sample.

## What the questions asked users to do

We used the ACM computing verb table, WordNet, and a manual fallback lookup. The automated classifier labeled eleven questions. Only two of those labels agreed with the AI-assisted review. After reviewing all twenty-five questions, applying and analyzing accounted for twenty-one of them. The verb matches were evidence for review, and the final labels reflect the cognitive task in context.

## What the toxicity model found

Detoxify scored all twenty-seven answers. Analyzing had the highest observed mean, about zero point zero zero one one, across thirteen answers. Its median was close to those of the other populated levels. Two levels had one scored answer each, and understanding had none. This sample supports a descriptive comparison only.

## Contributions and reproducibility

The repository history credits the GitHub account carmenngoga with the pilot collector, scope documentation, and integration merges. The GitHub account danruk contributed preprocessing, Bloom classification, toxicity scoring, the network implementation, and the final analysis run. The report links the results, figures, and commands for reproducing the analysis.
