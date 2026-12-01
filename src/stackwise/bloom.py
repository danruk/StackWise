"""Classify Stack Overflow questions using Bloom's verbs for computing."""

from collections import defaultdict
from functools import lru_cache

from nltk import pos_tag
from nltk.corpus import wordnet
from nltk.tokenize import TreebankWordTokenizer

LEVELS = (
    "Remembering", "Understanding", "Applying",
    "Analyzing", "Evaluating", "Creating",
)
METHODS = ("direct", "lemmatized", "synonym", "manual_verb")
TOKENIZER = TreebankWordTokenizer()
# These common auxiliaries can produce unrelated WordNet matches in questions.
AUXILIARIES = frozenset(
    "am are be been being is was were do does did done doing has have had having".split()
)


@lru_cache(maxsize=8192)
def verb_forms(word):
    """Return WordNet's verb lemmas and synonyms for a surface form."""
    lemma = wordnet.morphy(word, wordnet.VERB) or word
    synonyms = {
        name.replace("_", " ").casefold()
        for synset in wordnet.synsets(word, pos=wordnet.VERB)
        for name in synset.lemma_names()
    }
    return lemma, synonyms


class BloomClassifier:
    def __init__(self, seed_rows, manual_verbs):
        self.seeds = defaultdict(set)
        for row in seed_rows:
            for verb in row["verbs"].split(";"):
                self.seeds[verb.strip().casefold()].add(row["level"])
        self.phrases = {tuple(term.split()) for term in self.seeds if " " in term}
        self.phrase_lengths = sorted({len(phrase) for phrase in self.phrases}, reverse=True)
        self.manual_verbs = manual_verbs

    def match(self, verb):
        if verb in self.seeds:
            return "direct", verb, {verb: sorted(self.seeds[verb])}, ""

        first, separator, rest = verb.partition(" ")
        base, synonyms = verb_forms(first)
        lemma = base + separator + rest
        if lemma in self.seeds:
            return "lemmatized", lemma, {lemma: sorted(self.seeds[lemma])}, ""

        matches = {
            synonym: sorted(self.seeds[synonym])
            for synonym in sorted(synonyms)
            if not separator and synonym in self.seeds
        }
        if matches:
            return "synonym", lemma, matches, ""

        for term in dict.fromkeys((verb, lemma)):
            if term in self.manual_verbs:
                row = self.manual_verbs[term]
                return "manual_verb", lemma, {term: [row["level"]]}, row["rationale"]
        return "unmatched", lemma, {}, ""

    def extract(self, text):
        tagged = pos_tag(TOKENIZER.tokenize(text))
        index = 0
        while index < len(tagged):
            token, tag = tagged[index]
            index += 1
            if not tag.startswith("VB") or not token.isalpha() or token.casefold() in AUXILIARIES:
                continue

            for length in self.phrase_lengths:
                tail = [word for word, _ in tagged[index:index + length - 1]]
                if len(tail) != length - 1:
                    continue
                phrase = (token.casefold(), *(word.casefold() for word in tail))
                if phrase not in self.phrases:
                    base, _ = verb_forms(phrase[0])
                    if (base, *phrase[1:]) not in self.phrases:
                        continue
                token = " ".join([token, *tail])
                index += length - 1
                break
            yield token

    def classify(self, title, body):
        evidence = []
        levels_by_method = defaultdict(set)
        for field, text in (("title", title), ("clean_text", body)):
            for surface in self.extract(text):
                method, lemma, matches, rationale = self.match(surface.casefold())
                for levels in matches.values():
                    levels_by_method[method].update(levels)
                evidence.append({
                    "field": field, "verb": surface, "lemma": lemma,
                    "method": method, "matches": matches, "rationale": rationale,
                })

        for method in METHODS:
            levels = levels_by_method[method]
            if len(levels) == 1:
                return next(iter(levels)), method, "classified", evidence
            if levels:
                return "", method, "ambiguous", evidence
        return "", "", "unmatched", evidence
