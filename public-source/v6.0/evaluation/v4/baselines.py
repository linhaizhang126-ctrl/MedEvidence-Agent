"""Deterministic, dependency-free baselines using the same candidate pool."""

import math
import re
from collections import Counter


def tokens(value):
    return re.findall(r"[^\W_]+", value.casefold())


def bm25_scores(query, documents, *, k1=1.2, b=0.75):
    terms = {key: Counter(tokens(text)) for key, text in documents.items()}
    df = Counter(term for counts in terms.values() for term in counts)
    sizes = {key: sum(counts.values()) for key, counts in terms.items()}
    n = len(terms)
    average = sum(sizes.values()) / n if n else 0
    idf = {term: math.log1p((n - df[term] + 0.5) / (df[term] + 0.5))
           for term in sorted(set(tokens(query))) if df[term]}
    scores = {}
    for key, counts in terms.items():
        length_factor = k1 * (1 - b + b * sizes[key] / average) if average else k1
        scores[key] = sum(weight * counts[term] * (k1 + 1) / (counts[term] + length_factor)
                          for term, weight in idf.items() if counts[term])
    return scores


def bm25(query, documents, *, k1=1.2, b=0.75):
    scores = bm25_scores(query, documents, k1=k1, b=b)
    return sorted(scores, key=lambda key: (-scores[key], key))


def feedback_order(documents, initial, reveal, budget, *, prior=()):
    """Simulate one review at a time using only labels returned by reveal()."""
    if len(initial) != len(documents) or set(initial) != documents.keys():
        raise ValueError("Initial rank must cover the pool exactly")
    if type(budget) is not int or not 0 <= budget <= len(initial):
        raise ValueError("Invalid review budget")
    if len(set(prior)) != len(prior) or set(prior) - documents.keys() or len(prior) > budget:
        raise ValueError("Invalid reviewed prefix")
    vectors = {key: tuple(sorted(set(tokens(text)))) for key, text in documents.items()}
    remaining = dict.fromkeys(initial)
    ordinal = {key: position for position, key in enumerate(initial)}
    seen = Counter()
    included = Counter()
    reviewed = []
    for step in range(budget):
        # Smoothed Bernoulli feature probabilities conditioned on prior judgments.
        weights = {term: math.log((included[term] + 1) / (count - included[term] + 1))
                   for term, count in seen.items()}
        key = prior[step] if step < len(prior) else max(remaining, key=lambda item: (
            sum(weights.get(term, 0) for term in vectors[item]) /
            math.sqrt(max(1, len(vectors[item]))), -ordinal[item],
        ))
        remaining.pop(key)
        label = reveal(key)
        if type(label) is not int or label not in (0, 1):
            raise ValueError("Reviewer must return one binary judgment")
        seen.update(vectors[key])
        if label:
            included.update(vectors[key])
        reviewed.append(key)
    return reviewed
