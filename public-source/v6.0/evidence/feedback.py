"""V5.5 TF-IDF and logistic ranking shared by replay and the workbench."""

import math

from evaluation.v4.baselines import tokens

ALGORITHM = "tfidf-logistic-v1"
PRODUCT_SEED = 202601
FINAL_LABELS = {"include": 1, "exclude": 0}


def vectorize(documents):
    from sklearn.feature_extraction.text import TfidfVectorizer

    return TfidfVectorizer(tokenizer=tokens, token_pattern=None, min_df=2,
                           sublinear_tf=True).fit_transform(documents)


def decision_scores(vectors, reviewed, labels, remaining, seed):
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(solver="liblinear", class_weight="balanced", random_state=seed)
    model.fit(vectors[reviewed], labels)
    return model.decision_function(vectors[remaining])


def suggestions(rows, confirmed):
    """Derive a deterministic snapshot using immutable rows and legally confirmed decisions."""
    completed = set(confirmed)
    pending = [row for row in rows if row["id"] not in completed]
    verified = {rid: FINAL_LABELS[decision] for rid, decision in confirmed.items() if decision in FINAL_LABELS}
    status = "complete" if not pending else "waiting_labels"
    if pending and set(verified.values()) == {0, 1}:
        try:
            texts = ["\n".join([row["title"], *(excerpt["text"] for excerpt in row["passages"])]) for row in rows]
            ix = {row["id"]: index for index, row in enumerate(rows)}
            reviewed = [ix[row["id"]] for row in rows if row["id"] in verified]
            labels = [verified[rows[index]["id"]] for index in reviewed]
            scores = decision_scores(vectorize(texts), reviewed, labels,
                                     [ix[row["id"]] for row in pending], PRODUCT_SEED)
            if len(scores) != len(pending) or not all(math.isfinite(value) for value in scores):
                raise ValueError("Invalid ranking")
            pending = [row for row, _ in sorted(zip(pending, scores, strict=True), key=lambda item: -item[1])]
            status = "trained"
        except ImportError:
            status = "dependency_unavailable"
        except (ValueError, ArithmeticError, RuntimeError):
            status = "fallback"
    return {"algorithm": ALGORITHM, "status": status, "version": len(completed),
            "positive": sum(verified.values()), "negative": len(verified) - sum(verified.values()),
            "pending_ids": [row["id"] for row in pending]}
