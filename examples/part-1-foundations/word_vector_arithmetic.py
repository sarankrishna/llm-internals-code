"""
word_vector_arithmetic.py

Demonstrate what word2vec-style embeddings actually buy you: words as
points in a vector space, close together when meanings are related, far
apart when they aren't - and simple vector arithmetic that captures real
relationships ("king" - "man" + "woman" ~ "queen").

These vectors are small, hand-picked toy values (not a trained model) so
the example runs with no downloads and no dependencies - the point is the
mechanism, not the accuracy of any particular embedding.

Usage:
    python word_vector_arithmetic.py
"""

import math

# Toy 4-dimensional vectors. Real word2vec vectors have hundreds of
# dimensions and are learned from a large text corpus by predicting
# context words - these are hand-picked purely to make the "royalty" and
# "gender" directions line up cleanly enough for the arithmetic below to
# work, the same shape of relationship word2vec discovers on its own.
VECTORS = {
    "king":   (0.90, 0.85, 0.10, 0.05),
    "queen":  (0.85, 0.10, 0.10, 0.05),
    "man":    (0.05, 0.80, 0.10, 0.05),
    "woman":  (0.05, 0.05, 0.10, 0.05),
    "bank":   (0.10, 0.10, 0.90, 0.10),
    "river":  (0.10, 0.10, 0.85, 0.15),
    "money":  (0.10, 0.10, 0.80, 0.90),
}


def subtract(a: tuple, b: tuple) -> tuple:
    return tuple(x - y for x, y in zip(a, b))


def add(a: tuple, b: tuple) -> tuple:
    return tuple(x + y for x, y in zip(a, b))


def cosine_similarity(a: tuple, b: tuple) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    return dot / (norm_a * norm_b)


def nearest(target: tuple, exclude: set[str]) -> str:
    candidates = {w: v for w, v in VECTORS.items() if w not in exclude}
    return max(candidates, key=lambda w: cosine_similarity(target, candidates[w]))


if __name__ == "__main__":
    # The classic word2vec analogy: king - man + woman ~ queen. This only
    # works because "king" and "queen" share a direction in vector space
    # (royalty) separate from the direction that separates "man" and
    # "woman" (gender) - vector arithmetic can isolate and recombine
    # those directions. An n-gram or one-hot representation has no such
    # structure: "king" and "queen" would be two unrelated symbols.
    result = add(subtract(VECTORS["king"], VECTORS["man"]), VECTORS["woman"])
    guess = nearest(result, exclude={"king", "man", "woman"})
    print(f"king - man + woman -> nearest word: {guess}")

    # The limitation this chapter flags: a word has exactly ONE vector,
    # no matter which sense of the word is meant. "bank" sits near
    # "river" here (the riverbank sense) - but the same single vector is
    # used even in a sentence about "bank" the financial institution,
    # where "money" would be the relevant neighbor instead. Fixing this -
    # making a word's representation depend on its surrounding context -
    # is exactly what Part II's attention mechanism does.
    print()
    print("Nearest word to 'bank':", nearest(VECTORS["bank"], exclude={"bank"}))
    print("(Same vector every time - word2vec cannot tell riverbank from a financial bank.)")
