"""Stroke families: the 12 THETIS classes grouped into 6 families (B6, reused by the demo).

    from models.families import FAMILIES, family_probs, predict_family
    pf = family_probs(probs12)          # (N, 12) -> (N, 6), columns in FAMILIES order
    fam = predict_family(probs12)       # family with the highest summed probability

A family's probability is the sum of its classes' probabilities. The predicted
family is the one with the highest summed probability (ties: the first in
FAMILIES order). This is not always the family of the top 12-class prediction;
family_of_class() gives that one.
"""

import numpy as np

from models.dataset import CLASS_NAMES

FAMILIES = ("forehand", "backhand", "serve", "forehand_volley", "backhand_volley", "smash")

FAMILY_CLASSES = {
    "forehand": ("Forehand flat", "Forehand open stance", "Forehand slice"),
    "backhand": ("Backhand", "Backhand slice", "Backhand with two hands"),
    "serve": ("Service flat", "Service kick", "Service slice"),
    "forehand_volley": ("Forehand volley",),
    "backhand_volley": ("Backhand volley",),
    "smash": ("Smash",),
}

FAMILY_OF_CLASS = {c: fam for fam, classes in FAMILY_CLASSES.items() for c in classes}

# Every class in exactly one family, every family listed, nothing else.
assert tuple(FAMILY_CLASSES) == FAMILIES
assert sorted(FAMILY_OF_CLASS) == sorted(CLASS_NAMES)
assert sum(len(c) for c in FAMILY_CLASSES.values()) == len(CLASS_NAMES)

# (12, 6) 0/1 matrix: probs12 @ CLASS_TO_FAMILY_MATRIX = family probabilities.
CLASS_TO_FAMILY_MATRIX = np.zeros((len(CLASS_NAMES), len(FAMILIES)))
for _i, _c in enumerate(CLASS_NAMES):
    CLASS_TO_FAMILY_MATRIX[_i, FAMILIES.index(FAMILY_OF_CLASS[_c])] = 1.0


def family_of_class(name):
    """Family of one class name (exact CLASS_NAMES spelling)."""
    return FAMILY_OF_CLASS[name]


def family_probs(probs12):
    """(N, 12) or (12,) class probabilities in CLASS_NAMES order -> (N, 6) or (6,) in FAMILIES order."""
    p = np.asarray(probs12, dtype=np.float64)
    if p.shape[-1] != len(CLASS_NAMES):
        raise ValueError(f"expected {len(CLASS_NAMES)} class probabilities on the last axis, got shape {p.shape}")
    return p @ CLASS_TO_FAMILY_MATRIX


def predict_family(probs12):
    """Family with the highest summed probability: a name for (12,), an array of names for (N, 12)."""
    pf = family_probs(probs12)
    idx = np.argmax(pf, axis=-1)            # first maximum on ties
    if pf.ndim == 1:
        return FAMILIES[int(idx)]
    return np.array([FAMILIES[i] for i in idx])
