"""Compare recent predictions with how the model behaved on the val photos at release.

PSI (population stability index) measures how far a distribution has moved. 0 = identical,
and above 0.25 is commonly read as a real change.
"""

from collections import Counter

import numpy as np

NUMBERS = ("brightness", "contrast", "objects", "confidence")


def describe(image: np.ndarray, scores: list[float], names: list[str]) -> dict:
    """What we remember about one prediction. The photo itself is never stored."""
    sample = image[::8, ::8]  # plenty for an average, and fast for large photos
    return {
        "brightness": round(float(sample.mean()), 2),
        "contrast": round(float(sample.std()), 2),
        "objects": len(scores),
        "confidence": round(sum(scores) / len(scores), 4) if scores else None,
        "classes": dict(Counter(names)),
    }


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    """PSI of two arrays of counts."""
    # Half a count in every group, so an empty group doesn't give infinity
    p, q = ((x + 0.5) / (x + 0.5).sum() for x in (expected, actual))
    return round(float(((q - p) * np.log(q / p)).sum()), 4)


def compare(reference: list[dict], recent: list[dict]) -> dict[str, float]:
    """PSI per feature."""
    result = {}
    for feature in NUMBERS:
        old, new = (
            np.array([r[feature] for r in rows if r[feature] is not None], float)
            for rows in (reference, recent)
        )
        # Ten groups that hold equally many reference photos
        edges = np.unique(np.quantile(old, np.linspace(0, 1, 11)[1:-1])) if len(old) else []
        old, new = (
            np.bincount(np.searchsorted(edges, x), minlength=len(edges) + 1) for x in (old, new)
        )
        result[feature] = psi(old, new)

    old, new = (
        sum((Counter(r["classes"]) for r in rows), Counter()) for rows in (reference, recent)
    )
    names = sorted(old | new)
    result["classes"] = psi(*(np.array([c[n] for n in names], float) for c in (old, new)))
    return result
