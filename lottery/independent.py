"""Independent per-position Dirichlet-categorical lottery baseline."""
from collections import Counter


def ticket(first: list[str]) -> str:
    """Predict the joint posterior mode for the next draw, breaking ties low."""
    if any(len(s) != 6 or not s.isascii() or not s.isdigit() for s in first):
        raise ValueError("Expected six ASCII digits per draw")
    digits = "0123456789"
    result = []
    for i in range(6):
        counts = Counter(s[i] for s in first)
        # Symmetric Dirichlet(1,...,1) prior, one categorical model per position.
        result.append(max(digits, key=lambda d: (counts[d] + 1) / (len(first) + 10)))
    return "".join(result)
