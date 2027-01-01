"""Registered exploratory likelihood ratio for a single prespecified ticket series."""


def evidence(hits, n):
    return (.05/.014168)**hits * (.95/.985832)**(n-hits)


def trace(scores, key):
    """Report both the current e-value and the first review trigger, if any."""
    hits, current, first = 0, 1., None
    previous = ''
    for n, row in enumerate(scores, start=1):
        if row['date'] <= previous:
            raise ValueError('expected unique chronological scores')
        previous = row['date']
        hits += bool(row['hits'][key])
        current = evidence(hits, n)
        if first is None and current >= 100:
            first = previous
    return current, first
