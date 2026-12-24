"""Small checks for the proposed proof. Run with Python 3, no dependencies."""

from collections import Counter
from itertools import product
from math import log2, sqrt

BITS = (0, 1)
STAR = 2


def check_single_pair():
    """Compare the one-pair simulation to the target separately for each error bit.

    Each ticket has probability 1/5, each of Y,B,Z has probability 1/2.
    The comparison is exact for any mixture of the two error-bit values.
    """
    for error in BITS:
        counts = Counter()
        for y, b, z, ticket in product(BITS, BITS, BITS, range(1, 6)):
            if ticket == 1:
                x = 0
            elif ticket in (2, 3) and y == z:
                x = 1
            else:
                x = STAR
            a = 0 if x == STAR else b ^ (x * z) ^ error
            e = y
            counts[y, b, x, a, e] += 1
        assert sum(counts.values()) == 40
        for y, b, x, a, e in product(BITS, BITS, (0, 1, STAR), BITS, BITS):
            target = 0 if x == STAR else b ^ (x * y) ^ error
            weight = 6 if x == STAR else 2
            expected = weight if e == y and a == target else 0
            assert counts[y, b, x, a, e] == expected


def check_contradiction():
    for a0, a1, b, y in product(BITS, repeat=4):
        wrong = (a0 ^ a1) != y
        assert int(wrong) <= int(a0 != b) + int((a1 ^ b) != y)

    # 1/sqrt(2) > 7/10, so the union bound gives error below 3/10.
    assert 100 > 2 * 7**2
    # Both the entropy and the Hamming-distance arguments reduce to this.
    assert 3**12 * 7**28 > 25 * 5**40

    # Decimal diagnostics only.
    error = 1 - 1 / sqrt(2)
    h = -error * log2(error) - (1 - error) * log2(1 - error)
    print(f"Required: {40 * (1 - h):.9f} bits. Available: {log2(25):.9f} bits.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Checks require Python assertions. Omit -O.")
    check_single_pair()
    check_contradiction()
    print("Single-pair simulation, parity implication and exact integer bound passed.")
