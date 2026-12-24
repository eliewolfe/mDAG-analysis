"""Reproduce the finite checks in the guide with Python 3.10+ and no dependencies.

The universal statements about classical models require the proofs in the note.
"""

from collections import Counter
from itertools import product
from math import comb, isclose, log2, sqrt

BITS = (0, 1)
STAR = 2
S = (1 + 1 / sqrt(2)) / 2


def check_measurements():
    """Compute the 16 active probabilities from the local projectors on Phi+."""
    z = ((1, 0), (0, -1))
    x_pauli = ((0, 1), (1, 0))
    for x, y, a, b in product(BITS, repeat=4):
        # <Phi+|D tensor M|Phi+> = sum_ij D_ij M_ij / 2.
        born = 0
        for i, j in product(BITS, repeat=2):
            at_f = (z[i][j] + (-1)**y * x_pauli[i][j]) / sqrt(2)
            at_a = (z, x_pauli)[x][i][j]
            proj_f = ((i == j) + (-1)**b * at_f) / 2
            proj_a = ((i == j) + (-1)**a * at_a) / 2
            born += proj_f * proj_a / 2
        assert isclose(born, (S if a ^ b == x * y else 1 - S) / 2)


def check_single_pair():
    """Compare the G_d and G_g simulations separately at each error-bit value."""
    for error in BITS:
        two, three = Counter(), Counter()
        for y, b, v in product(BITS, repeat=3):
            x = y ^ v
            a = b ^ (x * y) ^ error
            two[y, b, x, a, x ^ v] += 1
        for y, b, z, ticket in product(BITS, BITS, BITS, range(1, 6)):
            if ticket == 1:
                x = 0
            elif ticket in (2, 3) and y == z:
                x = 1
            else:
                x = STAR
            a = 0 if x == STAR else b ^ (x * z) ^ error
            three[y, b, x, a, y] += 1
        assert sum(two.values()) == 8 and sum(three.values()) == 40
        for y, b, x, a, e in product(BITS, BITS, (0, 1, STAR), BITS, BITS):
            target = 0 if x == STAR else b ^ (x * y) ^ error
            weight = 6 if x == STAR else 2
            correct = e == y and a == target
            assert two[y, b, x, a, e] == int(correct and x != STAR)
            assert three[y, b, x, a, e] == (weight if correct else 0)


def check_five_pairs():
    """Sum out the two proposals and the fresh noise at each label on G_g.

    B is uniform conditional on Y. On active arms A xor B xor xY cancels U,
    so its law given Y,B is the same for every B. E always equals Y.
    """
    def noise(word, width):
        return S**(width - word.bit_count()) * (1 - S)**word.bit_count()

    for y in range(32):
        j, k = divmod(y, 4)
        counts = Counter()
        for c, d in product(range(8), range(4)):
            take_zero = 8 * noise(c ^ j, 3) / 5
            try_one = noise(d ^ k, 2)
            assert 0 <= take_zero <= 1 and 0 <= try_one <= 1
            prior = 1 / 32
            counts[STAR, 0] += prior * (1 - take_zero) * (1 - try_one)
            for t in range(4):
                counts[0, 4 * (c ^ j) + t] += prior * take_zero * noise(t, 2)
            for t in range(8):
                counts[1, 4 * t + (d ^ k)] += prior * (1 - take_zero) * try_one * noise(t, 3)
        assert isclose(counts[STAR, 0], 3 / 5)
        for x, word in product(BITS, range(32)):
            assert isclose(counts[x, word], noise(word, 5) / 5, rel_tol=1e-12)


def check_twenty_labels():
    """The table can recover 20 labels at the specified selection rates."""
    labels = list(product(range(5), range(4)))
    for j, k in labels:
        counts = Counter()
        for c, d in labels:
            if c == j:
                counts[1, c] += 1
            elif d == k:
                counts[0, d] += 1
            else:
                counts[STAR, 0] += 1
        assert counts == {(1, j): 4, (0, k): 4, (STAR, 0): 12}


def check_instrumental():
    """On page 11 the first two slices use the transposed active experiment."""
    for a0, a1 in product(BITS, repeat=2):
        possible = (a0 == 0 or a1 == 1, a0 == 0 or a1 == 0, a0 == 1)
        assert sum(possible) <= 2

    # The two active slices are indexed by the treatment b. At input y=2
    # treatment is set to 0 and the response is a fair bit.
    for y in BITS:
        total = wins = 0
        for b, a in product(BITS, repeat=2):
            prob = (S if a ^ b == b * y else 1 - S) / 2
            total += prob
            if a == (b if y == 0 else 0):
                wins += prob
        assert isclose(total, 1) and isclose(wins, S)
    assert isclose((2 * S + 0.5) / 3, (3 + sqrt(2)) / 6)

    # q = (3 + sqrt(2))/6 > m/d > 2/3. Binary divergence from 2/3 is
    # increasing there. Exponentiate 289 D(m/d || 2/3) > log_2(25).
    m, d = 167, 227
    assert 3 * m > 2 * d and (6 * m - 3 * d)**2 < 2 * d**2
    i, j = 289 * m, 289 * (d - m)
    assert (3 * m)**i * (3 * (d - m))**j > 25**d * (2 * d)**i * d**j


def check_contradiction():
    for a0, a1, b, y in product(BITS, repeat=4):
        wrong = (a0 ^ a1) != y
        assert int(wrong) <= int(a0 != b) + int((a1 ^ b) != y)

    # Entropy proof at 40, then at 37 using error < 293/1000.
    assert 100 > 2 * 7**2
    assert 3**12 * 7**28 > 25 * 5**40
    assert 1000**2 > 2 * 707**2
    assert 2**37000 * 293**10841 * 707**26159 > 25**1000 * 1000**37000

    # At 27 pairs the data imply E[D] < 8. The density cap implies E[D] > 8.
    assert 27**2 > 2 * 19**2
    mass = sum((9 - j) * comb(27, j) for j in range(9))
    assert mass == 5_315_067 and 25 * mass < 2**27

    # Cross-check by filling the smallest allowed distances first.
    remaining, cost = 2**27, 0
    for j in range(28):
        take = min(remaining, 25 * comb(27, j))
        cost += j * take
        remaining -= take
    assert remaining == 0 and cost == 9 * 2**27 - 25 * mass

    # Decimal values for the figure only.
    error = 2 * (1 - S)
    h = -error * log2(error) - (1 - error) * log2(1 - error)
    print(f"27 pairs: required mean distance <= {27 * error:.6f}, classical >= {cost / 2**27:.6f}.")
    for n in (36, 37, 40):
        print(f"{n} pairs: required >= {n * (1 - h):.9f} bits. Available <= {log2(25):.9f} bits.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Checks require Python assertions. Omit -O.")
    check_measurements()
    check_single_pair()
    check_five_pairs()
    check_twenty_labels()
    check_instrumental()
    check_contradiction()
    print("Born probabilities, classical examples and exact contradictions passed.")
