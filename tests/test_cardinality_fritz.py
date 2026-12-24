"""The cardinality rule needs a particular experiment and an information bottleneck."""
from collections import defaultdict
from dataclasses import replace
from fractions import Fraction
from itertools import product
import json

import pytest

import cardinality_fritz as CF
from gap_cache import GapCache
from known_QC_gaps import SEEDS, SEED_WITNESSES
import qc_gap_search as search
from test_fritz import Q

BELL = 'QG_Bell_Edge_Edge'
IV = 'QG_Instrumental_Edge'
EVANS = 'QG_Evans'
ROLES = (1, 2, 3, 0)  # X, A, Y, (B,Y) in the article
SOURCES = [(0, 3), (1, 2, 3)]
TARGET = Q([(1, 2), (1, 3), (2, 3)], 4, [(0, 3), (2, 3)], [(0, 2)])
COMMON_CAUSE = Q([(2, 3)], 4, SOURCES, [(0, 2)])


def placements(graph):
    return {dict(p)['seed']: dict(p) for p, child in CF.cardinality_steps(graph, CF.active_witnesses(SEEDS))
            if dict(p)['roles'] == ROLES and child is SEEDS[dict(p)['seed']]}


@pytest.mark.parametrize('graph', [TARGET, COMMON_CAUSE])
def test_distinct_experiments_on_the_same_target(graph):
    steps = placements(graph)
    assert set(steps) == {BELL, IV}
    assert steps[BELL]['target_sizes'] == (2, 2, 2, 4)
    assert steps[IV]['target_sizes'] == (3, 2, 2, 4)
    assert steps[BELL]['recovery'] == 'keep E'
    assert steps[IV]['recovery'] == 'stitch E=D'
    evans = Q([(2, 1), (2, 3)], 4, [(0, 3)], [(0, 2), (1, 2, 3)])
    assert set(placements(evans)) == {EVANS}


@pytest.mark.parametrize('graph', [
    Q([(2, 3)], 4, SOURCES + [(0, 1)], [(0, 2)]),  # shared X and joint-node source
    Q([(2, 3), (2, 0)], 4, SOURCES, [(0, 2)]),    # joint node reads A
    Q([(2, 3), (2, 1)], 4, SOURCES, [(0, 2)]),    # A feeds X, no Evans pair
    Q([(2, 3)], 4, SOURCES + [(0, 2)], []),       # no Bell pair
    Q([], 4, SOURCES, [(0, 2)]),                  # no message to Y
])
def test_cut_and_quantum_requirements(graph):
    assert not placements(graph)


@pytest.mark.parametrize('sizes', [(2, 2, 3, 2), (2, 2, None, 2), (2, 2), (2, 2, 2.0, 2)])
def test_missing_or_insufficient_bounds(monkeypatch, sizes):
    witness = replace(SEED_WITNESSES[BELL], sizes=sizes)
    monkeypatch.setitem(SEED_WITNESSES, BELL, witness)
    assert set(placements(TARGET)) == {IV}


def test_only_an_enabled_witness_authorizes_a_step(tmp_path):
    seeds = {BELL: SEEDS[BELL]}
    tricks = CF.cardinality_tricks(SEEDS)
    report = search.prove_gaps([TARGET], seeds, tricks=tricks, verbose=False)
    assert report.seed_hit[TARGET.unique_unlabelled_id] == BELL
    path = str(tmp_path / 'gaps.json')
    cache = GapCache(path)
    assert cache.record(report) == 1
    cache.save()
    assert len(GapCache.load(path, seeds)) == 1
    assert not GapCache.load(path, seeds, with_cardinality=False)
    for disabled in ({'unbounded': SEEDS[BELL]}, {BELL: SEEDS['QG_Bell_C_C']}):
        assert not search.prove_gaps([TARGET], disabled, tricks=tricks, verbose=False).proven
        assert not GapCache.load(path, disabled)
        with pytest.raises(ValueError, match='witness is unavailable'):
            search.add_stage(report, {}, seeds=disabled)
    data = json.loads((tmp_path / 'gaps.json').read_text())
    params = next(iter(data['entries'].values()))['chain'][0]['params']
    next(v for k, v in params if k == 'sizes')[2] = 3
    (tmp_path / 'gaps.json').write_text(json.dumps(data))
    assert not GapCache.load(path, seeds)


def test_three_report_counterexample():
    """Reproduce Table 1 from the quantum measurements and the classical extension."""
    bits = range(2)
    # Contract the effects against (3|00> + |11>)/sqrt(10) using rational entries.
    amplitudes = (3, 1)
    bell = {}
    for x, y, a, b in product(bits, bits, range(3), bits):
        prob = 0
        for i, j in product(bits, repeat=2):
            v = (1, 3 * (-1)**x)
            click = Fraction(5, 63) * v[i] * v[j]
            left = click if a == 0 else ((i == j) - click) / 2
            yes = Fraction(1, 2) if y else int(i == j == 1)
            right = yes if b else (i == j) - yes
            prob += amplitudes[i] * amplitudes[j] * left * right / 10
        bell[x, y, a, b] = prob
    assert [bell[x, y, 0, 1] for x, y in product(bits, repeat=2)] == [
        Fraction(1, 14), Fraction(1, 7), Fraction(1, 14), 0]
    # Locality would imply I0 B0 + I1 B0 <= B0 + I0 (1-B1) + I1 B1.
    for i0, i1, b0, b1 in product(bits, repeat=4):
        assert i0 * b0 + i1 * b0 <= b0 + i0 * (1 - b1) + i1 * b1
    excess = (bell[0, 0, 0, 1] + bell[1, 0, 0, 1] - sum(bell[0, 0, a, 1] for a in range(3))
              - bell[0, 1, 0, 0] - bell[1, 1, 0, 1])
    assert excess == Fraction(3, 70)

    # Independent M=(b,y), X and R=(t,r) on the target. Y decodes the setting.
    joint = defaultdict(int)
    for b, y, x, t, r in product(bits, bits, bits, bits, (1, 2)):
        p_one = (Fraction(1, 10), Fraction(1, 2))[y]
        source_m = (p_one if b else 1 - p_one) / 2
        source_xr = (Fraction(5, 7), Fraction(2, 7))[t] / 4
        if y != t:
            reports = {3 - r: 1}
        else:
            p_zero = (1 if b else Fraction(1, 9)) if y == 0 else int(b != x)
            reports = {0: p_zero, r: 1 - p_zero}
        for a, weight in reports.items():
            decoded = 1 - t if a == 3 - r else t
            assert decoded == y
            joint[x, decoded, a, b] += source_m * source_xr * weight
    assert sum(joint.values()) == 1
    assert all(joint[k] == prob / 4 for k, prob in bell.items())


def test_extra_settings_require_the_arrow_from_x():
    # Extend Table 1 by three measurements with uniform two-element supports.
    pairs = [(0, 1), (1, 2), (2, 0)]
    for pair in pairs:
        for y in range(2):
            reports = [pair[y ^ t] for t in range(2)]
            assert sorted(reports) == sorted(pair)
            assert all(pair.index(a) ^ t == y for t, a in enumerate(reports))
    assert not any(all(dec[i] != dec[j] for i, j in pairs)
                   for dec in product(range(2), repeat=3))


def test_two_settings_require_the_arrow_from_x():
    """Check Table 2, including the forced columns in any classical model."""
    columns = list(product(range(2), repeat=2))
    pairs = {(x, b, y): ((2*b, 2*b + 1) if x == 0 else (b ^ y, 2))
             for x in range(2) for b, y in columns}
    assert [pairs[1, b, y] for b, y in columns] == [(0, 2), (1, 2), (1, 2), (0, 2)]
    for x in range(2):
        counts = defaultdict(int)
        for b, y, r in product(range(2), repeat=3):
            a = pairs[x, b, y][y ^ r]
            position = a % 2 if x == 0 else int(a == 2)
            assert position ^ r == y
            counts[y, a] += 1
        assert all(counts[0, a] == counts[1, a] for a in range(4))
    for b, y in columns:
        for u in pairs[0, b, y]:
            v = pairs[1, b, y][0]
            assert [(i, j) for i, j in columns
                    if u in pairs[0, i, j] and v in pairs[1, i, j]] == [(b, y)]
    for pair in ((0, 1), (0, 2), (1, 2)):
        assert {y for (x, b, y), values in pairs.items() if values == pair} == {0, 1}
