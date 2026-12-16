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
ROLES = (1, 2, 3, 0)  # C,D,E,F in the article
SOURCES = [(0, 3), (1, 2, 3)]
TARGET = Q([(2, 3)], 4, SOURCES, [(0, 2)])


def placements(graph):
    return {dict(p)['seed']: dict(p) for p, child in CF.cardinality_steps(graph, CF.active_witnesses(SEEDS))
            if dict(p)['roles'] == ROLES and child is SEEDS[dict(p)['seed']]}


def test_distinct_experiments_on_the_same_target():
    steps = placements(TARGET)
    assert set(steps) == {BELL, IV}
    assert steps[BELL]['target_sizes'] == (2, 2, 2, 4)
    assert steps[IV]['target_sizes'] == (3, 2, 2, 4)
    assert steps[BELL]['recovery'] == 'keep E'
    assert steps[IV]['recovery'] == 'stitch E=D'
    evans = Q([(2, 1), (2, 3)], 4, [(0, 3)], [(0, 2), (1, 2, 3)])
    assert set(placements(evans)) == {EVANS}


@pytest.mark.parametrize('graph', [
    Q([(2, 3)], 4, SOURCES + [(0, 1)], [(0, 2)]),  # shared C,F source
    Q([(2, 3), (2, 0)], 4, SOURCES, [(0, 2)]),    # F reads D
    Q([(2, 3), (2, 1)], 4, SOURCES, [(0, 2)]),    # D feeds C, no Evans pair
    Q([(2, 3)], 4, SOURCES + [(0, 2)], []),       # no Bell pair
    Q([], 4, SOURCES, [(0, 2)]),                  # no message to E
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
    for c, e, d, o in product(bits, bits, range(3), bits):
        prob = 0
        for i, j in product(bits, repeat=2):
            v = (1, 3 * (-1)**c)
            click = Fraction(5, 63) * v[i] * v[j]
            left = click if d == 0 else ((i == j) - click) / 2
            yes = Fraction(1, 2) if e else int(i == j == 1)
            right = yes if o else (i == j) - yes
            prob += amplitudes[i] * amplitudes[j] * left * right / 10
        bell[c, e, d, o] = prob
    assert [bell[c, e, 0, 1] for c, e in product(bits, repeat=2)] == [
        Fraction(1, 14), Fraction(1, 7), Fraction(1, 14), 0]
    # Locality would imply I0 O0 + I1 O0 <= O0 + I0 (1-O1) + I1 O1.
    for i0, i1, o0, o1 in product(bits, repeat=4):
        assert i0 * o0 + i1 * o0 <= o0 + i0 * (1 - o1) + i1 * o1
    excess = (bell[0, 0, 0, 1] + bell[1, 0, 0, 1] - sum(bell[0, 0, d, 1] for d in range(3))
              - bell[0, 1, 0, 0] - bell[1, 1, 0, 1])
    assert excess == Fraction(3, 70)

    # Independent B=(e,o) and L=(c,t,r) on the target. E decodes the setting.
    joint = defaultdict(int)
    for e, o, c, t, r in product(bits, bits, bits, bits, (1, 2)):
        p_one = (Fraction(1, 10), Fraction(1, 2))[e]
        source_b = (p_one if o else 1 - p_one) / 2
        source_l = (Fraction(5, 7), Fraction(2, 7))[t] / 4
        if e != t:
            reports = {3 - r: 1}
        else:
            p_zero = (1 if o else Fraction(1, 9)) if e == 0 else int(o != c)
            reports = {0: p_zero, r: 1 - p_zero}
        for d, weight in reports.items():
            decoded = 1 - t if d == 3 - r else t
            assert decoded == e
            joint[c, decoded, d, o] += source_b * source_l * weight
    assert sum(joint.values()) == 1
    assert all(joint[k] == prob / 4 for k, prob in bell.items())
