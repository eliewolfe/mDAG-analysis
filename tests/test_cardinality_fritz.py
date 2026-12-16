"""The cardinality rule needs a particular experiment and an information bottleneck."""
from dataclasses import replace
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
