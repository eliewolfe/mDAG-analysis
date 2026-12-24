"""Pins the 4-node QC-gap census (cache disabled); run with `pytest -m slow`. The default engine (semigraphoid
closure) takes about a minute; the cross-check against the LP needs mosek and about two minutes. All counts are over
quantum observational equivalence classes (equivalence_classes.ClassIndex)."""
import importlib.util

import pytest

HAVE_MOSEK = importlib.util.find_spec("mosek") is not None

# The inputs: the 426 quantum equivalence classes of the four-node mDAGs with every latent quantum that are not
# provably algebraic (996 structures up to relabelling, in 376 classical classes); every seed (three- and four-node)
# is known from the start and the two Bell seed classes are inputs proven by identity (manuscript/piggybacks.md,
# Section 1). The lookups (degradation, upward) are part of every group.
EXPECTED_COUNTS = {
    'inputs': 426,
    'proven': 385,
    'remaining': 41,
    'labelled_inputs': 426,
    'structures': 996,
    'structures proven': 951,
    'structures remaining': 45,
    'classical classes of inputs': 376,
    'classical classes of proven': 335,
    'classical classes of remaining': 41,
    'classical classes with proven and unproven': 0,
    'with identity': 2,
    'with PD': 349,
    'with node_stitching': 12,
    'with conditioning': 63,
    'with naive_marginalization': 173,
    'with teleportation_marginalization': 181,
    'with marginalization (either kind)': 181,
    'only via identity': 0,
    'only via PD': 169,
    'only via node_stitching': 0,
    'only via conditioning': 15,
    'only via naive_marginalization': 0,
    'only via teleportation_marginalization': 9,
    'only via marginalization (either kind)': 11,
}

# The cascade: the elementary stage (identity included), the parent piggyback, four d-separation Fritz stages and
# four closure Fritz stages, followed by the cardinality certificate. The cumulative stage counts (by the stage in which each transition was recorded) must
# agree with the rungs of the ladder (by the recorded parameters).
EXPECTED_STAGES = [
    ('elementary', 374),
    ('Fritz, parent predictor', 377),
    ('Fritz, unsplit target, unsplit predictor, d-separation', 378),
    ('Fritz, unsplit target, split predictor, d-separation', 378),
    ('Fritz, split target, unsplit predictor, d-separation', 378),
    ('Fritz, split target, split predictor, d-separation', 379),
    ('Fritz, unsplit target, unsplit predictor, semigraphoid closure', 379),
    ('Fritz, unsplit target, split predictor, semigraphoid closure', 380),
    ('Fritz, split target, unsplit predictor, semigraphoid closure', 380),
    ('Fritz, split target, split predictor, semigraphoid closure', 380),
    ('Fritz, cardinality', 385),
]
EXPECTED_LADDER = [count for _, count in EXPECTED_STAGES]

EXPECTED_CERTIFICATES = {('certificate', 'parent'): 805, ('certificate', 'dsep'): 388, ('certificate', 'relabel'): 37,
                         ('certificate', 'failed'): 659}


def _expected_stages(engine):
    """EXPECTED_STAGES with the stage names of `engine` (the closure stages are named after it)."""
    from qc_gap_search import _RUNGS, _rung_name
    names = ['elementary'] + [_rung_name(*rung, engine=engine) for rung in _RUNGS]
    assert [name for name, _ in EXPECTED_STAGES] == ['elementary'] + [_rung_name(*rung) for rung in _RUNGS]
    return list(zip(names, [count for _, count in EXPECTED_STAGES]))


def _check(report, cache, proving_QC_Gaps, engine=None):
    from qc_gap_search import ladder
    assert cache is None
    assert report.counts == EXPECTED_COUNTS
    assert report.stage_counts == _expected_stages(engine)
    rungs = [proven for _, proven, _ in ladder(report)]
    assert rungs == EXPECTED_LADDER
    assert rungs == [count for _, count in EXPECTED_STAGES]
    # Every proven class has a certificate ending at a named seed class (a '+'-joined name when several seeds
    # share a class).
    seed_names = set(report.seeds)
    for gid in report.proven:
        assert all(part in seed_names for part in report.seed_hit[gid].split('+'))


@pytest.mark.slow
def test_search_counts(proving_QC_Gaps):
    """The census with the default engine, the semigraphoid closure."""
    import quantum_mDAG as QM
    QM.ENTROPIC_STATS.clear()
    report, cache = proving_QC_Gaps.run_search(deep=False, verbose=False, with_entropic=True, use_cache=False, engine='semigraphoid')
    _check(report, cache, proving_QC_Gaps)
    stats = {k: v for k, v in QM.ENTROPIC_STATS.items() if k[0] == 'certificate'}
    assert stats == EXPECTED_CERTIFICATES
    assert QM.ENTROPIC_STATS[('engine', 'semigraphoid')] == EXPECTED_CERTIFICATES[('certificate', 'relabel')]


@pytest.mark.slow
@pytest.mark.skipif(not HAVE_MOSEK, reason="mosek not installed")
def test_search_counts_with_both_engines_agree(proving_QC_Gaps):
    """The closure and the LP certify exactly the same candidate steps on the whole census."""
    import entropic_lp
    import quantum_mDAG as QM
    QM.ENTROPIC_STATS.clear()
    QM.ENGINE_DISAGREEMENTS.clear()
    report, cache = proving_QC_Gaps.run_search(deep=False, verbose=False, with_entropic=True, use_cache=False, engine='both')
    _check(report, cache, proving_QC_Gaps, engine='both')
    assert QM.ENGINE_DISAGREEMENTS == []
    assert ('engine', 'entropic') not in QM.ENTROPIC_STATS     # the LP never certified what the closure had not
    assert entropic_lp.TIMEOUTS[0] == 0

@pytest.mark.slow
def test_open_class_hierarchy(proving_QC_Gaps):
    """manuscript/open_classes.md, 1.2: with each open class declared a known gap in turn, the open classes that
    become proven. No surviving class entails another. The census records every transition out of an unproven class, so this is reachability."""
    report, _ = proving_QC_Gaps.run_search(deep=False, verbose=False, with_entropic=True, use_cache=False, engine='semigraphoid')
    open_keys = [report.key(g) for g in report.remaining]
    assert len(open_keys) == 41
    reach = {key: report.explorer.reachable(key) for key in open_keys}
    follows = {i + 1: sorted(j + 1 for j, other in enumerate(open_keys) if other != key and key in reach[other])
               for i, key in enumerate(open_keys)}
    assert {i: lower for i, lower in follows.items() if lower} == {}


@pytest.mark.slow
def test_census_is_closed_and_the_equality_adds_nothing(proving_QC_Gaps):
    """manuscript/piggybacks.md 9.1 ("any known gap, in any order"): rerunning the census with every proven class
    and structure declared known from the start leaves the same classes open, so nothing is gained by restarting
    as gaps become known. And manuscript/kpc_figure4_vs_code.md, Section 6: on the open classes, giving the closure
    the perfect correlation in both directions certifies exactly the steps the one-directional prediction does."""
    import qc_gap_search as S
    from conftest import load_special_application
    from known_QC_gaps import SEEDS
    report, _ = proving_QC_Gaps.run_search(deep=False, verbose=False, with_entropic=True, use_cache=False, engine='semigraphoid')
    open_keys = [report.key(g) for g in report.remaining]
    index = report.explorer.index
    known = {f'known:{i}': key for i, key in enumerate(sorted(report.proven_structure_ids()))}
    again = S.prove_gaps(proving_QC_Gaps.census_inputs(index), SEEDS, stages=S.default_stages(max_visible=5),
                         max_visible=5, verbose=False, known=known, index=index)
    assert {again.key(g) for g in again.remaining} == set(open_keys)
    checks = load_special_application("kpc_figure4_checks")
    (tally,) = checks.part_4(index, (("the 41 open classes", open_keys),)).values()
    assert (tally['pairs'], tally['the census step certifies'], tally['both directions certify (either candidate)']) == (344, 98, 98)
    assert tally['both directions and the census step disagree'] == 0


@pytest.mark.slow
def test_census_experiments():
    """The experiments quoted beside the census (manuscript/piggybacks.md 1.1, 7.9, 8.10, 9.3, 9.5 and 10.2), as
    measured by Special Applications/census_experiments.py."""
    from conftest import load_special_application
    experiments = load_special_application("census_experiments")
    index = experiments.census.build_index(verbose=False)
    baseline = experiments.census_with_tally(index, engine='semigraphoid')
    assert baseline[1] == {'parent': 805, 'dsep': 388, 'relabel': 37, 'failed': 659}

    # "only via" of 1.1: (whole record, of which proven through a Fritz step, elementary stage alone)
    assert experiments.only_via_by_stage(baseline[0]) == {
        'PD': (169, 0, 169), 'node_stitching': (0, 0, 0), 'conditioning': (15, 1, 14),
        'naive_marginalization': (0, 0, 0), 'teleportation_marginalization': (9, 4, 5),
        'marginalization (either kind)': (11, 4, 7)}

    direct = experiments.experiment_cardinality(index, baseline)
    bell = direct['QG_Bell_Edge_Edge']
    assert bell == direct['QG_Instrumental_Edge']
    assert len(bell['new classes']) == 5
    assert (bell['assignments'], bell['structures'], bell['classes'], bell['new structures']) == (30, 28, 9, 16)
    assert direct['QG_Evans'] == {'assignments': 10, 'structures': 10, 'classes': 10,
                                  'new structures': 0, 'new classes': []}

    cost = experiments.experiment_closure_cost(index)
    assert (cost['closure calls'], cost['relabel applicable']) == (696, 688)
    assert cost['seconds in the closure'] < 5            # 0.8 on the reference machine

    descendants = experiments.experiment_descendants(index, baseline)
    assert descendants['same proven classes']
    assert (descendants['checks beyond d-separation'], descendants['checks without descendants']) == (1332, 696)
    assert len(descendants['steps only a descendant certifies']) == 6
    assert {(s, x) for _, s, x, *_ in descendants['steps only a descendant certifies']} == {(1, 3)}
    assert (descendants['structures'], descendants['classes'], descendants['class sizes']) == (3, 1, [5])
    assert descendants['classes proven'] == [False]

    exit_off = experiments.experiment_early_exit(index, baseline)
    assert (exit_off['checks with the exit'], exit_off['checks without']) == (696, 706)
    assert (exit_off['certified with the exit'], exit_off['certified without']) == (37, 46)
    assert exit_off['same proven classes'] and exit_off['same database'] and exit_off['database keys'] == 429

    assert experiments.experiment_markov_target_set(index)['certified by markov'] == 0

    deletions = experiments.experiment_sub_maximal_deletions(index)
    assert (deletions['structures'], deletions['pairs']) == (996, 2241)
    assert deletions['by parents deleted'] == {1: 1276, 2: 790, 3: 162, 4: 13}
    assert (deletions['pairs with a strict sub-deletion'], deletions['structures with one']) == (965, 507)

    recolourings = experiments.experiment_recolourings(index, baseline)
    assert (recolourings['recolourings'], recolourings['proven by the elementary tricks'],
            recolourings['of these not in the database']) == (8756, 5082, 3829)
