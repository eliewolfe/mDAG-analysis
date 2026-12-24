"""District counting uses every class member and leaves proof reachability alone."""
from collections import Counter

import pytest

from directed_structures import DirectedStructure
from district_counting import DistrictCensus, district_factors
from equivalence_classes import ClassIndex
from hypergraphs import Hypergraph
from known_QC_gaps import SEEDS
from qc_gap_search import prove_gaps
from quantum_mDAG import QmDAG, upgrade_to_QmDAG


def graph(n, edges, quantum, classical=()):
    return QmDAG(DirectedStructure(edges, n), Hypergraph(classical, n), Hypergraph(quantum, n))


def test_verma_and_disconnected_districts():
    verma = graph(4, [(0, 1), (1, 2), (2, 3)], [(1, 3)], [(0, 2)])
    factors = dict(district_factors(verma))
    assert set(factors) == {(0, 2), (1, 3)}
    bell = factors[1, 3]
    assert bell.exogenous_visible_nodes == {0, 2}
    assert bell.directed_structure_instance.edge_list == [(0, 1), (2, 3)]
    assert bell.Q_simplicial_complex_instance.as_tuples == ((1, 3),)
    assert bell.is_all_quantum and bell.as_mDAG.fundamental_graphQ
    assert factors[0, 2].C_simplicial_complex_instance.as_tuples == ((0, 2),)
    assert not list(district_factors(graph(3, [(0, 1), (1, 2)], [])))
    # Keep only arrows into the district, even when they share an input.
    g = graph(7, [(0, 1), (1, 3), (1, 4), (2, 5), (5, 6)],
              [(2, 3), (3, 4, 5)], [(0, 1), (2, 4)])
    h = dict(district_factors(g))[2, 3, 4, 5]
    assert h.number_of_visible == 5 and h.exogenous_visible_nodes == {0}
    assert h.directed_structure_instance.edge_list == [(0, 2), (0, 3), (1, 4)]
    assert h.C_simplicial_complex_instance.as_tuples == ((1, 3),)
    assert set(h.Q_simplicial_complex_instance.as_tuples) == {(1, 2), (2, 3, 4)}


def test_filter_every_member_and_preserve_class_paths():
    index = ClassIndex()
    # Disable search transformations while keeping seed lookups. Missing proofs must stay open.
    report = prove_gaps(index.inputs(4), SEEDS, tricks={}, index=index, verbose=False)
    snapshot = report.counts, len(report.explorer.edges)
    view = DistrictCensus(report)
    assert snapshot == (report.counts, len(report.explorer.edges))
    assert len(view.members) == 392
    assert len(view.mixed) == 11
    assert len(view.removed) == 116
    assert view.counts['structures'] == 880
    assert view.counts['classical classes of inputs'] == 342
    assert len([k for k in view.members if not index.representative(k).as_mDAG.fundamental_graphQ]) == 2
    assert sum(r.parent_key in view.mixed for r in view.removed) == 38
    assert sum(len(view.members[k]) for k in view.mixed) == 168
    assert any(all(k not in view.factor_proofs for _, k in r.factors) for r in view.removed)
    # The fixed points of the extraction agree with the independent structural
    # predicate across the entire four-node catalogue, including algebraic graphs.
    for m in index.quantum[4].dict_uniqind_unlabelled_mDAGs.values():
        g = upgrade_to_QmDAG(m)
        children = [h for _, h in district_factors(g)]
        assert all(h.as_mDAG.fundamental_graphQ for h in children)
        assert m.fundamental_graphQ == (len(children) == 1 and children[0].unique_id == g.unique_id)


@pytest.mark.slow
@pytest.mark.parametrize('cardinality', [False, True])
def test_two_independent_changes(proving_QC_Gaps, cardinality):
    report, _ = proving_QC_Gaps.run_search(deep=False, use_cache=False, verbose=False,
                                          with_cardinality=cardinality, engine='semigraphoid')
    view = DistrictCensus(report)
    index = report.explorer.index
    assert (len(report.proven), index.all_quantum_structures(report.proven)) == (
        (385, 951) if cardinality else (380, 935))
    assert (len(view.proven), view.counts['structures proven']) == (
        (355, 843) if cardinality else (350, 827))
    assert (len(view.remaining), view.counts['structures remaining']) == (
        (37, 37) if cardinality else (42, 53))
    numbers = {report.key(g): j for j, g in enumerate(report.remaining, 1)}
    assert sorted(numbers[k] for k in view.recovered) == ([1, 9, 33, 37] if cardinality else [4, 14, 38])
    assert (len(view.full_proven), index.all_quantum_structures(view.full_proven)) == (
        (389, 959) if cardinality else (383, 942))
    unresolved = Counter(r.parent_key for r in view.removed
                         if not any(k in view.factor_proofs for _, k in r.factors))
    assert {numbers[k]: n for k, n in unresolved.items()} == ({} if cardinality else {42: 1})
