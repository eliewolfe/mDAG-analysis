"""Print a deterministic parity snapshot from a chosen mDAG source checkout."""
import itertools
import json
from pathlib import Path
import sys

import numpy as np


def snapshot(checkout):
    sys.path.insert(0, str(checkout))
    if (checkout / "support_backend.py").is_file():
        from support_backend import SupportTester, SmartSupportTesting, SupportTesting, one_off
    else:
        from supports import SupportTester, SupportTesting, one_off
        from supports_beyond_esep import SmartSupportTesting
    from directed_structures import DirectedStructure
    from hypergraphs import Hypergraph
    from mDAG_advanced import mDAG
    from supports_with_causal_sym import SupportTester_FullCausalSymmetry, SupportTester_PartyCausalSymmetry

    triangle = ((3, 4), (4, 5), (3, 5))
    result = {}
    graphs = {
        "separate": (((2,), (3,)), (2, 2)),
        "mixed": (((2,), (0, 2)), (3, 2)),
        "observed-only-parent": (((2,), (0,)), (2, 2)),
        "triangle": (triangle, (2, 2, 2)),
        "topologically-unordered": (((1, 2), (2,)), (2, 2)),
    }
    for label, (parents, cards) in graphs.items():
        events = list(itertools.product(*map(range, cards)))
        decisions = []
        for width in (2, 3):
            tester = SupportTester(parents, cards, width)
            partial = SupportTester(parents, cards, width - 1)
            for rows in itertools.combinations(events, width):
                rows = np.asarray(rows)
                decisions.append([bool(tester.feasibleQ_from_matrix(rows, name="mgh")),
                                  bool(partial.potentially_feasibleQ_from_matrix_pair(rows[1:], rows))])
        result[label] = decisions
    result["one-off"] = [one_off(((2,), (3,)), [(4, 1), (5, 3)], definite_events=required)
                         for required in ([], [(4, 1)], [(4, 1), (5, 3)])]
    for label, parents, cards, group in [
            ("shared", ((2,), (2,)), (2, 2), ((1, 0), (0, 1))),
            ("unequal", ((2,), (3,)), (2, 3), ((1, 0), (0, 1))),
            ("triangle", triangle, (2, 2, 2), tuple(itertools.permutations(range(3))))]:
        st = SupportTesting(parents, cards, 3, visible_automorphisms=group)
        result[label + "-catalogue"] = [
            st.unique_candidate_supports_as_compressed_integers.tolist(),
            st.unique_infeasible_supports_as_compressed_integers().tolist(),
            st.unique_infeasible_supports_as_expanded_integers().tolist(),
            st.unique_infeasible_supports_as_integers_unlabelled().tolist(),
        ]
    # All relations hold in this graph. The flags compare filtering, expansion,
    # then the SAT checks among the remaining canonical candidates.
    parents = ((3,), (4,), (5,))
    relations = (((0, 1), (), ()), ((0, 2), (1,), ()), ((0, 2), (), (1,)))
    st = SmartSupportTesting(parents, (2, 2, 2), 3, esep_relations=relations)
    result["filters"] = [
        st.infeasible_supports_due_to_dsep_as_compressed_integers.tolist(),
        st.infeasible_supports_due_to_esep_as_compressed_integers.tolist(),
        st.unique_infeasible_supports_beyond_esep_as_expanded_integers().tolist(),
    ]
    st = SupportTesting(parents, (2, 2, 2), 3, pp_relations=((2, (0, 1)),))
    result["perfect-prediction"] = st.unique_candidate_supports_as_compressed_integers.tolist()
    graph = mDAG(DirectedStructure([(0, 1), (1, 2)], 3), Hypergraph([], 3))
    result["graph-chain"] = list(map(int, graph.infeasible_binary_supports_n_events_unlabelled(3)))
    rows = np.asarray([(0, 0, 0), (1, 1, 1)])
    result["shared-response-tables"] = [
        bool(cls(triangle, (2, 2, 2), 2).feasibleQ_from_matrix(rows))
        for cls in (SupportTester_PartyCausalSymmetry, SupportTester_FullCausalSymmetry)]
    return result


if __name__ == "__main__":
    import contextlib
    # The historical catalogue reports progress to stdout.
    with contextlib.redirect_stdout(sys.stderr):
        result = snapshot(Path(sys.argv[1]).resolve())
    print(json.dumps(result, sort_keys=True, indent=1))
