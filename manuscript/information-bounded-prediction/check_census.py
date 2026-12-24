"""Find direct placements in the existing four-observable census without adding a seed."""

from itertools import permutations
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "Special Applications")]

from district_counting import DistrictCensus
from proving_QC_Gaps import run_search


def placements(graph):
    """Yield all matching role orders F,X,A,E and whether X and A share a source."""
    assert graph.is_all_quantum
    arrows = set(graph.directed_structure_instance.edge_list)
    sources = set(map(frozenset, graph.Q_simplicial_complex_instance.as_tuples))
    for f, x, a, e in permutations(graph.visible_nodes):
        required = {(f, x), (x, a)}
        into_e = arrows - required
        if not required <= arrows or not into_e or not into_e <= {(x, e), (a, e)}:
            continue
        upstream = {frozenset((f, a)), frozenset((f, e))}
        if not upstream <= sources:
            continue
        other = sources - upstream
        if all(group <= {x, a, e} for group in other):
            yield (f, x, a, e), any({x, a} <= group for group in other)


def check_open_classes():
    report, _ = run_search(deep=False, use_cache=False, verbose=False, engine="semigraphoid")
    census = DistrictCensus(report)
    assert (len(census.proven), len(census.remaining)) == (355, 37)
    one_pair, shared = set(), set()
    for number, key in enumerate(census.remaining, 1):
        graph, = census.members[key]  # All 37 retained classes are singletons at this revision.
        for roles, shared_xa in placements(graph):
            print(number, key, "roles", roles, "shared XA" if shared_xa else "separate XA")
            (shared if shared_xa else one_pair).add(number)

    # A class may have both sorts of placement. Count it once with the shorter proof.
    assert one_pair == {1, 9, 13, 32, 36}
    assert one_pair & shared == {1}
    assert shared - one_pair == {8, 11, 16, 31, 33, 34, 35, 37}
    covered = one_pair | shared
    print(f"Direct matches: {len(covered)}. Conditional remainder: {len(census.remaining) - len(covered)}.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Checks require Python assertions. Omit -O.")
    check_open_classes()
