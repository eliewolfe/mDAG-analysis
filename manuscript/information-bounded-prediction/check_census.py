"""Find direct placements in the existing four-observable census without adding a seed."""

from itertools import permutations
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "Special Applications"), str(ROOT / "external/classical-supports")]

from cardinality_fritz import active_witnesses, cardinality_steps
from district_counting import DistrictCensus
from known_QC_gaps import SEEDS
from proving_QC_Gaps import run_search


def placements(graph):
    """Yield all matching role orders F,X,A,E and whether X and A share a source."""
    assert graph.is_all_quantum
    arrows = set(graph.directed_structure_instance.edge_list)
    sources = set(map(frozenset, graph.Q_simplicial_complex_instance.as_tuples))
    for f, x, a, e in permutations(graph.visible_nodes):
        allowed = {(f, x), (x, a), (x, e), (a, e)}
        if (x, a) not in arrows or not arrows <= allowed:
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
    witnesses = active_witnesses(SEEDS)
    count = 0
    for number, key in enumerate(census.remaining, 1):
        graph, = census.members[key]  # All 37 retained classes are singletons at this revision.
        for roles, shared_xa in placements(graph):
            count += 1
            assert not list(cardinality_steps(graph, witnesses))
            print(number, key, "roles", roles, "shared XA" if shared_xa else "separate XA")
            (shared if shared_xa else one_pair).add(number)

    # A class may have both sorts of placement. Count it once with the shorter proof.
    assert count == 14
    assert one_pair == {1, 9, 13, 32, 36}
    assert one_pair & shared == {1}
    assert shared - one_pair == {8, 11, 16, 31, 33, 34, 35, 37}
    covered = one_pair | shared
    assert len(covered) == 13 and len(census.remaining) - len(covered) == 24
    print(f"{count} placements. {len(covered)} direct matches. "
          f"{len(census.remaining) - len(covered)} left after direct proofs.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Checks require Python assertions. Omit -O.")
    check_open_classes()
