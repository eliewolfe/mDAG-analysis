"""Count district graphs inside the existing, proven quantum equivalence classes.

This is a view of a complete search record. Neither the metagraph nor the
proof graph is pruned. See manuscript/district_census.md for the QC theorem.
"""
from dataclasses import dataclass
from typing import Iterator

from directed_structures import LabelledDirectedStructure
from equivalence_classes import UnlabelledId
from hypergraphs import LabelledHypergraph
from qc_gap_search import GapReport
from quantum_mDAG import QmDAG


def district_factors(g: QmDAG) -> Iterator[tuple[tuple[int, ...], QmDAG]]:
    """Yield (district, graph) in the parent's numeric labels.

    Singletons have classical kernels. Keep one free root per external parent
    and preserve the colours and the full child sets of the internal sources.
    A factor can have as many visible nodes as g.
    """
    for district in g.as_mDAG.numerical_districts:
        if len(district) < 2:
            continue
        edges = [(a, b) for a, b in g.directed_structure_instance.edge_list if b in district]
        vertices = tuple(sorted(district | {a for a, _ in edges}))

        def sources(h):
            return LabelledHypergraph(vertices, [f for f in h.simplicial_complex_as_sets if f <= district])

        yield tuple(sorted(district)), QmDAG(
            LabelledDirectedStructure(vertices, edges),
            sources(g.C_simplicial_complex_instance), sources(g.Q_simplicial_complex_instance))


@dataclass(frozen=True)
class Factorization:
    """One removed structure and the class keys for its nonsingleton districts."""
    parent_key: UnlabelledId
    structure: QmDAG
    factors: tuple[tuple[tuple[int, ...], UnlabelledId], ...]


class DistrictCensus:
    """Intersect each input class with the fundamental graphs, then count.

    The search status of a retained class applies to all its retained members.
    Count recoveries on the original denominator separately. Only an actual
    gap certificate for a factor suffices. A missing proof is inconclusive.
    """

    def __init__(self, report: GapReport):
        index = report.explorer.index
        if index is None or not all(index.is_class_key(k) for k in report.input_ids):
            raise ValueError("District counting requires a search over indexed all-quantum classes")
        self.members: dict[UnlabelledId, tuple[QmDAG, ...]] = {}
        self.removed: list[Factorization] = []
        self.mixed: set[UnlabelledId] = set()
        for key in report.input_ids:
            group = index.members(key)
            retained = []
            for g in group:
                if g.as_mDAG.fundamental_graphQ:
                    retained.append(g)
                else:
                    factors = tuple((district, index.key(h)) for district, h in district_factors(g))
                    self.removed.append(Factorization(key, g, factors))
            if retained:
                self.members[key] = tuple(retained)
                if len(retained) < len(group):
                    self.mixed.add(key)

        # Includes lower-order proofs (e.g. the quantum triangle via degradation).
        # Use only the current search record, so ablations remain meaningful.
        self.factor_proofs = report.proven_structure_ids() | report.proven.keys() | report.seed_keys.keys()
        self.recovered = {r.parent_key for r in self.removed
                          if any(k in self.factor_proofs for _, k in r.factors)} - report.proven.keys()
        self.excluded = set(report.input_ids) - self.members.keys()
        self.proven = self.members.keys() & report.proven.keys()
        self.remaining = [report.key(g) for g in report.remaining if report.key(g) in self.members]
        self.full_proven = report.proven.keys() | self.recovered
        self.counts = {
            'inputs': len(self.members),
            'proven': len(self.proven),
            'remaining': len(self.remaining),
            'structures': sum(map(len, self.members.values())),
            'structures proven': sum(len(self.members[k]) for k in self.proven),
            'structures remaining': sum(len(self.members[k]) for k in self.remaining),
            'classical classes of inputs': index.classical_classes(self.members),
        }

    def summary(self) -> str:
        c = self.counts
        return (f"District-irreducible census: {c['proven']} of {c['inputs']} quantum classes "
                f"({c['structures proven']} of {c['structures']} structures) have a gap. "
                f"{c['remaining']} open classes, {c['structures remaining']} open structures.\n"
                f"Retained {len(self.members) - len(self.mixed)} entirely fundamental and {len(self.mixed)} mixed "
                f"classes. Excluded {len(self.excluded)} entirely reducible classes and "
                f"{len(self.removed)} reducible structures in total.")
