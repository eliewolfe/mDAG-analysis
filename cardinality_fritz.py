"""Fritz prediction with a binary message. See manuscript/cardinality-aware-fritz.

The saved roles C, D, E, F, O denote X, A, Y, the joint node (B,Y), and B.
In the notation of the paper, Y=s(L,M)=g(L,A,N), A=alpha(M,N), X=xi(A,N).
At a fixed row l* where s varies, A must distinguish the answers U=s(l*,M)
for every N. Two possible reports imply H(A|U,N)=0. The witness also has
Y independent of (X,A), which permits an independent setting at the last
laboratory. The second field predicts Y. The converse is unnecessary.

The general theorem allows a tuple of reports. The matcher here implements
three verified four-vertex placements. The transition consumes a specified
seed experiment, never an arbitrary proof ending at the same graph.
"""
from dataclasses import dataclass
from itertools import permutations

import networkx as nx

from known_QC_gaps import (QG_Bell_Edge_Edge, QG_Evans, QG_Instrumental_Edge,
                           SEED_WITNESSES, SeedWitness)

TRICK = 'cardinality_fritz'
STAGE = 'Fritz, cardinality'


# A size bound alone never authorizes a placement. Check the labelled graph.
_PLANS = {
    'QG_Bell_Edge_Edge': ('CEDO', QG_Bell_Edge_Edge),
    'QG_Instrumental_Edge': ('CDO', QG_Instrumental_Edge),
    'QG_Evans': ('DCO', QG_Evans),
}


def _eligible(w):
    return (w.seed in _PLANS and w == SEED_WITNESSES.get(w.seed)
            and w.order == _PLANS[w.seed][0] and len(w.sizes) == len(w.order)
            and all(type(n) is int and n > 0 for n in w.sizes) and w.size('D') <= 2)


def active_witnesses(seeds):
    """Require the named graph with the correct vertex order, even with a class index."""
    return tuple(w for name, w in SEED_WITNESSES.items()
                 if w.seed == name and _eligible(w) and name in seeds
                 and seeds[name].unique_id == _PLANS[name][1].unique_id)


def certificate(w):
    """Metadata independent of the target labelling, also checked on cache reload."""
    n = w.size('E') if 'E' in w.order else w.size('D')
    return (('seed', w.seed), ('witness', w.name), ('order', w.order), ('sizes', w.sizes),
            ('target_sizes', (w.size('C'), w.size('D'), n, n * w.size('O'))),
            ('recovery', 'keep E' if 'E' in w.order else 'stitch E=D'))


def _placements(g):
    dag, roots = g.effective_DAG_data  # includes private randomness

    def share(x, y, quantum=False):
        return any({x, y} <= facet and (not quantum or kind == 'Q')
                   for kind, facet in roots.values())

    for c, d, e, f in permutations(g.visible_nodes):
        # The target must supply the interrupted quantum experiment.
        if not (dag.has_edge(d, e) and share(d, f, quantum=True) and share(e, f)):
            continue
        descendants = nx.descendants(dag, d)
        if f in descendants:
            continue
        if c in descendants:  # Evans keeps the other outgoing edge of D
            if not (dag.has_edge(d, c) and share(d, c, quantum=True)):
                continue
            orders = ('DCO',)
        else:
            if not (share(c, d) or dag.has_edge(c, d)):
                continue
            orders = ('CEDO', 'CDO')

        # Cut only to trace source influence. Each root must fit in one
        # independent block A, B or L. This also separates the three resources.
        cut = dag.copy()
        cut.remove_edges_from(list(cut.out_edges(d)))
        groups = ({e, f}, {d, f}, {c, d, e})
        if all(any(reached <= group for group in groups)
               for reached in (nx.descendants(cut, root) for root in roots)):
            yield (c, d, e, f), orders


def cardinality_steps(g, witnesses):
    """Yield the C,D,E,F roles and the exact seed witness, including its bounds."""
    if g.number_of_visible != 4:
        return
    eligible = [w for w in witnesses if _eligible(w)]
    if not eligible:
        return
    for roles, orders in _placements(g):
        for w in eligible:
            if w.order in orders:
                yield (('roles', roles),) + certificate(w), _PLANS[w.seed][1]


@dataclass(frozen=True)
class CardinalityRule:
    witnesses: tuple[SeedWitness, ...]

    def __call__(self, g):
        return cardinality_steps(g, self.witnesses)


def cardinality_tricks(seeds):
    return {TRICK: CardinalityRule(active_witnesses(seeds))}


def bind(tricks, seeds):
    """Restrict caller-supplied stages to the experiments enabled for this run."""
    if TRICK not in tricks:
        return tricks
    active = active_witnesses(seeds)
    selected = tuple(w for w in tricks[TRICK].witnesses if w in active)
    return {**tricks, TRICK: CardinalityRule(selected)}
