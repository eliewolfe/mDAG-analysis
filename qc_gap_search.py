"""
Breadth-first search over causal structures connected by piggyback tricks.

A piggyback reduces a target to a familiar graph. A quantum-classical gap on the familiar graph proves a gap
on the target, subject to any witness requirements. Cardinality steps end at a specific seed experiment. Every
transition is recorded with its provenance (which trick, with which parameters, from which structure), so that each
discovered gap comes with a human-readable certificate, and so that reachability restricted to any subset of tricks is
a cheap graph query over the recorded transitions. Structures are identified up to relabelling by their unlabelled id;
each id is expanded exactly once (all tricks are label-equivariant).

With a `ClassIndex` (equivalence_classes.py) the unit of the search is the quantum observational equivalence class
instead of the structure: every structure is keyed by its class (the smallest unlabelled id among the class's
all-quantum members; a hybrid that lifts by the class of its lift; anything else by its own id), a class is expanded
by applying the tricks to every member, and a class is proven as soon as any member reaches a known gap. The
`Transition` then records which member it was applied to (`via`) and which structure it produced (`produced`).
"""
from __future__ import annotations

import warnings
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

from quantum_mDAG import QmDAG
import cardinality_fritz as CF
from known_QC_gaps import SEEDS

if TYPE_CHECKING:   # pragma: no cover
    from equivalence_classes import ClassIndex

UnlabelledId = Tuple[int, int, int, int]

# Bump a piggyback's version when its map or its admissibility rule changes; cached proofs that relied on it are
# then discarded (gap_cache.py). Fritz-type tricks share the mechanism but are versioned separately.
PIGGYBACK_VERSIONS: Dict[str, int] = {
    'metagraph': 4,                    # the class keys and the upward rule rest on the metagraph rules (structural
                                       #   dominance, face splitting, the premeasurable HLP rule, the lift); every
                                       #   cached proof of a class-keyed search carries this version
                                       #   2: the quantum HLP rule by pre-measurement of the other facet members, and
                                       #   the lift of facets with at most one non-premeasurable member
                                       #   3: quantum classes use face splitting only for the families that no other
                                       #   facet touches (mDAG.quantum_splittable_families); strong face splitting
                                       #   (arXiv:2502.07891, Proposition 8) is kept for the classical classes
                                       #   4: quantum HLP Rule A admits a single facet when every other member
                                       #   sees all of the origin's visible parents
    'upward': 1,                       # gap(G') for G' structurally above G in G's classical class (lookup only)
    # 'identity' (an input that is a seed class) is a report label, not a transition: no version.
    'PD': 1,
    'node_stitching': 2,               # outcomes may have children
    'conditioning': 4,                 # 1 visible grandparents; 2 latent grandparents; 3 guessing parents' children;
                                       #   4 condition 3 dropped (the conditioned node recomputes its parents)
    'naive_marginalization': 1,
    'teleportation_marginalization': 1,
    'degradation': 1,                  # quantum source to classical source (lookup only)
    CF.TRICK: 1,                       # prediction through a binary message, tied to a seed witness
    'Fritz': 8,                        # 1 original; 2 common/others; 3 predictors removed soundly; 4 unified trick:
                                       #   d-separation first, LP (relabel targets) on failure, both predictor modes;
                                       #   5 one deletion per (target, predictor set), no noise-only deletions,
                                       #   redundant sub-facets cleaned; 6 predictor-first with joint target sets
                                       #   (d-separation) and uniform params; 7 params name split/unsplit targets and
                                       #   predictors (the same steps); 8 the parent piggyback as its own stage with
                                       #   the maximal deletion and the certificate 'parent'; the certified stages
                                       #   draw on latent siblings that are not visible parents
}


@dataclass(frozen=True)
class Transition:
    trick: str
    params: Tuple
    source: UnlabelledId
    target: UnlabelledId
    via: Optional[UnlabelledId] = None        # the structure (a member of `source`) the params apply to
    produced: Optional[UnlabelledId] = None   # the structure the trick produced (a member of `target`)


# --------------------------------------------------------------------------------------------------
# The trick registry: name -> (QmDAG -> iterable of (params, child QmDAG)). Every piggyback is implemented as a
# method of QmDAG (its "PIGGYBACKS AS THE SEARCH APPLIES THEM" section); this module only names them, groups them
# into stages and searches. Children may be any size; the explorer applies the visible-node bounds.
# --------------------------------------------------------------------------------------------------

Trick = Callable[[QmDAG], Iterable[Tuple[Tuple, QmDAG]]]


def degradation(g: QmDAG) -> Iterable[Tuple[Tuple, QmDAG]]:
    """Quantum source to classical source: a gap in any degradation of g is a gap in g. A *lookup* trick: the
    explorer registers the degradations of every structure it meets and never expands them (see ClosureExplorer)."""
    return g.degradation_steps()


def elementary_tricks(max_visible: int = 5, districts_check: bool = False,
                      strict_conditioning: bool = True) -> Dict[str, Trick]:
    """The node-count-reducing piggybacks: point distribution, node stitching, conditioning, marginalization."""
    return {
        'PD': lambda g: g.pd_steps(),
        'node_stitching': lambda g: g.node_stitching_steps(),
        'conditioning': lambda g: g.conditioning_steps(strict_latents=strict_conditioning),
        'naive_marginalization': lambda g: g.marginalization_steps(apply_teleportation=False, districts_check=districts_check),
        'teleportation_marginalization': lambda g: g.marginalization_steps(apply_teleportation=True, districts_check=districts_check),
    }


def fritz_tricks(max_visible: int = 5, predictor_mode: str = 'unsplit', target_modes: Tuple[str, ...] = ('unsplit', 'split'),
                 use_lp: bool = True, pool: str = 'siblings', allow_descendants: bool = False,
                 max_predictors: int = 1, max_targets: Optional[int] = None, lp_markov_target: bool = False,
                 lp_only: bool = False, engine: Optional[str] = None,
                 predictor_modes: Optional[Tuple[str, ...]] = None) -> Dict[str, Trick]:
    """The Fritz trick (name 'Fritz'): QmDAG.fritz_steps once per target mode in `target_modes` ('unsplit', 'split')
    and per predictor mode in `predictor_modes` (default: the single `predictor_mode`, 'unsplit' or 'split'); `pool`
    is 'siblings' (the certified piggybacks, manuscript 6.6 and Section 7), 'parents' (the parent piggyback, 6.5) or
    'siblings+parents', and `allow_descendants` widens the pool (manuscript 8.1, 8.10); `max_predictors` allows joint predictor sets; `max_targets` bounds the joint target sets of
    one predictor (all by default; 1 disables them); lp_markov_target=True also tries the
    `markov` target set after `relabel` fails (it never decided an input in the four-node census, 9.3);
    lp_only=True emits only the single steps the beyond-d-separation engine certifies (the entropic stages of the
    cascade); `engine` is 'semigraphoid' (default), 'lp' or 'both' (quantum_mDAG.DEFAULT_ENGINE, manuscript 7.9)."""
    from quantum_mDAG import DEFAULT_ENGINE, ENGINES
    engine = engine or DEFAULT_ENGINE
    if engine not in ENGINES:
        raise ValueError(f"unknown certificate engine {engine!r}; choose one of {ENGINES}")
    if (use_lp or lp_only) and engine in ('lp', 'both'):
        try:
            import mosek  # noqa: F401
        except ImportError:
            if engine == 'lp':
                raise ImportError("engine 'lp' needs mosek; install it (poetry install --with lp) or use the "
                                  "semigraphoid engine") from None
            warnings.warn("mosek is not installed; engine 'both' runs the semigraphoid closure alone.")
            engine = 'semigraphoid'

    modes = predictor_modes or (predictor_mode,)

    def fritz(g: QmDAG) -> Iterable[Tuple[Tuple, QmDAG]]:
        for pm in modes:
            for target_mode in target_modes:
                yield from g.fritz_steps(target_mode=target_mode, predictor_mode=pm, use_lp=use_lp, pool=pool,
                                         allow_descendants=allow_descendants, max_predictors=max_predictors,
                                         max_targets=max_targets, lp_markov_target=lp_markov_target, max_visible=max_visible,
                                         lp_only=lp_only, engine=engine)
    return {'Fritz': fritz}


def default_tricks(max_visible: int = 5, max_predictors: int = 1, districts_check: bool = False,
                   predictor_mode: str = 'unsplit', strict_conditioning: bool = True) -> Dict[str, Trick]:
    """Elementary tricks plus the Fritz trick with unsplit predictors and the d-separation certificate only (no
    LP): the tricks of a single exhaustive closure."""
    return {**elementary_tricks(max_visible, districts_check, strict_conditioning),
            **fritz_tricks(max_visible, predictor_mode=predictor_mode, max_predictors=max_predictors, use_lp=False)}


Stage = Tuple[str, Dict[str, Callable], bool, Optional[FrozenSet[str]], bool]   # (name, tricks, roots_only, follow-up tricks, early exit)


def default_stages(max_visible: int = 5, with_entropic: bool = True, with_split_predictors: bool = True,
                   max_predictors: int = 1, districts_check: bool = False, strict_conditioning: bool = True,
                   pool: str = 'siblings', allow_descendants: bool = False, max_targets: Optional[int] = None,
                   lp_markov_target: bool = False, engine: Optional[str] = None,
                   with_cardinality: bool = True) -> List[Stage]:
    """The cascade (manuscript 9.1), cheapest first; each stage runs only on the inputs the earlier ones left
    unproven, and every structure proven in a stage is a known gap for the next.
    (1) The elementary reductions, closed over everything reachable from every input.
    (2) The parent piggyback (manuscript 6.5): a visible parent predicts the target, the target keeps that edge
    only, no certificate; both target modes and both predictor modes in one stage, every root recorded in full.
    (3-6) Four d-separation Fritz stages over the latent siblings, one per pair of modes (unsplit target & unsplit
    predictor, unsplit target & split predictor, split target & unsplit predictor, split target & split predictor),
    each applied once to each still-unproven input with elementary follow-up ("depth one"); within a root everything
    is recorded, breadth-first (no early exit): the test is cheap, and recording every d-separation route keeps the
    recorded routes, and the database of proven structures, independent of the order in which a root's predictors
    are tried.
    (7-10) The same four modes with the entropic certificate (the semigraphoid closure by default, the LP with
    engine='lp', both with engine='both'), single targets only, each root stopping at its first success (early
    exit); with_entropic=False omits them. The engine tries the `relabel` target set only (lp_markov_target=True
    turns the `markov` set back on; it never decided an input in the four-node census).
    (11) Cardinality-aware prediction with a certified seed witness. No LP is required.
    The predictor pool of the certified stages is the latent siblings of the target that are not its visible parents
    nor its descendants (`pool`); allow_descendants=True keeps the descendants (the experiment of manuscript 8.10).
    Joint predictor sets are available (max_predictors) but off; max_targets bounds the joint target sets."""
    if pool != 'siblings':
        raise ValueError("the certified stages draw on the latent siblings only (pool='siblings'); the visible parents "
                         "are the parent stage, which the cascade always runs")
    common = dict(max_visible=max_visible, allow_descendants=allow_descendants,
                  max_predictors=max_predictors, lp_markov_target=lp_markov_target, engine=engine)
    elementary = elementary_tricks(max_visible, districts_check, strict_conditioning)
    reductions = frozenset(elementary)
    names = [name for name, _ in CASCADE]
    stages: List[Stage] = [(names[0], elementary, False, None, False)]
    predictor_modes = ('unsplit', 'split') if with_split_predictors else ('unsplit',)
    stages.append((names[1], fritz_tricks(predictor_modes=predictor_modes, target_modes=('unsplit', 'split'), use_lp=False,
                                          pool='parents', max_targets=max_targets, **common), True, reductions, False))
    plan = [('unsplit', 'unsplit'), ('unsplit', 'split'), ('split', 'unsplit'), ('split', 'split')]
    for i, (target_mode, predictor_mode) in enumerate(plan):
        if predictor_mode == 'split' and not with_split_predictors:
            continue
        stages.append((names[2 + i], fritz_tricks(predictor_mode=predictor_mode, target_modes=(target_mode,), use_lp=False,
                                                  pool=pool, max_targets=max_targets, **common), True, reductions, False))
    if with_entropic:
        for i, (target_mode, predictor_mode) in enumerate(plan):
            if predictor_mode == 'split' and not with_split_predictors:
                continue
            stages.append((_rung_name(True, target_mode, predictor_mode, engine),
                           fritz_tricks(predictor_mode=predictor_mode, target_modes=(target_mode,), lp_only=True, pool=pool,
                                        **common),
                           True, reductions, True))
    if with_cardinality:
        stages.append((CF.STAGE, CF.cardinality_tricks(SEEDS), True, reductions, False))
    return stages


MARGINALIZATION_TRICKS = frozenset({'naive_marginalization', 'teleportation_marginalization'})

# For the report, "provable with T" uses the tricks in the group, and "provable only via T" removes just the trick
# itself from the full set. The Fritz trick is only meaningful together with marginalization (its outputs are
# typically larger than the original and need to be reduced), so its group includes the marginalizations.
FRITZ_TRICKS_ALL = frozenset({'Fritz', CF.TRICK})
LOOKUP_TRICKS = frozenset({'degradation', 'upward'})   # always allowed: part of what "known" means
# "Provable with T alone" and "provable only via T" are reported for the elementary reductions only; the expensive
# trick is assessed by the cumulative ladder. The lookups (degradation, upward) are part of every group; 'identity'
# alone counts the inputs that are seeds.
TRICK_GROUPS_FOR_REPORT: Dict[str, Tuple[FrozenSet[str], FrozenSet[str]]] = {
    name: (frozenset(group) | (LOOKUP_TRICKS if group else frozenset()), frozenset(removed)) for name, (group, removed) in {
        'identity': (set(), set()),    # no transitions at all: exactly the inputs that are seed classes
        'PD': ({'PD'}, {'PD'}),
        'node_stitching': ({'node_stitching'}, {'node_stitching'}),
        'conditioning': ({'conditioning'}, {'conditioning'}),
        'naive_marginalization': ({'naive_marginalization'}, {'naive_marginalization'}),
        'teleportation_marginalization': ({'teleportation_marginalization'}, {'teleportation_marginalization'}),
        'marginalization (either kind)': (MARGINALIZATION_TRICKS, MARGINALIZATION_TRICKS),
    }.items()}


# --------------------------------------------------------------------------------------------------
# The explorer
# --------------------------------------------------------------------------------------------------

class ClosureExplorer:
    """Expands structures under `tricks`. `lookup_tricks` (by default the degradation piggyback, and the upward rule
    when an index is given) are applied once to every structure registered, their children are recorded as
    transitions but never expanded: they only serve to recognise a known gap (a structure is known as soon as one
    of its lookups is), so their cost is one id computation per child and no search.

    With `index` (a ClassIndex) the keys are quantum equivalence classes: `register` maps a structure to its class,
    `representatives[key]` is the class representative, every member of a class is expanded, and `structures`
    keeps every labelled structure met by its own unlabelled id (certificates print the member a step was applied
    to and the structure it produced)."""
    def __init__(self, tricks: Dict[str, Callable], max_visible: int = 5, min_visible: int = 3,
                 max_states: int = 200000, lookup_tricks: Optional[Dict[str, Callable]] = None,
                 index: Optional["ClassIndex"] = None) -> None:
        self.tricks = dict(tricks)
        self.cardinality_rule = tricks.get(CF.TRICK)
        self.index = index
        if lookup_tricks is None:   # the defaults: degradation, plus whatever the class index contributes (upward)
            lookup_tricks = {'degradation': degradation, **(index.lookup_tricks() if index is not None else {})}
        self.lookup_tricks: Dict[str, Callable] = dict(lookup_tricks)
        self.structures: Dict[UnlabelledId, QmDAG] = dict()   # every labelled structure met, by its own id
        self.lookup_only: Set[UnlabelledId] = set()   # registered through a lookup trick only: never expanded
        self.stage_tricks: List[FrozenSet[str]] = [frozenset(tricks)]   # cumulative trick sets, one per stage
        self.stage_names: List[str] = ['base']
        self.current_stage: int = 0
        self.stage_of: Dict[Transition, int] = dict()   # the stage in which each transition was first recorded
        self.max_visible = max_visible
        self.min_visible = min_visible
        self.max_states = max_states
        self.representatives: Dict[UnlabelledId, QmDAG] = dict()
        self.edges: Dict[UnlabelledId, List[Transition]] = dict()  # populated once per expanded id
        self._edge_sets: Dict[UnlabelledId, Set[Transition]] = dict()
        self.applied: Dict[UnlabelledId, Set[str]] = dict()       # tricks already applied to each expanded id

    @property
    def base_tricks(self) -> FrozenSet[str]:
        """Tricks of the first stage (preferred in certificates)."""
        return self.stage_tricks[0]

    def key(self, g: QmDAG) -> UnlabelledId:
        """The search key of a structure: its class key with an index, its unlabelled id without."""
        return self.index.key(g) if self.index is not None else g.unique_unlabelled_id

    def members(self, key: UnlabelledId) -> List[QmDAG]:
        """The structures a key is expanded through: the class's all-quantum members, or the structure itself.
        Every member is kept in `structures` so that certificates can print it."""
        if self.index is not None:
            members = self.index.members(key, fallback=self.representatives[key])
        else:
            members = [self.representatives[key]]
        for m in members:
            self.structures.setdefault(m.unique_unlabelled_id, m)
        return members

    def _representative_for(self, key: UnlabelledId, g: QmDAG) -> QmDAG:
        if self.index is not None:
            rep = self.index.representative(key)
            if rep is not None:
                return rep
        return g

    def register(self, g: QmDAG) -> UnlabelledId:
        """Registers a structure reached by the search (or given as a root) and records its lookups."""
        self.structures.setdefault(g.unique_unlabelled_id, g)
        key = self.key(g)
        if key in self.lookup_only:
            self.lookup_only.discard(key)   # promoted: reached by a real trick, so it gets its own lookups
        elif key in self.representatives:
            return key
        self.representatives.setdefault(key, self._representative_for(key, g))
        self._lookup(key)
        return key

    def _register_lookup_child(self, child: QmDAG) -> UnlabelledId:
        self.structures.setdefault(child.unique_unlabelled_id, child)
        child_key = self.key(child)
        if child_key not in self.representatives:
            self.representatives[child_key] = self._representative_for(child_key, child)
            self.lookup_only.add(child_key)
        return child_key

    def _lookup(self, key: UnlabelledId) -> None:
        transitions = []
        members = self.members(key)
        for name, trick in self.lookup_tricks.items():
            for g in members:
                for params, child in trick(g):
                    child_key = self._register_lookup_child(child)
                    if child_key == key:
                        continue   # e.g. a degradation that lifts back to the same class
                    transitions.append(Transition(name, params, key, child_key, g.unique_unlabelled_id, child.unique_unlabelled_id))
        self._record(key, transitions)

    def _child_transition(self, trick_name: str, params: Tuple, key: UnlabelledId, g: QmDAG, child: QmDAG) -> Transition:
        return Transition(trick_name, params, key, self.register(child), g.unique_unlabelled_id, child.unique_unlabelled_id)

    def _expand_one(self, key: UnlabelledId, only: Optional[FrozenSet[str]] = None) -> List[Transition]:
        """Applies every trick (or every trick in `only`) not yet applied to this key, to every member; returns its
        transitions."""
        pending = [name for name in self.tricks if name not in self.applied.get(key, set())
                   and (only is None or name in only)]
        if not pending or key in self.lookup_only:
            return self.edges.get(key, [])
        members = self.members(key)
        for trick_name in pending:
            new_transitions = []
            for g in members:
                for params, child in self.tricks[trick_name](g):   # collected first: a failure leaves no partial record
                    if not (self.min_visible <= child.number_of_visible <= self.max_visible):
                        continue
                    new_transitions.append(self._child_transition(trick_name, params, key, g, child))
            self._record(key, new_transitions)
            self.applied.setdefault(key, set()).add(trick_name)
        return self.edges.get(key, [])

    def _record(self, gid: UnlabelledId, transitions: List[Transition]) -> None:
        """Appends the transitions not already recorded for this key (the same step can be met again)."""
        known = self._edge_sets.setdefault(gid, set())
        edges = self.edges.setdefault(gid, [])
        for t in transitions:
            if t in known:
                continue
            known.add(t)
            edges.append(t)
            self.stage_of.setdefault(t, self.current_stage)

    def stage_filter(self, stage_index: int) -> Callable[[Transition], bool]:
        """Predicate: transitions recorded in stages up to and including `stage_index`."""
        return lambda t: self.stage_of.get(t, 0) <= stage_index

    def expand(self, root: QmDAG, only: Optional[FrozenSet[str]] = None) -> Set[UnlabelledId]:
        """Expands everything reachable from root under all tricks (or under the tricks in `only`); returns the
        reachable ids (root included)."""
        root_id = self.register(root)
        reached = {root_id}
        frontier = deque([root_id])
        while frontier:
            current = frontier.popleft()
            for transition in self._expand_one(current, only):
                if only is not None and transition.trick not in only:
                    continue
                if transition.target not in reached:
                    reached.add(transition.target)
                    frontier.append(transition.target)
            if len(self.edges) > self.max_states:
                warnings.warn("ClosureExplorer exceeded max_states; results are incomplete.")
                break
        return reached

    def begin_stage(self, name: str, extra_tricks: Dict[str, Callable]) -> None:
        """Records a new stage (for certificate preference and per-stage counts); idempotent per name."""
        if CF.TRICK in extra_tricks:
            self.cardinality_rule = extra_tricks[CF.TRICK]
        if name not in self.stage_names:
            self.stage_names.append(name)
            self.stage_tricks.append(self.stage_tricks[-1] | frozenset(extra_tricks))
        self.current_stage = self.stage_names.index(name)

    def extend(self, extra_tricks: Dict[str, Callable], roots: Iterable[QmDAG], roots_only: bool = True,
               stage: Optional[str] = None, followup: Optional[FrozenSet[str]] = None,
               stop_when_known: Optional[Set[UnlabelledId]] = None) -> None:
        """Applies extra tricks. With roots_only, they are applied to the roots alone and the new children are
        expanded with the tricks already in the explorer, or only with those in `followup`; otherwise the extra
        tricks join the trick set and are applied to everything reachable from the roots. `stage` names the stage.
        With `stop_when_known` (roots_only), each trick's generator is consumed lazily: every child is recorded and
        followed up as soon as it is emitted, and the root stops as soon as the child or its follow-up meets the
        known gaps (a root proven by a cheap step never pays for the expensive candidates that come later in the
        generator). Every recorded transition is a sound step, so the partial record is sound; the cumulative
        counts and the ladder do not depend on it (an unproven root still records everything)."""
        self.begin_stage(stage or '+'.join(sorted(extra_tricks)), extra_tricks)
        if roots_only:
            for root in roots:
                self.expand(root)   # no-op when already expanded; closes the root under the base tricks
                key = self.register(root)
                members = self.members(key)   # params are stated in the members' labels (Transition.via)
                if stop_when_known is not None:
                    self._extend_root_lazily(key, members, extra_tricks, followup, stop_when_known)
                    continue
                new_children = []
                for trick_name, trick in extra_tricks.items():
                    # The same trick name may return in a later stage with other parameters (e.g. split targets after
                    # unsplit targets), so roots-only applications are remembered per stage.
                    applied_key = f"{self.stage_names[self.current_stage]}:{trick_name}"
                    if applied_key in self.applied.get(key, set()):
                        continue
                    transitions = []
                    for g in members:
                        for params, child in trick(g):
                            if not (self.min_visible <= child.number_of_visible <= self.max_visible):
                                continue
                            transitions.append(self._child_transition(trick_name, params, key, g, child))
                    self._record(key, transitions)
                    self.applied.setdefault(key, set()).add(applied_key)
                    new_children.extend(t.target for t in transitions)
                for child_key in new_children:
                    self.expand(self.representatives[child_key], only=followup)
            return
        self.tricks.update(extra_tricks)
        for root in roots:
            self.expand(root)

    def _extend_root_lazily(self, key: UnlabelledId, members: List[QmDAG], extra_tricks: Dict[str, Callable],
                            followup: Optional[FrozenSet[str]], goals: Set[UnlabelledId]) -> None:
        """The roots-only application of `extend` with early exit (see there). Degradation lookups are recorded
        transitions, so a child whose degradation is known counts as known through its recorded follow-up."""
        for trick_name, trick in extra_tricks.items():
            applied_key = f"{self.stage_names[self.current_stage]}:{trick_name}"
            if applied_key in self.applied.get(key, set()):
                continue
            for g in members:
                for params, child in trick(g):
                    if not (self.min_visible <= child.number_of_visible <= self.max_visible):
                        continue
                    transition = self._child_transition(trick_name, params, key, g, child)
                    self._record(key, [transition])
                    self.expand(self.representatives[transition.target], only=followup)
                    if hasattr(self, 'bounded'):
                        # A bounded prefix and suffix must fit the same growth allowance.
                        if self.bounded.forward(key, goals) is not None:
                            return
                    elif not goals.isdisjoint(self.reachable(transition.target)):   # the child's lookups and follow-up included
                        return   # proven: the trick is left unfinished for this root (not marked as applied)
            self.applied.setdefault(key, set()).add(applied_key)

    def reachable(self, root_id: UnlabelledId, tricks: Optional[FrozenSet[str]] = None,
                  keep: Optional[Callable[[Transition], bool]] = None) -> Set[UnlabelledId]:
        """Ids reachable from an already-expanded root using only the given tricks (all tricks if None) and only
        transitions satisfying `keep` (all if None)."""
        reached = {root_id}
        frontier = deque([root_id])
        while frontier:
            current = frontier.popleft()
            for transition in self.edges.get(current, ()):
                if tricks is not None and transition.trick not in tricks:
                    continue
                if keep is not None and not keep(transition):
                    continue
                if transition.target not in reached:
                    reached.add(transition.target)
                    frontier.append(transition.target)
        return reached

    def path(self, root_id: UnlabelledId, goals: Set[UnlabelledId],
             tricks: Optional[FrozenSet[str]] = None,
             keep: Optional[Callable[[Transition], bool]] = None) -> Optional[List[Transition]]:
        """Shortest transition sequence from root to any goal id (empty list if root is itself a goal), using
        only the given tricks and only transitions satisfying `keep`."""
        if root_id in goals:
            return []
        parent: Dict[UnlabelledId, Transition] = dict()
        frontier = deque([root_id])
        seen = {root_id}
        while frontier:
            current = frontier.popleft()
            for transition in self.edges.get(current, ()):
                if tricks is not None and transition.trick not in tricks:
                    continue
                if keep is not None and not keep(transition):
                    continue
                if transition.target in seen:
                    continue
                seen.add(transition.target)
                parent[transition.target] = transition
                if transition.target in goals:
                    chain = []
                    node = transition.target
                    while node != root_id:
                        chain.append(parent[node])
                        node = parent[node].source
                    return list(reversed(chain))
                frontier.append(transition.target)
        return None


# --------------------------------------------------------------------------------------------------
# Proving gaps
# --------------------------------------------------------------------------------------------------

@dataclass
class GapReport:
    """All counts are over the explorer's keys: up to relabelling without a class index (inputs that are
    relabellings of each other count once), over quantum equivalence classes with one. `inputs` keeps the
    structures as given (with duplicates); `remaining` holds one representative per unproven key."""
    inputs: List[QmDAG]
    seeds: Dict[str, QmDAG]
    proven: Dict[UnlabelledId, List[Transition]]        # input key -> certificate (chain of transitions to a seed)
    seed_hit: Dict[UnlabelledId, str]                   # input key -> name of the seed (class) the certificate ends at
    remaining: List[QmDAG]
    provable_with: Dict[str, int]                        # per trick: number of input keys provable using its group alone
    only_via: Dict[str, int]                             # per trick: input keys no longer provable without it
    explorer: ClosureExplorer
    stage_counts: List[Tuple[str, int]] = field(default_factory=list)   # cumulative: proven after each stage
    known: Dict[str, UnlabelledId] = field(default_factory=dict)        # extra known gaps by key (cache), act as seeds
    _seed_keys: Optional[Dict[UnlabelledId, str]] = field(default=None, repr=False)

    def key(self, g: QmDAG) -> UnlabelledId:
        return self.explorer.key(g)

    @property
    def input_ids(self) -> List[UnlabelledId]:
        return list(dict.fromkeys(self.key(g) for g in self.inputs))

    @property
    def seed_keys(self) -> Dict[UnlabelledId, str]:
        """key -> name of the known gap: seeds (seeds in one class share a key and their names are joined with
        '+') and the cache-supplied known gaps ('cache:...')."""
        if self._seed_keys is None:
            self._seed_keys = _seed_keys(self.explorer, self.seeds, self.known)
        return self._seed_keys

    @property
    def seed_class_names(self) -> List[str]:
        """The names of the seed classes alone (no cache entries)."""
        return sorted(name for name in self.seed_keys.values() if not name.startswith('cache:'))

    @property
    def counts(self) -> Dict[str, int]:
        """Counts over keys (classes with an index, unlabelled ids without); 'structures' is the number of
        all-quantum structures the input classes contain."""
        index = self.explorer.index
        counts = {'inputs': len(self.input_ids), 'proven': len(self.proven), 'remaining': len(self.remaining),
                  'labelled_inputs': len(self.inputs)}
        if index is not None:
            remaining_keys = [self.key(g) for g in self.remaining]
            counts.update({
                'structures': sum(index.size(k) for k in self.input_ids),
                'structures proven': sum(index.size(k) for k in self.proven),
                'structures remaining': sum(index.size(k) for k in remaining_keys),
                'classical classes of inputs': index.classical_classes(self.input_ids),
                'classical classes of proven': index.classical_classes(self.proven),
                'classical classes of remaining': index.classical_classes(remaining_keys),
                'classical classes with proven and unproven': len(
                    {index.classical_class(k) for k in self.proven} & {index.classical_class(k) for k in remaining_keys} - {None}),
            })
        counts.update({'with ' + k: v for k, v in self.provable_with.items()})
        counts.update({'only via ' + k: v for k, v in self.only_via.items()})
        return counts

    def certificate(self, g: QmDAG) -> str:
        return render_certificate(self.explorer, self.proven[self.key(g)], self.seed_hit[self.key(g)])

    def proven_structure_ids(self) -> Set[UnlabelledId]:
        """Every structure the search touched (inputs, intermediates, hybrids with classical facets) that reaches a
        seed: the known-gap database the search has established. A structure here is a QC gap by the chain of
        piggybacks from it to a seed; nothing is inferred from a structure to a weaker variant of it. Structures
        registered only as lookup targets (degradations) are not counted: a non-seed among them never reaches a
        seed, and a seed among them is a seed."""
        known = self.bounded_keys if hasattr(self, "bounded_keys") else _reverse_reachable(self.explorer, set(self.seed_keys))
        return (known & set(self.explorer.representatives)) - self.explorer.lookup_only


ReverseEdges = Dict[UnlabelledId, List[Transition]]     # the recorded transitions, grouped by target


def _reverse_edges(explorer: ClosureExplorer) -> ReverseEdges:
    """The recorded transitions grouped by their target: the index one reverse traversal walks. A report builds
    it once and shares it between its provability counts."""
    reverse: ReverseEdges = {}
    for transitions in explorer.edges.values():
        for t in transitions:
            reverse.setdefault(t.target, []).append(t)
    return reverse


def _reverse_reachable(explorer: ClosureExplorer, goals: Iterable[UnlabelledId],
                       tricks: Optional[FrozenSet[str]] = None,
                       keep: Optional[Callable[[Transition], bool]] = None,
                       reverse: Optional[ReverseEdges] = None) -> Set[UnlabelledId]:
    """The ids from which some goal is reachable through transitions of the given tricks (all if None) satisfying
    `keep` (all if None): one traversal of the recorded transitions in reverse from the goals, instead of one
    forward reachability per input. `reverse` is the explorer's _reverse_edges, built here when not given."""
    if reverse is None:
        reverse = _reverse_edges(explorer)
    reached = set(goals)
    frontier = deque(reached)
    while frontier:
        current = frontier.popleft()
        for t in reverse.get(current, ()):
            if tricks is not None and t.trick not in tricks:
                continue
            if keep is not None and not keep(t):
                continue
            if t.source not in reached:
                reached.add(t.source)
                frontier.append(t.source)
    return reached


def _fixpoint(explorer: ClosureExplorer, input_ids: List[UnlabelledId], seed_ids: Set[UnlabelledId],
              tricks: Optional[FrozenSet[str]], keep: Optional[Callable[[Transition], bool]] = None,
              reverse: Optional[ReverseEdges] = None) -> Set[UnlabelledId]:
    """Inputs provable when every proven input also counts as a known gap (closed under implication), using the
    given tricks and the transitions satisfying `keep`. These are exactly the inputs from which a seed is
    reachable: an input that reaches a proven input reaches, through it, a seed."""
    return _reverse_reachable(explorer, seed_ids, tricks, keep, reverse).intersection(input_ids)


def _trick_groups_for(explorer: ClosureExplorer, trick_groups):
    return TRICK_GROUPS_FOR_REPORT if trick_groups is None else trick_groups


def group_seeds_by_key(key: Callable[[QmDAG], UnlabelledId], seeds: Dict[str, QmDAG]) -> Dict[UnlabelledId, str]:
    """key -> seed name(s): several seeds in one class share a key and their names are joined with '+' (the cache
    splits them on '+' again)."""
    by_key: Dict[UnlabelledId, List[str]] = {}
    for name, g in seeds.items():
        by_key.setdefault(key(g), []).append(name)
    return {k: '+'.join(sorted(names)) for k, names in by_key.items()}


def terminal_seed(chain, fallback):
    """Do not attribute a bounded witness to every member of its seed class."""
    if chain and chain[-1].trick == CF.TRICK:
        return dict(chain[-1].params)['seed']
    return fallback


def _seed_keys(explorer: ClosureExplorer, seeds: Dict[str, QmDAG], known: Optional[Dict[str, UnlabelledId]]) -> Dict[UnlabelledId, str]:
    """key -> name of the known gap: the seeds (group_seeds_by_key) and the extra known gaps by key."""
    # A recorded terminal step requires its actual seed experiment.
    # An equivalent graph reinstated as a goal cannot take its place.
    if explorer.cardinality_rule is not None:
        active = {tuple(CF.certificate(w)) for w in CF.active_witnesses(seeds)}
        if any(t.trick == CF.TRICK and t.params[1:] not in active
               for steps in explorer.edges.values() for t in steps):
            raise ValueError("A recorded cardinality witness is unavailable. Re-run prove_gaps with the new seeds.")
    seed_ids = group_seeds_by_key(explorer.key, seeds)
    seed_ids.update({gid: name for name, gid in (known or {}).items()})
    return seed_ids


def prove_gaps(inputs: Iterable[QmDAG], seeds: Dict[str, QmDAG], tricks: Optional[Dict[str, Callable]] = None,
               max_visible: int = 5,
               trick_groups: Optional[Dict[str, Tuple[FrozenSet[str], FrozenSet[str]]]] = None,
               verbose: bool = True, stages: Optional[List[Stage]] = None, with_entropic: bool = True,
               known: Optional[Dict[str, UnlabelledId]] = None, early_exit: bool = True,
               index: Optional["ClassIndex"] = None, on_stage: Optional[Callable[[str, float], None]] = None) -> GapReport:
    """Proves QC gaps for `inputs` from the known gaps `seeds`. With `tricks`, a single closure stage under those
    tricks. Otherwise the stages of `default_stages` (or the given `stages`) are run in order, cheapest first;
    every structure proven in a stage counts as a known gap for the later ones (reachability is transitive, so
    this holds whatever the order; the order decides cost and which tricks certificates prefer). With `index` the
    search runs over quantum equivalence classes. `on_stage(name, seconds)` is called after each stage."""
    import time
    inputs = list(inputs)
    if stages is None:
        stages = [('base', dict(tricks), False, None, False)] if tricks is not None \
            else default_stages(max_visible=max_visible, with_entropic=with_entropic)
    name, first = stages[0][0], CF.bind(stages[0][1], seeds)
    explorer = ClosureExplorer(first, max_visible=max_visible, index=index)
    explorer.stage_names[0] = name
    t0 = time.time()
    for i, g in enumerate(inputs):
        if verbose and i % 250 == 0:
            print(f"[{name}] expanding {i} of {len(inputs)} inputs; {len(explorer.edges)} keys expanded so far")
        explorer.expand(g)
    report = build_report(explorer, inputs, seeds, _trick_groups_for(explorer, trick_groups), known=known)
    if on_stage is not None:
        on_stage(name, time.time() - t0)
    for stage in stages[1:]:
        name, extra, roots_only = stage[0], stage[1], stage[2]
        followup = stage[3] if len(stage) > 3 else None
        stage_exit = stage[4] if len(stage) > 4 else True
        t0 = time.time()
        report = add_stage(report, extra, trick_groups=trick_groups, verbose=verbose, roots_only=roots_only, name=name,
                           followup=followup, early_exit=early_exit and stage_exit)
        if on_stage is not None:
            on_stage(name, time.time() - t0)
    return report


def add_stage(report: GapReport, extra_tricks: Dict[str, Callable],
              trick_groups: Optional[Dict[str, Tuple[FrozenSet[str], FrozenSet[str]]]] = None,
              verbose: bool = True, roots_only: bool = True, name: Optional[str] = None,
              followup: Optional[FrozenSet[str]] = None, seeds: Optional[Dict[str, QmDAG]] = None,
              inputs: Optional[List[QmDAG]] = None, known: Optional[Dict[str, UnlabelledId]] = None,
              early_exit: bool = True) -> GapReport:
    """Applies further tricks to the explorer of `report` and rebuilds the report. With roots_only the tricks are
    applied to the still-unproven inputs only, and their children are expanded with the tricks already present
    (or only with those in `followup`); otherwise to everything reachable from every input. With early_exit (and
    roots_only) a root stops as soon as one of its children, or that child's follow-up, is a known gap."""
    explorer = report.explorer
    name = name or '+'.join(sorted(extra_tricks))
    seeds = report.seeds if seeds is None else seeds
    inputs = report.inputs if inputs is None else list(inputs)
    known = report.known if known is None else known
    if seeds is not report.seeds or inputs is not report.inputs or known is not report.known:
        report = build_report(explorer, inputs, seeds, _trick_groups_for(explorer, trick_groups), known=known)
    extra_tricks = CF.bind(extra_tricks, seeds)
    roots = list(dict.fromkeys(report.remaining)) if roots_only else list({explorer.key(g): g for g in inputs}.values())
    explorer.begin_stage(name, extra_tricks)   # the stage is counted even when nothing is left to expand
    goals = set(_seed_keys(explorer, seeds, known)) if early_exit else None
    if goals is not None and not hasattr(explorer, 'bounded'):
        # Unbounded proofs can also chain through any previously proven input.
        goals.update(report.proven)
    for i, g in enumerate(roots):
        if verbose and i % 250 == 0:
            print(f"[{name}] expanding {i} of {len(roots)} roots; {len(explorer.edges)} structures")
        explorer.extend(extra_tricks, [g], roots_only=roots_only, stage=name, followup=followup, stop_when_known=goals)
    return build_report(explorer, inputs, seeds, _trick_groups_for(explorer, trick_groups), known=known)


def build_report(explorer: ClosureExplorer, inputs: List[QmDAG], seeds: Dict[str, QmDAG],
                 trick_groups: Dict[str, Tuple[FrozenSet[str], FrozenSet[str]]],
                 known: Optional[Dict[str, UnlabelledId]] = None) -> GapReport:
    """`known` are further known gaps given by key (e.g. from the cache); they act as seeds."""
    if hasattr(explorer, 'bounded'):
        from growth_census import bounded_report
        return bounded_report(explorer.bounded, inputs, seeds, trick_groups, known)
    known = known or {}
    seed_ids = _seed_keys(explorer, seeds, known)
    input_ids = [explorer.key(g) for g in inputs]
    unique_input_ids = list(dict.fromkeys(input_ids))
    tricks = dict(explorer.tricks)
    for transitions in explorer.edges.values():
        for t in transitions:
            tricks.setdefault(t.trick, None)
    def count(ids: Set[UnlabelledId]) -> int:
        return len(ids)   # up to relabelling

    all_tricks = frozenset(tricks)
    reverse = _reverse_edges(explorer)      # one reverse index for every provability count of the report
    proven_all = _fixpoint(explorer, unique_input_ids, set(seed_ids), all_tricks, reverse=reverse)
    provable_with = {name: count(_fixpoint(explorer, unique_input_ids, set(seed_ids), group, reverse=reverse))
                     for name, (group, _) in trick_groups.items()}
    only_via = {name: count(proven_all) - count(_fixpoint(explorer, unique_input_ids, set(seed_ids), all_tricks - removed,
                                                          reverse=reverse))
                for name, (_, removed) in trick_groups.items()}

    # Certificates: a path to the nearest known gap (seed or already-certified input), chained down to a seed.
    proven: Dict[UnlabelledId, List[Transition]] = dict()
    seed_hit: Dict[UnlabelledId, str] = dict()
    goals: Set[UnlabelledId] = set(seed_ids)
    pending = set(proven_all)
    while pending:
        progressed = False
        for gid in sorted(pending):
            if gid in seed_ids:
                proven[gid], seed_hit[gid] = [], seed_ids[gid]
            else:
                # Prefer a certificate using the transitions of the earliest possible stage.
                chain = None
                for k in range(len(explorer.stage_names)):
                    chain = explorer.path(gid, goals, keep=explorer.stage_filter(k))
                    if chain is not None:
                        break
                if chain is None:
                    chain = explorer.path(gid, goals)
                if chain is None:
                    continue
                last = chain[-1].target
                proven[gid] = chain + proven.get(last, [])
                seed_hit[gid] = terminal_seed(proven[gid], seed_ids.get(last, seed_hit.get(last)))
            goals.add(gid)
            pending.discard(gid)
            progressed = True
        assert progressed, "certificate construction stalled"

    remaining_by_id = {explorer.key(g): g for g in inputs if explorer.key(g) not in proven_all}
    remaining = list(remaining_by_id.values())
    # Cumulative: proven using the transitions recorded in stages up to k (a stage's elementary follow-up
    # transitions belong to that stage).
    stage_counts = [(name, count(_fixpoint(explorer, unique_input_ids, set(seed_ids), None, explorer.stage_filter(k),
                                           reverse=reverse)))
                    for k, name in enumerate(explorer.stage_names)]
    return GapReport(inputs, seeds, proven, seed_hit, remaining, provable_with, only_via, explorer, stage_counts, known,
                     _seed_keys=seed_ids)


# --------------------------------------------------------------------------------------------------
# Assessing the expensive (Fritz-type) steps: the cumulative ladder
# --------------------------------------------------------------------------------------------------

def target_mode_of(t: Transition) -> Optional[str]:
    """'unsplit' or 'split' (is the predicted node split?) for a Fritz transition, None otherwise."""
    return dict(t.params).get('target_mode') if t.trick == 'Fritz' else None


def predictor_mode_of(t: Transition) -> Optional[str]:
    """'unsplit' or 'split' (is the predictor split?) for a Fritz transition, None otherwise."""
    return dict(t.params).get('predictor_mode') if t.trick == 'Fritz' else None


def certificate_of(t: Transition) -> Optional[str]:
    """The Fritz certificate, including 'cardinality' for a bounded experiment, or None."""
    if t.trick == CF.TRICK:
        return 'cardinality'
    return dict(t.params).get('certificate') if t.trick == 'Fritz' else None


def split_target(t: Transition) -> bool:
    return target_mode_of(t) == 'split'


def is_fritz_type(t: Transition) -> bool:
    return t.trick in FRITZ_TRICKS_ALL


def split_predictor(t: Transition) -> bool:
    return predictor_mode_of(t) == 'split'


def beyond_dsep(t: Transition) -> bool:
    """A Fritz step certified beyond d-separation (semigraphoid closure or LP)."""
    return certificate_of(t) in ('semigraphoid', 'entropic')


# The cascade, cheapest first: (stage name, predicate "this transition belongs to this rung or an earlier one").
# `default_stages` runs exactly these stages: the parent piggyback, the four d-separation stages, then the four
# semigraphoid-closure stages (the LP with engine='lp'), so a stage's cumulative count coincides with its rung of the
# ladder (the slow test checks it). The parent and cardinality rungs have no target or predictor mode.
PARENT_RUNG = ('parent', None, None)
CARDINALITY_RUNG = ('cardinality', None, None)
_RUNGS = [PARENT_RUNG] + [(closure, target_mode, predictor_mode) for closure in (False, True)
                          for target_mode, predictor_mode in
                          (('unsplit', 'unsplit'), ('unsplit', 'split'), ('split', 'unsplit'), ('split', 'split'))] + [CARDINALITY_RUNG]


def rung_of(t: Transition) -> Tuple:
    """The rung a Fritz transition belongs to. A transition without the mode params (an older record) sits on the
    cheapest rung of its certificate."""
    if t.trick == CF.TRICK:
        return CARDINALITY_RUNG
    if certificate_of(t) == 'parent':
        return PARENT_RUNG
    return (beyond_dsep(t), target_mode_of(t) or 'unsplit', predictor_mode_of(t) or 'unsplit')


def _rung(rung: Tuple) -> Callable[[Transition], bool]:
    rank = _RUNGS.index(rung)

    def keep(t: Transition) -> bool:
        if not is_fritz_type(t):
            return True
        return _RUNGS.index(rung_of(t)) <= rank
    return keep


_ENGINE_LABEL = {None: 'semigraphoid closure', 'semigraphoid': 'semigraphoid closure', 'lp': 'entropic LP',
                 'both': 'semigraphoid closure and LP'}
PARENT_STAGE_NAME = 'Fritz, parent predictor'


def _rung_name(closure, target_mode: Optional[str], predictor_mode: Optional[str], engine: Optional[str] = None) -> str:
    """Stage name; the beyond-d-separation stages name the engine that runs them (the closure by default)."""
    if closure == 'cardinality':
        return CF.STAGE
    if closure == 'parent':
        return PARENT_STAGE_NAME
    beyond = _ENGINE_LABEL.get(engine, 'beyond d-separation')
    return f"Fritz, {target_mode} target, {predictor_mode} predictor, {beyond if closure else 'd-separation'}"


CASCADE: List[Tuple[str, Callable[[Transition], bool]]] = [('elementary', lambda t: not is_fritz_type(t))] + \
    [(_rung_name(*rung), _rung(rung)) for rung in _RUNGS]
LADDER: List[Tuple[str, Callable[[Transition], bool]]] = [('elementary', CASCADE[0][1])] + \
    [('+ ' + name, keep) for name, keep in CASCADE[1:]]


def _fixpoint_if(report: GapReport, keep: Callable[[Transition], bool]) -> Set[UnlabelledId]:
    """The inputs proven through the transitions satisfying `keep` alone (see _fixpoint)."""
    if hasattr(report, 'bounded'):
        from growth_census import Phase
        routes = report.bounded.to_goals(report.seed_keys, keep=keep)
        return {k for k in report.input_ids if (k, Phase.AVAILABLE) in routes}
    return _fixpoint(report.explorer, report.input_ids, set(report.seed_keys), None, keep)


def ladder(report: GapReport) -> List[Tuple[str, int, int]]:
    """Cumulative counts of proven inputs as more expensive categories of step are allowed: (rung, proven, new)."""
    rows = []
    previous = 0
    for name, keep in LADDER:
        proven = len(_fixpoint_if(report, keep))
        rows.append((name, proven, proven - previous))
        previous = proven
    return rows


def _indented(g: QmDAG) -> str:
    return "    " + g.as_string.replace("\n", "\n    ").rstrip()


def render_certificate(explorer: ClosureExplorer, chain: List[Transition], seed_name: str) -> str:
    """The chain as text: each step's parameters and the structure it was applied to (the class member, with an
    index), then the structure the last step produced and, when that is another member of the known gap's class,
    the class representative."""
    if not chain:
        return f"identity: is itself the known gap {seed_name}"
    lines = []
    for t in chain:
        source = explorer.structures.get(t.via) if t.via is not None else None
        if source is None:
            source = explorer.representatives[t.source]
        lines.append(f"{t.trick}{t.params}:")
        lines.append(_indented(source))
    last = chain[-1]
    produced = explorer.structures.get(last.produced) if last.produced is not None else None
    representative = explorer.representatives[last.target]
    lines.append("== known gap " + seed_name + ":")
    lines.append(_indented(produced if produced is not None else representative))
    if produced is not None and produced.unique_unlabelled_id != representative.unique_unlabelled_id:
        lines.append("    (quantum-equivalent to the class representative)")
        lines.append(_indented(representative))
    return "\n".join(lines)
