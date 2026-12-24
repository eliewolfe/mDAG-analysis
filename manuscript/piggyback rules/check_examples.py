"""Replay the paper's examples and compare the labelled results with the actual TikZ panels.

Run with the repository Python environment. Add --mosek to check the alternate
KPC certificate through the census LP engine as well as the independent HiGHS solve.
The cold upward census and its ablation are reproduced by check_upward.py.
"""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
import re
import sys

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import vstack

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

import entropic_lp as entropy
import semigraphoid as sg
from directed_structures import DirectedStructure
from equivalence_classes import ClassIndex
from gap_cache import GapCache, key_id
from hypergraphs import Hypergraph
from cardinality_fritz import TRICK, cardinality_tricks
from known_QC_gaps import SEEDS
from qc_gap_search import elementary_tricks, degradation, PIGGYBACK_VERSIONS
from quantum_mDAG import QmDAG


def graph(n, edges=(), classical=(), quantum=()):
    return QmDAG(DirectedStructure(list(edges), n), Hypergraph(list(classical), n),
                 Hypergraph(list(quantum), n))


def from_record(record):
    n = len(record['nodes'])
    assert record['nodes'] == list(map(str, range(n))), record
    return graph(n, record['edges'], record['classical_facets'], record['quantum_facets'])


def as_tuple(value):
    return tuple(map(as_tuple, value)) if isinstance(value, list) else value


def fritz_params(target, predictor, deleted, certificate, target_mode='unsplit', predictor_mode='unsplit'):
    return (('targets', (target,)), ('target_mode', target_mode), ('deleted', (deleted,)),
            ('predictor', (predictor,)), ('predictor_mode', predictor_mode), ('certificate', certificate))


# Each chain starts at the labelled member stored in "via". Each child retains its
# surviving original labels in index order, with the split copy appended.
CASES = {
    'deg': ('4,0,0,1755', 'QG_Triangle', [
        ('PD', (('drop', 2),)), ('degradation', (('classical', ((0, 1), (0, 2))),))]),
    'fix': ('4,328,0,107', 'QG_Instrumental_Edge', [('PD', (('drop', 0),))]),
    'naive': ('4,2,0,3163', 'QG_Instrumental_C', [('PD', (('drop', 1),))]),
    'tele': ('4,28,0,107', 'QG_Evans', [('teleportation_marginalization', (('marginalize', 0),))]),
    'stitch': ('4,2,0,3155', 'QG_Instrumental_C', [('PD', (('drop', 0),))]),
    'post': ('4,328,0,163', 'QG_Instrumental_Edge', [('conditioning', (('condition', 0),))]),
    'split': ('4,328,0,3171', 'QG_Instrumental_EdgeC', [
        ('Fritz', fritz_params(1, 0, ("Q{0,1,1'}", "Q{1,3,1'}"), 'parent', target_mode='split')),
        ('teleportation_marginalization', (('marginalize', 0),))]),
    'dsep': ('4,0,0,60855', 'QG_Triangle', [
        ('Fritz', fritz_params(1, 0, ('Q{1,2,3}',), 'dsep'))]),
    'kpc': ('4,20,0,3177', 'QG_Bell_C_Edge', [
        ('Fritz', fritz_params(3, 0, (1, 2), 'semigraphoid', predictor_mode='split'))]),
    # The stored proof fixes A directly. The cold proof follows the upward lookup first.
    'up': ('4,2,0,3255', 'QG_Triangle', [
        ('PD', (('drop', 2),)), ('degradation', (('classical', ((0, 1), (0, 2))),))]),
}


def replay(index, cache, case):
    key, seed, expected = CASES[case]
    entry = cache.entries[key]
    assert tuple(entry['id']) == key_id(key) == index.key(from_record(entry['structure']))
    assert entry['versions'] == {name: PIGGYBACK_VERSIONS[name] for name in ['metagraph', *(t for t, _ in expected)]}
    assert entry['via_cache'] is None and seed in entry['seed'].split('+')
    assert [(s['trick'], as_tuple(s['params'])) for s in entry['chain']] == expected, key
    first = entry['chain'][0]
    members = [from_record(r) for r in [entry['structure'], *entry['class_members']]]
    g, = [member for member in members if member.unique_unlabelled_id == tuple(first['via'])]
    path = [g]
    rules = {**elementary_tricks(), 'degradation': degradation}
    for step, (trick, params) in zip(entry['chain'], expected):
        assert g.unique_unlabelled_id == tuple(step['via']) and index.key(g) == tuple(step['source'])
        if trick == 'Fritz':
            p = dict(params)
            moves = g.fritz_steps(target_mode=p['target_mode'], predictor_mode=p['predictor_mode'],
                                  pool='parents' if p['certificate'] == 'parent' else 'siblings',
                                  engine='semigraphoid')
        else:
            moves = rules[trick](g)
        g, = [child for actual, child in moves if actual == params]
        assert g.unique_unlabelled_id == tuple(step['produced']) and index.key(g) == tuple(step['target'])
        path.append(g)
    assert index.key(g) == index.key(SEEDS[seed])
    assert entry['seed'] == index.seed_keys(SEEDS)[index.key(g)]
    return path


def kpc_checks(g, child, use_mosek):
    # BY=0, X=1, A=2, Y=3. The kept latent is shared by Y,BY; the other latent by A,BY.
    BY, X, A, Y = range(4)
    kept, _ = g.fritz_deletion(Y, {BY})
    L, = kept
    nodes, parents = g.lp_structure
    M, = parents[A] - {X}
    assert parents[Y] == {X, A, L} and parents[BY] == {L, M}
    assert g.fritz_certificate(Y, kept, {BY}, use_lp=False) is None
    restricted = dict(parents)
    restricted[Y] = kept
    assert g._semigraphoid_certificate(frozenset({BY}), restricted, (Y,), try_markov=False) == 'relabel'
    assert g._restrict_targets({Y: kept}).unique_id == child.unique_id

    def holds(model, left, right, given=()):
        return sg.holds(model, sg.mask_of(left), sg.mask_of(right), sg.mask_of(given))

    source = g._semigraphoid_model()
    assert holds(source, [Y], [M], [X, A])
    assert holds(source, [BY], [X, A], [M])
    assert holds(source, [M], [X])
    observables = sg.dsep_all(len(nodes), sg.parents_to_masks(restricted, len(nodes)), m=4)
    assert holds(observables, [Y], [X, A])

    predicted = source.copy()
    sg.add_functional_dependence(predicted, Y, 1 << BY)
    sg.close(predicted)
    assert not holds(predicted, [Y], [M, X, A])
    unconditional = source.copy()
    unconditional[:4, :4, :16] |= observables[:4, :4, :16]
    sg.close(unconditional)
    assert not holds(unconditional, [BY], [X, A], [M, Y])
    sg.add_triplet(predicted, 1 << Y, sg.mask_of([X, A]), 0)
    sg.close(predicted)
    assert holds(predicted, [Y], [M, X, A])
    assert holds(predicted, [BY], [X, A], [M, Y])

    # Recreate the LP using the paper's nodes and Shannon rows. A nonnegative
    # sum of target CMIs vanishes iff every target vanishes. Homogeneity lets
    # us ask whether a model with the sum >= 1 exists.
    shannon = entropy.elemental_inequalities(len(nodes))
    ncols = shannon.shape[1]
    hypotheses = [row for _, row in entropy.local_markov_rows(parents, nodes)]
    hypotheses.extend(g._entropic_hypotheses(frozenset({BY}), restricted, (Y,)))
    Aeq = entropy.rows_to_csr(hypotheses, ncols)
    def status(target_parents):
        rows = [row for _, row in entropy.local_markov_rows(target_parents, target_parents)]
        target = entropy.rows_to_csr([entropy.sum_rows(rows)], ncols)
        return linprog(np.zeros(ncols), A_ub=vstack([-shannon, -target]),
                       b_ub=np.r_[np.zeros(shannon.shape[0]), -1], A_eq=Aeq,
                       b_eq=np.zeros(Aeq.shape[0]), method='highs').status

    assert status(restricted) == 0              # A model with the old latent can violate the target.
    fresh = {BY: {M, Y}, X: set(), A: {X, M}, Y: set(), M: set()}
    assert status(fresh) == 2                   # Positive target impossible for the fresh-source DAG.
    if use_mosek:
        assert g._entropic_certificate(frozenset({BY}), restricted, (Y,), try_markov=False) == 'relabel'
        assert g.fritz_certificate(Y, kept, {BY}, engine='lp') == 'entropic'
        alternate = fritz_params(Y, BY, (X, A), 'entropic', predictor_mode='split')
        result, = [out for p, out in g.fritz_steps(predictor_mode='split', engine='lp') if p == alternate]
        assert result.unique_id == child.unique_id


def binary_sources():
    old, fresh = Counter(), Counter()
    for l_bit, m, x in product(range(2), repeat=3):
        a = x ^ m
        old[x, a, l_bit ^ x ^ a, (m, l_bit ^ m)] += 1
        fresh[x, a, l_bit, (m, l_bit)] += 1
    assert old == fresh
    assert Counter((x, a, y) for x, a, y, _ in old) == Counter(product(range(2), repeat=3))
    assert all(y == y_hat for _, _, y, (_, y_hat) in old)
    for l_bit in range(2):
        assert {y for _, _, y, (b, _) in old if y ^ b == l_bit} == {0, 1}


def bell_checks():
    """Compute the Bell witness and simulate the larger report in the Fritz V example."""
    sigma_z = np.diag([1, -1])
    sigma_x = np.array([[0, 1], [1, 0]])
    state = np.array([1, 0, 0, 1]) / np.sqrt(2)
    q = np.zeros((2,) * 4)  # q(a,b | x,y)
    for x, y, a, b in product(range(2), repeat=4):
        left = (sigma_z + (-1)**x * sigma_x) / np.sqrt(2)
        right = (sigma_z, sigma_x)[y]
        pa = (np.eye(2) + (-1)**a * left) / 2
        pb = (np.eye(2) + (-1)**b * right) / 2
        q[x, y, a, b] = state @ np.kron(pa, pb) @ state
    np.testing.assert_allclose(q.sum(axis=3), 0.5)  # Y independent of (X,A)
    np.testing.assert_allclose(q.sum(axis=2), 0.5)  # B independent of X given Y
    correlators = (q * [[1, -1], [-1, 1]]).sum(axis=(2, 3))
    signs = np.array([[1, 1], [1, -1]])
    np.testing.assert_allclose(correlators, signs / np.sqrt(2))
    np.testing.assert_allclose((signs * correlators).sum(), 2 * np.sqrt(2))

    # Compare the full visible laws on X,(a,t),Y,(B,Y), including the extra bit.
    copied = np.zeros((2,) * 6)
    simulated = np.zeros_like(copied)
    for x, y, a, b, t in product(range(2), repeat=5):
        copied[x, a, t, y, b, y] = q[x, y, a, b] / 8  # fair X, Y, T
    for x, y, b, r, a in product(range(2), repeat=5):
        p_b = q[0, y, :, b].sum()
        p_a = q[x, y, a, b] / q[x, y, :, b].sum()
        t = y ^ r
        simulated[x, a, t, t ^ r, b, y] += p_b * p_a / 8  # fair X, Y, R
    np.testing.assert_allclose(simulated, copied)


def cardinality_checks(index, cache):
    # Figure on the class that used to be open class 1. Its classical model
    # has L shared by Y and BY, M by A and BY, and R by A and Y.
    # The cached shortest proof may use Instrumental. Independently check
    # that Bell and Instrumental each suffice for every newly resolved member.
    keys = {tuple(entry['id']) for entry in cache.entries.values() if TRICK in entry['versions']}
    members = [member for key in keys for member in index.members(key)]
    assert len(keys) == 5 and len(members) == 16
    for name in ('QG_Bell_Edge_Edge', 'QG_Instrumental_Edge'):
        generate = cardinality_tricks({name: SEEDS[name]})[TRICK]
        for member in members:
            assert any(dict(params)['seed'] == name and seed.unique_id == SEEDS[name].unique_id
                       for params, seed in generate(member)), (name, member)

    BY, X, A, Y = range(4)
    edges = [(X, A), (X, Y), (A, Y)]
    target = graph(4, edges, quantum=[(A, BY), (Y, BY), (A, Y)])
    extended = graph(4, edges, classical=[(A, Y), (Y, BY)], quantum=[(A, BY)])
    original = graph(4, edges, classical=[(Y, BY)], quantum=[(A, BY)])
    key = index.key(target)
    assert key == (4, 2, 0, 1627) and len(list(index.members(key))) == 12
    # Table 3 in the short note. Bit 1 adds X->A, bit 2 adds X->Y.
    rows = [
        ([(X, A, Y)], (0, 1, 2, 3)),
        ([(A, Y)], (3,)),
        ([(A, Y), (X, A)], (2, 3)),
        ([(A, Y), (X, Y)], (1, 3)),
        ([(A, Y), (X, A), (X, Y)], (1, 2, 3)),
    ]
    ids = set()
    for sources, masks in rows:
        for mask in masks:
            arrows = [(A, Y)] + [(X, v) for bit, v in [(1, A), (2, Y)] if bit & mask]
            member = graph(4, arrows, quantum=[(A, BY), (Y, BY)] + sources)
            assert index.key(member) == key, (sources, mask)
            ids.add(member.unique_unlabelled_id)
    assert len(ids) == 12

    generate = cardinality_tricks(SEEDS)[TRICK]
    moves = [(dict(params), child) for params, child in generate(target)
             if dict(params)['roles'] == (X, A, Y, BY)]
    for g in (extended, original):
        assert any(dict(params)['roles'] == (X, A, Y, BY) and dict(params)['seed'] == 'QG_Bell_Edge_Edge'
                   for params, _ in generate(g))
    (params, bell), = [(p, child) for p, child in moves if p['seed'] == 'QG_Bell_Edge_Edge']
    assert params['sizes'] == (2, 2, 2, 2) and params['order'] == 'CEDO'
    assert params['target_sizes'] == (2, 2, 2, 4) and params['recovery'] == 'keep E'
    (params, inst), = [(p, child) for p, child in moves if p['seed'] == 'QG_Instrumental_Edge']
    assert params['sizes'] == (3, 2, 2) and params['order'] == 'CDO'
    assert params['target_sizes'] == (3, 2, 2, 4) and params['recovery'] == 'stitch E=D'
    assert inst.unique_id == SEEDS['QG_Instrumental_Edge'].unique_id
    return target, bell, extended, original


def split_checks(g, child, endpoint):
    split = g.split_node(1)
    kept, _ = split.fritz_deletion(4, {0})
    assert kept == {0} and split.fritz_certificate(4, kept, {0}, use_lp=False) == 'parent'
    restricted = split._restrict_targets({4: kept})
    assert restricted.marginalize(0).unique_id == child.unique_id
    # Here the output indices are C,D,B', in this order.
    assert endpoint.unique_id == graph(3, [(2, 0), (0, 1)], [(0, 2)], [(0, 1)]).unique_id
    return split, restricted


def joint_prediction_checks(index, tetrahedron):
    # First remove A after predicting the split fields B' and C'.
    def joint_move(g, predictor, targets, mode):
        children = []
        for params, child in g.fritz_steps(target_mode=mode, use_lp=False, max_visible=5):
            step = dict(params)
            if (step['predictor'], step['targets'], step['certificate']) == ((predictor,), targets, 'dsep'):
                children.append(child)
        result, = children
        return result

    # Direct Markov relations can also certify both copies jointly, outside the
    # standard census stages that test just one field with the stronger engines.
    split = tetrahedron.split_node(1).split_node(2)
    _, parents = split.lp_structure
    restricted = dict(parents)
    for target in (4, 5):
        restricted[target], _ = split.fritz_deletion(target, {0})
    assert split._semigraphoid_certificate(frozenset({0}), restricted, (4, 5), try_markov=True) == 'markov'

    work = joint_move(tetrahedron, 0, (1, 2), 'split')
    # Surviving order is B,C,D,B',C'. D now predicts the same two fields.
    assert work.unique_id == graph(5, classical=[(0, 1, 3, 4), (0, 2, 3), (1, 2, 4)],
                                   quantum=[(0, 1, 2)]).unique_id
    bell = joint_move(work, 2, (3, 4), 'unsplit')
    assert bell.unique_id == graph(4, classical=[(0, 2), (1, 3)], quantum=[(0, 1)]).unique_id
    assert index.key(bell) == index.key(SEEDS['QG_Bell_C_C'])


def upward_checks(index, upper, triangle):
    # C,S,A,B here correspond to labels 0,1,2,3 in the census.
    facets = [(0, 1), (0, 2, 3), (1, 2, 3)]
    assert upper.unique_id == graph(4, [(2, 3)], quantum=facets).unique_id
    lower = graph(4, quantum=facets)
    assert index.key(lower) == (4, 0, 0, 1755)
    assert index.classical_class(index.key(upper)) == index.classical_class(index.key(lower))
    params, = [dict(p) for p, rep in index.upward_steps(upper) if index.key(rep) == index.key(lower)]
    assert params == {'above': str(upper.as_mDAG), 'below': str(lower.as_mDAG)}
    assert lower.fix_to_point_distribution_QmDAG(2).unique_id == triangle.unique_id
    return lower


def panel_graphs():
    """Read the visible arrows and every latent-to-visible incidence actually drawn."""
    src = (HERE / 'pictures.tex').read_text()
    calls = re.findall(r'\\Diagram\s*\{([\w-]+)\}\s*\{([^{}]*)\}\s*\{([^{}]*)\}\s*\{([^{}]*)\}', src)
    shared = (HERE.parent / 'cardinality-aware-fritz' / 'panels.tex').read_text()
    assert r'\input{../cardinality-aware-fritz/panels}' in src
    assert r'\input{panels}' in (HERE.parent / 'cardinality-aware-fritz' / 'graphs.tex').read_text()
    assert r'\def\panelLabelBY{\mathbf{B,\!Y}}' in shared and r'\censusLabelBY}{\mathbf{B,\!Y}}' in src
    visible = re.search(r'\\foreach .*? in \{(X/[^}]+)\}', shared).group(1)
    triptych = re.findall(r'\\FritzPanel\{(\w+)\}\{\d+\}\s*\{([^{}]*)\}\s*\{([^{}]*)\}\s*\{([^{}]*)\}', shared)
    assert [(name, dashed) for name, _, _, dashed in triptych] == [
        ('extended', 'C1/Y'), ('original', 'X/Y,A/Y'), ('bell', '')]
    for name, sources, solid, dashed in triptych:
        calls.append(('cardinality-' + name, visible, sources, solid + ',' + dashed))

    def fields(group):
        return [tuple(item.strip().split('/')) for item in group.strip().split(',') if item.strip()]

    panels = {}
    for name, vis, lat, wires in calls:
        vv = [node for node, x, y in fields(vis)]
        ll = [node for node, x, y in fields(lat)]
        assert name not in panels and len(set(vv + ll)) == len(vv) + len(ll), name
        recipients = {node: set() for node in ll}
        edges = set()
        for a, b in fields(wires):
            assert b in vv and (a in recipients or a in vv), (name, a, b)
            if a in recipients:
                assert b not in recipients[a], (name, a, b)
                recipients[a].add(b)
            else:
                assert (a, b) not in edges, (name, a, b)
                edges.add((a, b))
        assert all(re.fullmatch(r'[QC]\d+', node) and len(r) >= 2 for node, r in recipients.items()), name
        facets = [Counter(frozenset(r) for node, r in recipients.items() if node.startswith(prefix))
                  for prefix in 'CQ']
        panels[name] = (set(vv), edges, *facets)
    return panels


def check_figure_pairs():
    """Check which panels the article actually uses, including the shared KPC pair."""
    prefixes = {'degradation': 'deg', 'fixing': 'fix', 'naive': 'naive', 'teleportation': 'tele',
                'stitching': 'stitch', 'postselection': 'post', 'splitting': 'split', 'parent': 'parent',
                'dsep': 'dsep', 'semigraphoid': 'kpc', 'entropic': 'kpc',
                'upward': 'up'}
    # Read the first four arguments of each call, allowing nested braces in panel titles.
    src = (HERE / 'pictures.tex').read_text()
    found = {}
    for match in re.finditer(r'\\censusPair(?=\s*\{)', src):
        pos = match.end()
        args = []
        for _ in range(4):
            while src[pos].isspace():
                pos += 1
            assert src[pos] == '{'
            start = pos + 1
            depth = 1
            while depth:
                pos += 1
                depth += (src[pos] == '{') - (src[pos] == '}')
            args.append(src[start:pos])
            pos += 1
        name, before, _, after = args
        assert name not in found
        found[name] = (before, after)
    assert found == {k: (p + '-before', p + '-after') for k, p in prefixes.items()}

    main = (HERE / 'piggyback_rules.tex').read_text()
    body = main + ''.join((HERE / (name + '.tex')).read_text()
                          for name in re.findall(r'\\input\{([^}]+)\}', main))
    assert Counter(re.findall(r'\\censusfigure\{([a-z]+)\}', body)) == Counter([*prefixes, 'cardinality'])


def labelled(g, names):
    assert len(names) == len(set(names)) == g.number_of_visible
    edges = {(names[a], names[b]) for a, b in g.directed_structure_instance.edge_list}
    facets = [Counter(frozenset(names[i] for i in facet) for facet in hyp.simplicial_complex_as_sets)
              for hyp in (g.C_simplicial_complex_instance, g.Q_simplicial_complex_instance)]
    return (set(names), edges, *facets)


def check_unique_direct_rule(index, source, target, expected, use_mosek):
    """Try every one-step rule on every member, even when the census found a seed early."""
    from qc_gap_search import default_stages

    # Each Fritz stage contributes its own predictor pool, target and predictor modes,
    # and certification settings. Run the actual generators, without a root/stage cutoff.
    generators = list(index.lookup_tricks().items()) + [('degradation', degradation)]
    engine = 'both' if use_mosek else 'semigraphoid'
    for _, stage_rules, _, _, _ in default_stages(max_visible=6, engine=engine):
        generators.extend(stage_rules.items())
    target_key = index.key(target)
    members = index.members(index.key(source), fallback=source)
    hits = {name for member in members for name, generate in generators
            if any(index.key(child) == target_key for _, child in generate(member))}
    assert hits == {expected}, (index.key(source), target_key, expected, hits)


def main(use_mosek):
    index = ClassIndex((3, 4), verbose=False)
    cache = GapCache.load(seeds=SEEDS, keyed_by='class')
    paths = {case: replay(index, cache, case) for case in CASES}
    # The naive and stitching figures follow recorded alternatives to the cached proofs.
    stitch_input, _ = paths['stitch']
    stitch_params = ((('outcome', 1), ('source', 0)),)
    stitched = dict(stitch_input.node_stitching_steps())[stitch_params]
    assert stitched.unique_unlabelled_id == SEEDS['QG_Evans'].unique_unlabelled_id
    fix_input, _ = paths['fix']
    ordinary = fix_input.marginalize(0, apply_teleportation=False)
    assert ordinary.unique_id == graph(3, [(0, 1), (1, 2)], [(0, 1, 2)], [(1, 2)]).unique_id
    teleport_input, _ = paths['tele']
    ordinary = teleport_input.marginalize(0, apply_teleportation=False)
    assert ordinary.unique_id == graph(3, [(0, 1), (0, 2)], [(0, 1)], [(0, 2)]).unique_id
    post_input, _ = paths['post']
    assert post_input.fix_to_point_distribution_QmDAG(0).unique_id == graph(3, [(0, 1), (1, 2)]).unique_id
    naive_input, _ = paths['naive']
    naive = naive_input.marginalize(2, apply_teleportation=False)
    assert index.key(naive) == (3, 0, 3, 53)
    hybrid_seed = dict(naive.degradation_steps())[(('classical', ((1, 2),)),)]
    assert hybrid_seed.unique_unlabelled_id == SEEDS['QG_Triangle'].unique_unlabelled_id
    all_quantum_triangle = graph(3, quantum=[(0, 1), (0, 2), (1, 2)])
    assert naive_input.marginalize(2).unique_id == all_quantum_triangle.unique_id
    assert naive_input.fix_to_point_distribution_QmDAG(2).unique_id == graph(3, quantum=[(0, 1), (1, 2)]).unique_id
    split, restricted = split_checks(*paths['split'])
    joint_prediction_checks(index, paths['dsep'][0])
    kpc_checks(*paths['kpc'], use_mosek)
    binary_sources()
    bell_checks()
    bottleneck, bell, extended, original = cardinality_checks(index, cache)
    upper, triangle, _ = paths['up']
    lower = upward_checks(index, upper, triangle)

    panels = panel_graphs()
    expected = {}
    def pair(prefix, before, before_labels, after, after_labels):
        expected[prefix + '-before'] = labelled(before, before_labels)
        expected[prefix + '-after'] = labelled(after, after_labels)

    recorded_lower, triangle, hybrid = paths['deg']
    assert recorded_lower.unique_id == lower.unique_id
    pair('deg', triangle, 'CSB', hybrid, 'CSB')
    pair('naive', naive_input, 'ABCD', naive, 'ABD')
    pair('stitch', stitch_input, 'ABCD', stitched, 'BCD')
    for key, survivors in [('fix', 'BCD'), ('tele', 'BCD'), ('post', 'BCD'), ('dsep', 'BCD')]:
        before, after = paths[key]
        pair(key, before, 'ABCD', after, survivors)
    before, child, _ = paths['split']
    copy_labels = ('A', 'B', 'C', 'D', 'Bp')
    pair('split', before, 'ABCD', split, copy_labels)
    pair('parent', restricted, copy_labels, child, copy_labels[1:])
    labels = ('BY', 'X', 'A', 'Y')
    pair('kpc', paths['kpc'][0], labels, paths['kpc'][1], labels)
    expected['cardinality-extended'] = labelled(extended, labels)
    expected['cardinality-original'] = labelled(original, labels)
    expected['cardinality-bell'] = labelled(paths['kpc'][1], labels)
    pair('up', upper, 'CSAB', lower, 'CSAB')
    for rule, before, after in [
        ('degradation', triangle, hybrid),
        ('PD', *paths['fix']),
        ('naive_marginalization', naive_input, naive),
        ('teleportation_marginalization', *paths['tele']),
        ('node_stitching', stitch_input, stitched),
        ('conditioning', *paths['post']),
        (TRICK, bottleneck, bell),
        ('upward', upper, lower),
    ]:
        check_unique_direct_rule(index, before, after, rule, use_mosek)
    if use_mosek:
        assert entropy.TIMEOUTS[0] == 0, 'An LP timed out in the direct-rule comparison'
    assert set(expected) == set(panels), (expected.keys() - panels.keys(), panels.keys() - expected.keys())
    for panel, spec in expected.items():
        assert spec == panels[panel], (panel, spec, panels[panel])
    check_figure_pairs()
    print(f'{len(paths)} cache records and {len(panels)} labelled panels across 13 figures verified. '
          'Parent, d-separation, semigraphoid, Shannon-LP and cardinality checks passed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mosek', action='store_true', help='also run the census LP solver (requires a license)')
    main(parser.parse_args().mosek)
