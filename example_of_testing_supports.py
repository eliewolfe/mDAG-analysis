from __future__ import absolute_import
import numpy as np
from hypergraphs import Hypergraph
from directed_structures import DirectedStructure
from mDAG_advanced import mDAG


def graph_examples():
    G_Bell=mDAG(DirectedStructure([(0,3),(1,2)],4),Hypergraph([(2,3)],4))

    support=np.array([(0,0,0,0),(2,1,1,1),(2,0,1,1)])

    #mDAG.support_testing_instance(observed cardinalities, number of events)

    G_Bell.support_testing_instance((3,2,2,2),3).feasibleQ_from_matrix(support)


    ########################################

    G_chain=mDAG(DirectedStructure([(0,1),(1,2)],3),Hypergraph([],3))

    support=np.array([(0,0,0), (1,1,1)])

    G_chain.support_testing_instance((2,2,2),2).feasibleQ_from_matrix(support)

    ########################################

    G_reinforced_flag=mDAG(DirectedStructure([(2,1),(2,3),(1,3)],4),Hypergraph([(0,1),(0,3)],4))


    support=np.array([(0,0,0,0),(2,0,0,0),(0,0,0,1),(2,0,0,1),(0,0,1,0),
                      (2,0,1,0),(0,0,1,1),(2,0,1,1),(1,1,0,0),(3,1,0,0),(1,1,0,1),
                      (3,1,0,1),(1,1,1,0),(3,1,1,0),(1,1,1,1),(3,1,1,1)])

    G_reinforced_flag.support_testing_instance((4,2,2,2),16).feasibleQ_from_matrix(support)


def triangle_model_examples():
    from support_backend import one_off
    parents_of = ([3, 4], [4, 5], [3, 5])
    print('Known infeasible analysis:')
    sol = one_off(parents_of, [(1, 0, 0), (0, 1, 0), (0, 0, 1)], return_model=True)
    print(f'Feasible evaluation? {sol[0]}')
    print('Problematic clauses:')
    for fact in sol[1]:
        print(fact)
    print('\n****\n')
    print('Known feasible analysis:')
    sol = one_off(parents_of, [(1, 0, 0), (0, 1, 0), (0, 0, 1)], definite_events=[(1, 0, 0), (0, 1, 0)], return_model=True)
    print(f'Feasible evaluation? {sol[0]}')
    print('Model parameters:')
    for fact in sol[1]:
        print(fact)


def separation_examples():
    from support_backend import does_this_dsep_rule_out_this_support
    from radix import to_digits
    from mDAG_advanced import mDAG
    from hypergraphs import LabelledHypergraph, Hypergraph
    from directed_structures import LabelledDirectedStructure, DirectedStructure
    MarinaTest = mDAG(directed_structure_instance=DirectedStructure([], 4), simplicial_complex_instance=Hypergraph([], 4))
    st_instance = MarinaTest.support_testing_instance_binary(2)
    print(st_instance.feasibleQ_from_tuple((0, 14)))
    print(st_instance.feasibleQ_from_integer(14))
    print(st_instance.feasibleQ_from_matrix(np.array([[0, 0, 0, 0], [1, 1, 1, 1]])))
    print(does_this_dsep_rule_out_this_support([1, 2], [0], np.asarray([[0, 0, 0, 0], [0, 1, 1, 0]])))
    print(does_this_dsep_rule_out_this_support([0, 3], [1, 2], np.asarray([[0, 0, 0, 0], [1, 1, 1, 1]])))
    s = np.asarray([[0, 0, 0, 0, 0], [1, 1, 0, 1, 0], [0, 0, 1, 1, 1], [1, 1, 0, 0, 0], [1, 1, 1, 1, 1]])
    C = [1, 2]
    ab = [0, 4]
    print(does_this_dsep_rule_out_this_support(ab, C, s))
    import networkx as nx
    directed_dict_of_lists = {'C': ['A', 'B'], 'X': ['C'], 'D': ['A', 'B']}
    ds = LabelledDirectedStructure(['X', 'A', 'B', 'C', 'D'], nx.from_dict_of_lists(directed_dict_of_lists, create_using=nx.DiGraph).edges())
    simplicial_complex1 = LabelledHypergraph(['X', 'A', 'B', 'C', 'D'], [('A', 'X', 'D'), ('B', 'X', 'D'), ('A', 'C')])
    simplicial_complex2 = LabelledHypergraph(['X', 'A', 'B', 'C', 'D'], [('A', 'X', 'D'), ('B', 'X', 'D')])
    md1 = mDAG(ds, simplicial_complex1)
    md2 = mDAG(ds, simplicial_complex2)
    print('Hashing test: ', hash(simplicial_complex1), hash(ds), hash(md1))
    print(md2.all_esep)
    print(set(md2.infeasible_binary_supports_n_events_beyond_esep(4, verbose=True)).difference(md1.infeasible_binary_supports_n_events_beyond_esep(4, verbose=True)))
    print(to_digits(to_digits(9786, np.broadcast_to(2 ** 5, 4)), np.broadcast_to(2, 5)))
    print(set(md2.infeasible_binary_supports_n_events_beyond_esep_unlabelled(4, verbose=True)))
    print(set(md2.infeasible_binary_supports_n_events_unlabelled(4, verbose=True)))


if __name__ == "__main__":
    import argparse

    examples = {"graphs": graph_examples, "triangle": triangle_model_examples, "separation": separation_examples}
    parser = argparse.ArgumentParser(description="Examples of indexed support decisions and catalogues.")
    parser.add_argument("example", nargs="?", choices=examples, default="graphs")
    examples[parser.parse_args().example]()
