# The 41 open classes and their common targets

> These tables describe the full proof search (`--all-structures`). See the [district-irreducible census](district_census.md) for the 37 classes left by that search after filtering, both numbering systems and the effect of factorization. [Direct proofs beyond the search](information-bounded-prediction/census.md) cover 13 of those 37, leaving 24.

The four-node census establishes a quantum–classical gap for 385 of 426 input classes. The **41 open classes contain 45 structures**. Here “open” means unresolved by the recorded search. Neither a gap nor equality of the two models follows from that status.

Roger Colbeck asked which open classes would follow from a proof of a gap in any one of them. **No open class now proves another** by the recorded implications. Two classes can still benefit from the same proof. Classes 1 and 2 both reduce to six hybrid structures, and a gap in any one of the six would settle both classes. The other 39 classes have no common candidate with another open class.

### What changed with cardinality-aware Fritz prediction?

The [previous list](https://github.com/eliewolfe/mDAG-analysis/blob/361c9f900542a40f33d78ec4175ab203c6059b5b/manuscript/open_classes.md) contained 46 classes. A gap for former class **1** would prove gaps for former classes **2, 3, 6 and 7**. Those four implications were the only links among the 46 classes. The five classes contain 16 structures. The cardinality-aware Fritz argument settles all five using a binary sender. Former class 1 included the Khanna–Pusey–Colbeck graph with an additional independent source shared by the sender and receiver. Section 1.3 below explains what the binary bound contributes.

Throughout the rest of the note we use the **new numbering** in [the main manuscript, §10.1](piggybacks.md#101-the-41-open-classes). Former classes 4 and 5 are now 1 and 2. Subtract five from every former number from 8 to 46.

**Table 1.** Examples of hypotheses and the classes they would settle.

| A proposed proof | Consequence |
|---|---|
| A gap for `0→1, 1→2, 1→3; C{0,1,2}, C{0,1,3}, Q{0,2}, Q{0,3}` | Classes 1 and 2 |
| A gap for the Evans structure with **one** classical source | Class 2 |
| A gap for `0→2, 1→2, 2→3; C{0,1,2}, Q{1,3}` | Class 9, with five structures |

In the graph notation, `C{…}` denotes an independent classical source and `Q{…}` an independent quantum source shared by the listed vertices.

## 1. The proof hierarchy

### 1.1 What the search tests

For each open class in turn, assume a gap with **no bound on the witness alphabet**. Search backwards through the recorded transitions for the consequences. A separate forward search from every open class checks which hypotheses the class could use. The two tests agree on all ordered pairs. A hypothetical gap alone supplies no new cardinality certificate. In particular a step requiring a binary witness still needs a proof that the familiar graph admits such a witness.

The census permits one increase in the number of visible vertices along a proof path. Both searches track the remaining allowance. We also ask what follows by composing independently established implications, which can spend more than one allowance. Neither search finds an implication between different open classes. Composition also gives no additional input gap.

### 1.2 The remaining classes

Class 9 contains five structures. Each of the other 40 classes contains one.

<details><summary>All 41 classes in census order</summary>

**Table 2.** The open classes in the four-node census.

| Class | Structures | Representative |
|---:|---:|---|
| 1 | 1 | 0→1, 1→2, 1→3; Q{0,2}, Q{0,3} |
| 2 | 1 | 0→1, 1→2, 1→3; Q{0,2}, Q{0,3}, Q{1,3} |
| 3 | 1 | 0→3, 1→2; Q{0,1}, Q{0,2}, Q{1,2,3} |
| 4 | 1 | 0→3, 1→2; Q{0,1}, Q{0,2,3}, Q{1,2,3} |
| 5 | 1 | 0→3, 1→2; Q{0,1}, Q{0,2}, Q{0,3}, Q{1,2,3} |
| 6 | 1 | 0→3, 1→2; Q{0,1}, Q{0,2}, Q{1,3}, Q{2,3} |
| 7 | 1 | 0→3, 1→2; Q{0,1}, Q{0,2}, Q{1,2}, Q{1,3}, Q{2,3} |
| 8 | 1 | 0→3, 1→2; Q{0,1}, Q{0,2}, Q{0,3}, Q{1,2}, Q{1,3}, Q{2,3} |
| 9 | 5 | 0→2, 1→2, 2→3; Q{0,1}, Q{1,3} |
| 10 | 1 | 0→1, 1→2, 2→3; Q{0,2}, Q{0,3}, Q{1,2,3} |
| 11 | 1 | 0→1, 1→2, 2→3; Q{0,2}, Q{0,3}, Q{1,3} |
| 12 | 1 | 0→1, 1→2, 2→3; Q{0,1}, Q{0,2}, Q{0,3}, Q{1,2,3} |
| 13 | 1 | 0→1, 1→2, 2→3; Q{0,2}, Q{0,3}, Q{1,2}, Q{1,3} |
| 14 | 1 | 0→1, 1→2, 2→3; Q{0,1}, Q{0,2}, Q{0,3}, Q{1,3} |
| 15 | 1 | 0→1, 1→2, 2→3; Q{0,2}, Q{0,3}, Q{1,3}, Q{2,3} |
| 16 | 1 | 0→1, 1→2, 2→3; Q{0,1}, Q{0,2}, Q{0,3}, Q{1,2}, Q{1,3} |
| 17 | 1 | 0→1, 1→2, 2→3; Q{0,1}, Q{0,2}, Q{0,3}, Q{1,3}, Q{2,3} |
| 18 | 1 | 0→1, 1→2, 2→3; Q{0,2}, Q{0,3}, Q{1,2}, Q{1,3}, Q{2,3} |
| 19 | 1 | 0→1, 1→2, 2→3; Q{0,1}, Q{0,2}, Q{0,3}, Q{1,2}, Q{1,3}, Q{2,3} |
| 20 | 1 | 0→3, 1→2, 2→3; Q{0,1}, Q{0,2}, Q{1,2,3} |
| 21 | 1 | 0→3, 1→2, 2→3; Q{0,1}, Q{0,2,3}, Q{1,2,3} |
| 22 | 1 | 0→3, 1→2, 2→3; Q{0,1}, Q{0,2}, Q{1,3} |
| 23 | 1 | 0→3, 1→2, 2→3; Q{0,1}, Q{0,2,3}, Q{1,3} |
| 24 | 1 | 0→3, 1→2, 2→3; Q{0,1}, Q{0,2}, Q{0,3}, Q{1,2,3} |
| 25 | 1 | 0→3, 1→2, 2→3; Q{0,1}, Q{0,2}, Q{1,2}, Q{1,3} |
| 26 | 1 | 0→3, 1→2, 2→3; Q{0,1}, Q{0,2,3}, Q{1,2}, Q{1,3} |
| 27 | 1 | 0→3, 1→2, 2→3; Q{0,1}, Q{0,2}, Q{1,3}, Q{2,3} |
| 28 | 1 | 0→3, 1→2, 2→3; Q{0,1}, Q{0,2}, Q{0,3}, Q{1,3} |
| 29 | 1 | 0→3, 1→2, 2→3; Q{0,1}, Q{0,2}, Q{1,2}, Q{1,3}, Q{2,3} |
| 30 | 1 | 0→3, 1→2, 2→3; Q{0,1}, Q{0,2}, Q{0,3}, Q{1,2}, Q{1,3} |
| 31 | 1 | 0→3, 1→2, 2→3; Q{0,1}, Q{0,2}, Q{0,3}, Q{1,3}, Q{2,3} |
| 32 | 1 | 0→3, 1→2, 2→3; Q{0,1}, Q{0,2}, Q{0,3}, Q{1,2}, Q{1,3}, Q{2,3} |
| 33 | 1 | 0→1, 1→2, 1→3, 2→3; Q{0,2}, Q{0,3} |
| 34 | 1 | 0→1, 1→2, 1→3, 2→3; Q{0,2}, Q{0,3}, Q{1,2} |
| 35 | 1 | 0→1, 1→2, 1→3, 2→3; Q{0,2}, Q{0,3}, Q{1,3} |
| 36 | 1 | 0→1, 1→2, 1→3, 2→3; Q{0,2}, Q{0,3}, Q{1,2,3} |
| 37 | 1 | 0→1, 1→2, 1→3, 2→3; Q{0,2}, Q{0,3}, Q{2,3} |
| 38 | 1 | 0→1, 1→2, 1→3, 2→3; Q{0,2}, Q{0,3}, Q{1,2}, Q{1,3} |
| 39 | 1 | 0→1, 1→2, 1→3, 2→3; Q{0,2}, Q{0,3}, Q{1,2}, Q{2,3} |
| 40 | 1 | 0→1, 1→2, 1→3, 2→3; Q{0,2}, Q{0,3}, Q{1,3}, Q{2,3} |
| 41 | 1 | 0→1, 1→2, 1→3, 2→3; Q{0,2}, Q{0,3}, Q{1,2}, Q{1,3}, Q{2,3} |

</details>

### 1.3 Why the previous hierarchy disappears

In the [three-panel comparison](cardinality-aware-fritz/cardinality-aware-fritz.pdf), panel (a) represents former class 1 with two sources used classically. The hybrid is `1→2, 1→3, 2→3; C{2,3}, C{0,3}, Q{0,2}`. Vertex 0 reports $B,Y$ jointly and $(X,A,Y)=(1,2,3)$. The separate vertex $Y$ is predicted by the second field. The earlier drawing with one classical source on $X,A,Y$ is equivalent. That source can distribute the setting $X$ together with independent randomness for $A,Y$. Conversely the two recipients can sample the original source conditionally on $X$ using shared randomness.

Removing the extra source input $\lambda_1\to Y$ gives the original KPC graph in (b). To justify the deletion, hold $X,\lambda_1$ fixed. If even one value of $\lambda_2$ requires the receiver to distinguish two answers, the sender at $A$ must encode those answers in disjoint sets of reports. Two answers exhaust a binary alphabet. The sender cannot change the encoding on other rows because the sender never sees $\lambda_2$.

The [cardinality-aware Fritz argument](piggybacks.md#710-cardinality-aware-fritz-prediction) combines the restriction with $Y\perp(X,A)$ to recover a classical Bell model in (c), contradicting the CHSH violation. Starting at (b), the ordinary Fritz proof already removes $X\to Y$ and $A\to Y$ without a size bound. Hence the hybrid has a gap. Upgrading the classical sources proves a gap for former class 1. The census also checks the [direct Bell reduction](piggybacks.md#11-the-census-over-quantum-classes) on every member of all five former classes. The [illustrated proof](cardinality-aware-fritz/cardinality-aware-fritz.pdf) explains why the argument no longer works for arbitrary witness alphabets.

### 1.4 The targets shared by classes 1 and 2

Both classes have arrows `0→1, 1→2, 1→3` and sources `Q{0,2}, Q{0,3}`. Class 2 has the extra source `Q{1,3}`. The additional source can enlarge the classical model, so simply ignoring the source in a quantum experiment does not prove a gap.

Three of the six shared candidates occur as outputs of the main search. The other three appear only when the program checks for known gaps after changing a quantum source to a classical one.

**Table 3.** Common candidates reached beyond the degradation lookups.

| Shared target | Key for the analysis script |
|---|---|
| `1→2, 1→3; C{0,1,2}, C{0,1,3}, Q{0,2}, Q{0,3}` | `4,6,219,202` |
| `0→1, 1→2, 1→3; C{0,1,2}, C{0,1,3}, Q{0,2}, Q{0,3}` | `4,28,183,166` |
| `0→1, 1→2, 1→3, 4→2, 4→3; C{0,1,2,4}, C{0,1,3,4}, Q{0,2}, Q{0,3}` | `5,1816,751,652` |

From either class, a copy of vertex 0 predicts vertex 1. Keeping vertex 1 unsplit gives the first target. Splitting vertex 1 gives the last target, with a degradation of the extra source in class 2. Fixing the added vertex 4 then gives the middle target. Replacing the quantum source `Q{0,2}` by a classical one in each row gives the three lookup targets up to relabelling.

**A target specific to class 2.** Marginalizing vertex 0 gives `0→1, 0→2; C{0,1}, Q{0,2}`, the Evans structure with one classical source. The Evans witness in the [seed list](../known_QC_gaps.py) uses two quantum sources. The binary bound on the central report does not supply the missing quantum source.

**Targets specific to class 9.** Excluding the degradation lookups, the search reaches 20 candidate hybrids on four nodes, including `0→2, 1→2, 2→3; C{0,1,2}, Q{1,3}`. One proof for any of those targets would settle all five structures in the class.

### 1.5 Which targets survive screening?

The 41 open classes reach **14,246 distinct keys** in the bounded search. A key identifies a quantum equivalence class or an intermediate structure up to the identifications used in the search. The screen assigns each excluded target to the first applicable reason in Table 4. Passing a screen leaves a candidate, without establishing a gap.

**Table 4.** Results of screening the reachable targets.

| Visible vertices | Reached | No quantum source | Latent-free classical class | Saturated by a shared source | Every quantum source replaceable | Candidates |
|---|---:|---:|---:|---:|---:|---:|
| 3 | 93 | 17 | 74 | 0 | 1 | 1 |
| 4 | 13,060 | 35 | 12,266 | 0 | 6 | 753 |
| 5 | 1,043 | 49 | 934 | 0 | 1 | 59 |
| 6 | 50 | 0 | untested | 39 | 0 | 11 |

The classical screen forgets source colours and removes dominated facets. A classical class containing a latent-free DAG already gives equality of the classical and quantum models. The five-node screen contains 708,635 canonical IDs. At six nodes the census uses a sufficient saturation test because a full classical metagraph is unavailable. Suppose a shared source reaches a set of parties. If the remaining parties form a complete DAG and each sends its value to every source member, the DAG can generate any joint distribution on those remaining parties. The shared source and broadcast values suffice to generate any conditional distribution on its members. The test excludes 39 keys and leaves 11 without a full screen.

Of the **824 candidates**, 715 occur only in the degradation lookups. The other 109 comprise the 41 open classes and 68 intermediates. Both the bounded search and composition identify the same six shared candidates, all reached from classes 1 and 2 alone. Composition reaches 48 further keys from class 9.

### 1.6 How far the search goes

The census retains proofs of intermediate gaps even when a shorter proof settles the same input. The search tests cardinality restrictions against certified witnesses. Ordinary Fritz moves still include parent prediction and the sibling certificates described in the [main manuscript](piggybacks.md). A growing move can take four visible vertices directly to six. The new graph may already be a seed or may admit a reduction to fewer vertices. The search resumes at or below the specified size with moves that do not increase the number of vertices. Later reductions do not restore the growth allowance.

**Table 5.** Effect of increasing the search depth and the maximum number of vertices.

| Search | Proven input classes | Proven keys including intermediates |
|---|---:|---:|
| Depth-one cascade, cap five | 385 | 429 |
| Deeper search, cap five, closure through four | 385 | 510 |
| Deeper search, cap six, closure through five | 385 | 570 |

### 1.7 Families of representatives

**Table 6.** Grouping the representatives by their visible arrows.

| Directed edges of the representative | Classes |
|---|---|
| 0→1, 1→2, 1→3 | 1, 2 |
| 0→3, 1→2 | 3–8 |
| 0→2, 1→2, 2→3 | 9 |
| 0→1, 1→2, 2→3 | 10–19 |
| 0→3, 1→2, 2→3 | 20–32 |
| 0→1, 1→2, 1→3, 2→3 | 33–41 |

## 2. Where to put effort

1. **The common targets of classes 1 and 2.** Each of the six candidates would settle both classes.
2. **The Evans hybrid.** The three-node question is of independent interest and a gap would settle class 2.
3. **The hybrids of class 9.** Their value is the number of structures covered by a single class.
4. **New classical equivalences.** Section 3 identifies possible links that the existing piggybacks cannot certify.

## 3. Could new classical equivalences help?

### 3.1 How a classical result can transfer a gap

Suppose $r$ has all the resources of $b$ and possibly additional edges or sources. A quantum experiment on $b$ can ignore the additions on $r,$ so $\mathcal Q(b)\subseteq\mathcal Q(r).$ If the two graphs have the same classical model, every witness of a gap on $b$ works on $r.$ The upward rule requires the classical equality $\mathcal C(b)=\mathcal C(r).$ A single support compatible with $r$ and incompatible with $b$ disproves the equality.

A different question arises when only a source colour changes. A classical source and its quantum upgrade give the same classical model. If they also admit the same quantum distributions, the hybrid inherits the gap of the upgraded structure.

### 3.2 Equivalences already in the classical metagraph

The four-node metagraph contains 396 established classical classes, including 20 with a latent-free member. Within each row of Table 7, the last column describes all quantum classes in each classical class.

**Table 7.** Status of quantum classes within each established classical class.

| Quantum classes per classical class | Classical classes | Status |
|---:|---:|---|
| 1 | 20 | Latent-free equivalent |
| 1 | 313 | Gap proven |
| 1 | 41 | Open |
| 2 | 12 | Gap proven |
| 3 | 4 | Gap proven |
| 4 | 1 | Gap proven |
| 5 | 2 | Gap proven |
| 6 | 1 | Gap proven |
| 7 | 1 | Gap proven |
| 9 | 1 | Gap proven |

Each open class is the only quantum class in its classical class. Proving the quantum validity of further identifications already present in the classical metagraph could simplify the classification of proven gaps. The 41 open classes would remain separate.

### 3.3 Searching for new classical equivalences

Take every structurally comparable pair with an upper structure $r$ in an open class and a lower structure $b$ in a different open or proven class. Table 8 counts pairs of structures still indistinguishable after each test. The support comparison uses binary values on all four vertices. The test compares the lists of infeasible supports up to relabelling, omitting those already excluded by e-separation.

**Table 8.** Comparable pairs of structures still indistinguishable after each test.

| Test | Lower class proven | Lower class open |
|---|---:|---:|
| Structural inclusion | 2,827 | 242 |
| Same skeleton and d-separations | 175 | 211 |
| Same e-separations and densely connected pairs | 175 | 210 |
| Same infeasible supports through 2 events | 1 | 210 |
| Through 3 events | 0 | 130 |
| Through 4 events | 0 | 58 |
| Through 5 events | 0 | 28 |
| Through 6 events | 0 | 23 |
| Through 7 events | 0 | 23 |

The six- and seven-event rows were obtained by restricting the [previous comparison](https://github.com/eliewolfe/mDAG-analysis/blob/361c9f900542a40f33d78ec4175ab203c6059b5b/manuscript/open_classes.md#33-new-classical-equivalences-through-the-upward-rule) to the remaining classes. Of the 25 surviving pairs of open structures, only two involved a newly solved class. Both joined the former classes 1 and 7.

**Comparison with a proven gap.** Supports of at most three events already suffice to separate every pair left by the structural tests. No current open class can be resolved by proving classical equality to a structurally weaker graph with a known gap in the four-node input list.

**Comparison with another open class.** The 23 remaining pairs split into two families. Failure to separate a pair at finite support sizes does not establish equivalence.

#### Seven graphs with no incompatible binary support

Fifteen pairs lie within the family studied by Khanna, Ansanelli, Pusey and Wolfe in [arXiv:2308.02380](https://arxiv.org/abs/2308.02380), Remark 47 and Section 5. All seven graphs have arrows `0→1, 1→2, 1→3, 2→3`, sources `Q{0,2}, Q{0,3}` and further sources among vertices 1, 2 and 3. Every binary support is compatible with every graph in the family. A seven-event support with a ternary value at vertex 0 separates the graphs into two groups.

**Table 9.** The seven graphs tested with a ternary variable at vertex 0.

| Reference | Classes | Result for the ternary support |
|---|---|---|
| Table 2 of the paper | 34, 35, 39, 40 | Incompatible with each graph |
| Table 3 of the paper | 36, 38, 41 | Compatible with each graph |

The [stored support](../Special%20Applications/the_7_hard_graphs.py) has fifth event $(1,1,0,1),$ where Eq. (17) of the arXiv version prints $(1,1,0,0).$ The analysis script checks the stored support directly. The ten comparable pairs across groups are classically distinct. The five remaining pairs, written as (upper, lower), are $(39,34),$ $(40,35),$ $(36,38),$ $(36,41)$ and $(41,38).$

For classes 36, 38 and 41 the paper found no incompatible support at the cardinalities tested. Each graph has no visible conditional independence. If the classical model in each case comprises all distributions, all three are gap-free.

#### An additional source along an existing arrow

In the other eight pairs, the upper class adds a single two-party source to an existing visible edge. The sender has other inputs, so the known source-removal rule does not apply.

**Table 10.** Pairs differing by one additional source along an edge.

| Upper | Lower | Additional source and edge |
|---:|---:|---|
| 5 | 3 | `Q{0,3}` on `0→3` |
| 12 | 10 | `Q{0,1}` on `0→1` |
| 16 | 13 | `Q{0,1}` on `0→1` |
| 19 | 18 | `Q{0,1}` on `0→1` |
| 24 | 20 | `Q{0,3}` on `0→3` |
| 26 | 23 | `Q{1,2}` on `1→2` |
| 30 | 25 | `Q{0,3}` on `0→3` |
| 32 | 29 | `Q{0,3}` on `0→3` |

**Conditional count.** If all thirteen remaining classical equivalences held, a proof of a gap in a lower class would settle the corresponding upper class. The thirteen pairs have twelve distinct upper classes. Since the implications form no cycle, gap proofs for the other 29 classes would suffice to prove gaps in all 41. The census assumes none of these equalities.

### 3.4 Upgrading a classical source

Among the candidates with at most four visible vertices, 40 hybrids have an all-quantum upgrade with a proven gap. A proof that the relevant upgrade preserves the quantum model would settle the hybrid and every open class that reduces to the hybrid.

**Table 11.** Hybrid targets whose all-quantum upgrades have known gaps.

| Reached from | Candidates | Example | All-quantum upgrade |
|---|---:|---|---|
| Classes 1 and 2 | 4 | `0→1, 1→2, 1→3; C{0,1,2}, C{0,1,3}, Q{0,2}, Q{0,3}` | `0→1, 1→2, 1→3; Q{0,1,2}, Q{0,1,3}` |
| Class 2 alone | 6 | `0→1, 0→2; C{0,1}, Q{0,2}` | `0→1, 0→2; Q{0,1}, Q{0,2}` |
| Class 9 alone | 30 | `0→2, 1→2, 2→3; C{0,1,2}, Q{1,3}` | `0→2, 1→2, 2→3; Q{0,1,2}, Q{1,3}` |

For the first example, an upgrade makes a three-party quantum state available where previously only two parties shared a quantum state. A direct gap proof for the hybrid may be easier than proving equality of the two quantum models.

## 4. Reproducing the analysis

Run the [analysis script](../Special%20Applications/open_classes_analysis.py) from the repository root. The hierarchy and candidate counts precede the optional, more expensive support comparisons. The second command prints the reductions from classes 1 and 2 to the same four-node target. The third prints the single marginalization from class 2 to the Evans hybrid. The last command recovers the earlier hierarchy and numbering without the cardinality argument.

```sh
python "Special Applications/open_classes_analysis.py" --events 7
python "Special Applications/open_classes_analysis.py" --target-key 4,28,183,166
python "Special Applications/open_classes_analysis.py" --target-key 3,6,3,5
python "Special Applications/open_classes_analysis.py" --no-cardinality --events 2
```

For the growth budgets in §1.6, compare the following commands with the depth-one run in [the main manuscript](piggybacks.md).

```sh
python "Special Applications/fritz_growth_experiment.py" --cold-cap 5 --resume-at 4
python "Special Applications/fritz_growth_experiment.py" --cold-cap 6 --resume-at 5
```
