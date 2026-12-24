# Counting district-irreducible causal structures

There are **880 district-irreducible structures in 392 proven quantum equivalence classes** among the four-observable candidates. The automated search proves a quantum–classical (QC) gap for **843 structures in 355 classes**. The remaining **37** classes are singletons. Open means the search is inconclusive. The numbering below records that baseline.

[Three sufficient certificates for generalized Fritz prediction](information-bounded-prediction/generalized-fritz-prediction.pdf) compares the cardinality argument already used in this search with two further results. Applied directly to the table below, [reference settings resolve five classes and information bounds resolve eight more](information-bounded-prediction/census.md). Counting both the search and the additional proofs gives **368 of 392 classes** and **856 of 880 structures** with a gap, leaving **24** before further propagation. The search output and class numbers are unchanged.

## Separate the two changes

The unit of counting matters. We start with 996 all-quantum structures up to visible relabelling, after the classical latent-free screen. The search groups them into 426 classes using the current quantum-valid rules. The numbers below compare the same search with the certified binary-report stage of [PR #27](https://github.com/eliewolfe/mDAG-analysis/pull/27) disabled and enabled.

| Count | Binary stage | Proven classes / inputs | Proven structures / inputs | Open classes | Open structures |
|---|---|---:|---:|---:|---:|
| Full search | off | 380 / 426 | 935 / 996 | 46 | 61 |
| Full search | on | 385 / 426 | 951 / 996 | 41 | 45 |
| Only district-irreducible members | off | 350 / 392 | 827 / 880 | 42 | 53 |
| Only district-irreducible members | on | 355 / 392 | 843 / 880 | 37 | 37 |
| Full catalogue including consequences of factorization | off | 383 / 426 | 942 / 996 | 43 | 54 |
| Full catalogue including consequences of factorization | on | 389 / 426 | 959 / 996 | 37 | 37 |

PR #27 supplies five new search proofs covering sixteen structures. All sixteen survive the filter. The filter drops **116 structures** and **34 whole classes**, including four open classes with eight structures. Dropping entries alone proves nothing. We also inspected each removed structure's factors. With the binary stage on, **all 116 have a certified factor**. Before #27, 115 do. The eighth new gap on the original denominator uses both ideas.

These baselines refer to the [parent of #27](https://github.com/eliewolfe/mDAG-analysis/tree/f89a53336b000fa967586cb35f4a3132e4d58357). The earlier 418-class count used different metagraph rules.

## What a factor is

A district is a connected component of the shared-source hypergraph. For each nonsingleton district $D$, form the graph $H_D$ on $D$ and its distinct external parents. Keep precisely the visible arrows with head in $D$ and the complete source facets inside $D$. Give each external parent an independent full-support distribution. A parent with two children supplies the same input to both. Singletons have classical kernels and can be omitted in a gap test.

Every such factor is a fixed point of this operation. It has one nonsingleton district and every vertex outside that district is a parentless singleton with at least one child inside. Conversely, exactly these graphs return themselves as their sole nonsingleton factor. This is the existing [fundamental_graphQ](../mDAG_advanced.py) predicate. The term *irreducible* here refers only to district factorization. A factor can have as many visible vertices as the original graph.

## Why the gap test is exact

We use finite observed alphabets, arbitrary independent sources, local operations and classical communication of the observed values along the arrows. A graph has a gap if it admits at least one quantum distribution without a classical explanation. Then

```math
\operatorname{Gap}(G)\quad\Longleftrightarrow\quad
\bigvee_{D:\,|D|>1}\operatorname{Gap}(H_D).
```

**Assembling the factors.** A model supplies one kernel $q_D$ per district, evaluated at the values of its external parents. For a fixed complete outcome, the latent sums in a classical model and the trace in a quantum model separate over the independent sources of the different districts. Including the singleton factors gives

```math
p(x_V)=\prod_D q_D(x_D\mid x_{\operatorname{pa}(D)\setminus D}).
```

If every factor is gap-free, run each quantum kernel with independent full-support parents. A classical explanation realizes the kernel simultaneously for every input tuple, since each tuple has positive probability. Reuse its district mechanisms and supply the actual parents' values. Independent sources across districts reproduce the full product, including any zeros. Use the original visible topological order even when contracting the districts would give cycles.

**Recovering the factors.** Conversely, embed a positive quantum witness for one district by letting the outside vertices ignore every incoming system and arrow and output independent values. For any positive distribution from the graph, in any topological order,

```math
q_D(x_D\mid x_{\operatorname{pa}(D)\setminus D})
=\prod_{i\in D} p(x_i\mid x_{\lt i}).
```

Indeed, summing later outputs in reverse order removes their responses by normalization or by the quantum completeness relation. In the ratio of two consecutive prefix probabilities, all partial district products except the one being extended cancel. Multiplication over that district telescopes. Thus a classical model of the embedded law would supply the very same kernel, contradicting the witness. The product of conditionals can differ from conditioning jointly on all the parents.

**Zeros.** For fixed finite observed alphabets the classical model is closed. Holding other mechanisms fixed, a finite convex-hull bound compresses each independent latent in turn to at most one plus the dimension of the observed probability table. This leaves a compact parameter space. Add a sufficiently small independent chance at each vertex of reporting a uniform outcome and forwarding that actual value. This gives full support and preserves nonclassicality by continuity. Thus a positive witness always suffices. The argument is about existence and places no uniform cap on the witness alphabets.

**Verma-P.** For $X\to A\to Y\to B$ with sources on $XY$ and $AB$, the outcome kernel is $q_{AB}(a,b\mid x,y)=p(a\mid x)p(b\mid x,a,y)$. Its graph has independent inputs $X,Y$ and the $AB$ source. It is the ordinary Bell experiment. Conditioning on $Y$ in the full graph can select on $A$.

## Why the equivalence classes must be built first

The metagraph gives *proven* classes. The rules used to identify members preserve both classical and quantum model sets up to relabelling. Completeness of this classification is unnecessary. Equality of the quantum sets alone would not license transferring a gap if the classical sets differed.

| Full class type | Classes | Retained structures | Removed structures |
|---|---:|---:|---:|
| Every member fundamental | 381 | 712 | 0 |
| Mixed | 11 | 168 | 38 |
| No fundamental member | 34 | 0 | 78 |

For example, start with arrows from 0 to 1, 2, 3 and from 2 to 3, and sources on 01 and 03. Node 2 is outside the large district and has a parent. Adding a source on 23 makes the graph fundamental. The two graphs belong to the same proven class, key (4, 14, 0, 1683). Its three members include two fundamental ones.

Intersect each full class with the fundamental structures and count a nonempty intersection once. An arbitrary canonical representative test would give 390 classes. Requiring every member to pass would give 381. Deleting vertices from the metagraph before computing its strongly connected components can break equivalence paths. Likewise, different members can supply different proof steps. Keep the full graph for the search and relative numbering of the original certificates. Only the reporting layer selects the 392 classes and counts their surviving members. They intersect 342 classical classes.

## Which open problems disappeared?

| Before #27 | After #27, full search | Structures | Factor proof |
|---:|---:|---:|---|
| 4 | 1 | 1 | Stitch a free input to the other lab to obtain Evans |
| 14 | 9 | 5 | Bell, including the Verma-P example |
| 38 | 33 | 1 | The original Khanna–Pusey–Colbeck graph |
| 42 | 37 | 1 | The extended graph resolved by #27, formerly class 1 |

The original 46-class hierarchy had four links. A proof for class 1 implied proofs for 2, 3, 6 and 7. PR #27 resolves all five. No implication between distinct open inputs survives the full search, even after composing recorded paths. The only shared unsolved targets were six hybrids common to post-#27 classes 1 and 2. Class 1 now drops out. The 37 retained inputs reach 12,710 keys. Of these, 717 survive the screen, down from 824 before filtering. No surviving candidate is shared between two open inputs, including when recorded paths are composed. This concerns the recorded proof system. A stronger rule could relate them.

### Open classes with both historical numbers

Each row represents a single structure. A set in braces is one quantum source.

| Filtered | After #27 | Before #27 | Visible arrows and sources |
|---:|---:|---:|---|
| 1 | 2 | 5 | `0→1, 1→2, 1→3; Q{0,2}, Q{0,3}, Q{1,3}` |
| 2 | 3 | 8 | `0→3, 1→2; Q{0,1}, Q{0,2}, Q{1,2,3}` |
| 3 | 4 | 9 | `0→3, 1→2; Q{0,1}, Q{0,2,3}, Q{1,2,3}` |
| 4 | 5 | 10 | `0→3, 1→2; Q{0,1}, Q{0,2}, Q{0,3}, Q{1,2,3}` |
| 5 | 6 | 11 | `0→3, 1→2; Q{0,1}, Q{0,2}, Q{1,3}, Q{2,3}` |
| 6 | 7 | 12 | `0→3, 1→2; Q{0,1}, Q{0,2}, Q{1,2}, Q{1,3}, Q{2,3}` |
| 7 | 8 | 13 | `0→3, 1→2; Q{0,1}, Q{0,2}, Q{0,3}, Q{1,2}, Q{1,3}, Q{2,3}` |
| 8 | 10 | 15 | `0→1, 1→2, 2→3; Q{0,2}, Q{0,3}, Q{1,2,3}` |
| 9 | 11 | 16 | `0→1, 1→2, 2→3; Q{0,2}, Q{0,3}, Q{1,3}` |
| 10 | 12 | 17 | `0→1, 1→2, 2→3; Q{0,1}, Q{0,2}, Q{0,3}, Q{1,2,3}` |
| 11 | 13 | 18 | `0→1, 1→2, 2→3; Q{0,2}, Q{0,3}, Q{1,2}, Q{1,3}` |
| 12 | 14 | 19 | `0→1, 1→2, 2→3; Q{0,1}, Q{0,2}, Q{0,3}, Q{1,3}` |
| 13 | 15 | 20 | `0→1, 1→2, 2→3; Q{0,2}, Q{0,3}, Q{1,3}, Q{2,3}` |
| 14 | 16 | 21 | `0→1, 1→2, 2→3; Q{0,1}, Q{0,2}, Q{0,3}, Q{1,2}, Q{1,3}` |
| 15 | 17 | 22 | `0→1, 1→2, 2→3; Q{0,1}, Q{0,2}, Q{0,3}, Q{1,3}, Q{2,3}` |
| 16 | 18 | 23 | `0→1, 1→2, 2→3; Q{0,2}, Q{0,3}, Q{1,2}, Q{1,3}, Q{2,3}` |
| 17 | 19 | 24 | `0→1, 1→2, 2→3; Q{0,1}, Q{0,2}, Q{0,3}, Q{1,2}, Q{1,3}, Q{2,3}` |
| 18 | 20 | 25 | `0→3, 1→2, 2→3; Q{0,1}, Q{0,2}, Q{1,2,3}` |
| 19 | 21 | 26 | `0→3, 1→2, 2→3; Q{0,1}, Q{0,2,3}, Q{1,2,3}` |
| 20 | 22 | 27 | `0→3, 1→2, 2→3; Q{0,1}, Q{0,2}, Q{1,3}` |
| 21 | 23 | 28 | `0→3, 1→2, 2→3; Q{0,1}, Q{0,2,3}, Q{1,3}` |
| 22 | 24 | 29 | `0→3, 1→2, 2→3; Q{0,1}, Q{0,2}, Q{0,3}, Q{1,2,3}` |
| 23 | 25 | 30 | `0→3, 1→2, 2→3; Q{0,1}, Q{0,2}, Q{1,2}, Q{1,3}` |
| 24 | 26 | 31 | `0→3, 1→2, 2→3; Q{0,1}, Q{0,2,3}, Q{1,2}, Q{1,3}` |
| 25 | 27 | 32 | `0→3, 1→2, 2→3; Q{0,1}, Q{0,2}, Q{1,3}, Q{2,3}` |
| 26 | 28 | 33 | `0→3, 1→2, 2→3; Q{0,1}, Q{0,2}, Q{0,3}, Q{1,3}` |
| 27 | 29 | 34 | `0→3, 1→2, 2→3; Q{0,1}, Q{0,2}, Q{1,2}, Q{1,3}, Q{2,3}` |
| 28 | 30 | 35 | `0→3, 1→2, 2→3; Q{0,1}, Q{0,2}, Q{0,3}, Q{1,2}, Q{1,3}` |
| 29 | 31 | 36 | `0→3, 1→2, 2→3; Q{0,1}, Q{0,2}, Q{0,3}, Q{1,3}, Q{2,3}` |
| 30 | 32 | 37 | `0→3, 1→2, 2→3; Q{0,1}, Q{0,2}, Q{0,3}, Q{1,2}, Q{1,3}, Q{2,3}` |
| 31 | 34 | 39 | `0→1, 1→2, 1→3, 2→3; Q{0,2}, Q{0,3}, Q{1,2}` |
| 32 | 35 | 40 | `0→1, 1→2, 1→3, 2→3; Q{0,2}, Q{0,3}, Q{1,3}` |
| 33 | 36 | 41 | `0→1, 1→2, 1→3, 2→3; Q{0,2}, Q{0,3}, Q{1,2,3}` |
| 34 | 38 | 43 | `0→1, 1→2, 1→3, 2→3; Q{0,2}, Q{0,3}, Q{1,2}, Q{1,3}` |
| 35 | 39 | 44 | `0→1, 1→2, 1→3, 2→3; Q{0,2}, Q{0,3}, Q{1,2}, Q{2,3}` |
| 36 | 40 | 45 | `0→1, 1→2, 1→3, 2→3; Q{0,2}, Q{0,3}, Q{1,3}, Q{2,3}` |
| 37 | 41 | 46 | `0→1, 1→2, 1→3, 2→3; Q{0,2}, Q{0,3}, Q{1,2}, Q{1,3}, Q{2,3}` |

## Precedents and suggested attribution

[Henson, Lal and Pusey, §5.2, Table 1 and Appendices D–E](https://arxiv.org/pdf/1405.2572v2#page=22) screened generalized DAGs for equality of the classical model and the set defined by observable conditional independences. They removed cases reducible to smaller interesting cases. Their D.1 and D.2 compare marginal model sets under specified transformations. D.3 gives the implication for strict inclusion, with an equivalence for certain transformations. They explicitly use products for disconnected components in D.1(1). Their counts include latent vertices. They report 96 five-node cases left by the first screen, then two five-node and eighteen six-node cases after reductions. This is a precedent for reduced counts. Their listed operations do not give the district-kernel equivalence above.

[Evans, Definition 5.3, Proposition 5.4 and Example 5.6](https://arxiv.org/pdf/1408.1809v2#page=16) gives the district graph, classical factorization and a Verma example. For the generalized probabilistic theory treatment see [Zhang, Wang and Wolfe, Theorem 1 and the appendix proof of Lemma 2](https://arxiv.org/abs/2411.11614). The quantum trace and classical reconstruction arguments above state explicitly what we use. The codebase already used the graph predicate in [an earlier survey](../Special%20Applications/Shashaank%20Project.py).

Suggested manuscript wording follows.

> Following Henson, Lal and Pusey, we distinguish a direct enumeration from one that omits reducible instances. We use the district graphs of Evans. For independent sources and classical visible arrows we show that a quantum–classical gap exists exactly when at least one district graph has a gap. We count the fundamental members of each proven observational equivalence class and retain the full classes for proof search.

## Reproduction

```sh
python "Special Applications/proving_QC_Gaps.py"
python "Special Applications/proving_QC_Gaps.py" --no-cardinality
python "Special Applications/proving_QC_Gaps.py" --all-structures
python "Special Applications/proving_QC_Gaps.py" --all-structures --no-cardinality
python "Special Applications/open_classes_analysis.py"
python "Special Applications/open_classes_analysis.py" --all-structures
python -m pytest -q tests/test_district_counting.py
python -m pytest -q -m slow tests/test_district_counting.py tests/test_growth_census.py
```

The [counting code](../district_counting.py) takes a full search report. It records each excluded member and its district keys. The [primary CLI](../Special%20Applications/proving_QC_Gaps.py) prints the extra recoveries on the original denominator separately. No factorization edges are added to the search or its cache. The [full proof tables](piggybacks.md) and [full open-class analysis](open_classes.md) retain the original search denominator and post-#27 numbering. Use `--all-structures` to compare with those tables.
