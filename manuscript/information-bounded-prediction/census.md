# Thirteen direct proofs beyond the automated census

We use the [37 district-irreducible open classes after PR #28](../district_census.md#open-classes-with-both-historical-numbers). These are classes of graphs identified by rules that preserve both classical and quantum observable distributions. Here each open class has a single retained graph up to relabelling. Each shared source in this catalogue may distribute quantum systems. The comparisons below use only **direct placements** of the four roles. The automated search includes the cardinality certificate. The reference and information proofs are applied separately here.

## Graph family

Try every assignment of the four visible nodes to $(F,X,A,E).$ In the table below, a group such as XAE is one independent source reaching exactly those three sites. A comma separates independent sources.

* Require $X\to A.$ The only other allowed arrows are $F\to X,$ $X\to E$ and $A\to E.$ The proof permits any subset of those three, including the empty set.
* Require separate sources FA and FE. Allow any further sources confined to XAE. In particular no source can reach F and X together, or reach F and both receivers.
* For the shorter proof also require that no source reaches both X and A.

**The quantum direction.** Use the experiment in the [main proof](README.md#the-quantum-direction). The FA source supplies entangled pairs and the FE source supplies the classical label. At X, use private randomness. At A, read X. At E, report the label from FE regardless of the incoming arrows. This construction uses no other source. It works even when X has no visible input and E has no visible parents.

**The classical direction.** Combine all remaining sources and downstream private coins into W. Grant X, A and E access to the whole block. This can only enlarge the available set of classical explanations. Any missing input in the main response functions can be ignored. The [information argument](README.md#the-classical-direction) excludes the chosen distribution even with all these inputs. No monotonicity of a gap under arbitrary edge deletion or addition is needed.

## When one pair suffices

If X and A share no source, split the downstream randomness into independent blocks V and R. Put every source reaching X and its private randomness in V. Put the remaining downstream randomness in R. The four blocks U, L, V and R are independent. The responses are then of the form

```math
F=\phi(U,L),\qquad X=g(F,V),\qquad A=d(X,U,R),\qquad E=e(X,A,L,V,R).
```

The reference trial fixes $Y=\psi(L)$ by the same majority argument. At fixed $u,\ell,r$ the chance of any branch is $p_x$ because only V decides it once F is known. Conditioning on the branch leaves the joint distribution of U, L and R unchanged. The table $T=(d(0,U,R),d(1,U,R))$ therefore has both required marginals with F and is independent of Y.

With one pair, the two parity tests would give a guess $A_0\oplus A_1$ for the fair bit Y with error at most $1-1/\sqrt 2\lt1/2.$ An independent table can only guess with error $1/2.$ Thus the direct reference argument alone excludes this law. When X and A share a source this step can fail, as the [one-pair simulation](README.md#why-one-pair-is-inconclusive) demonstrates.

## Direct matches

The node order in the existing catalogue is $(0,1,2,3)=(F,X,A,E)$ in the displayed placements. Each match happens to include the optional arrow F → X as well as X → A and the sources FA and FE. For the longer experiment we use [the 27-pair bound](extensions.md#counting-errors-at-27-pairs). The 40-pair proof gives exactly the same matches. The names in the fourth column follow [Blaschke's seven graphs](https://github.com/chrisblaschke/causal-latent-hyperedges/blob/3b6526044958ab91d786fd90dc9aba69a610e5c4/paper/causal-latent-hyperedges.tex#L165-L184).

| Class | Parents of E among visible nodes | Extra sources | Graph | Sufficient number of pairs |
|---:|---|---|---|---:|
| 1 | X | XE | | 1 |
| 8 | A | XAE | | 27 |
| 9 | A | XE | | 1 |
| 11 | A | XA, XE | | 27 |
| 13 | A | XE, AE | | 1 |
| 16 | A | XA, XE, AE | | 27 |
| 31 | X, A | XA | $G_a$ | 27 |
| 32 | X, A | XE | $G_c$ | 1 |
| 33 | X, A | XAE | $G_g$ | 27 |
| 34 | X, A | XA, XE | $G_e$ | 27 |
| 35 | X, A | XA, AE | $G_b$ | 27 |
| 36 | X, A | XE, AE | $G_d$ | 1 |
| 37 | X, A | XA, XE, AE | $G_f$ | 27 |

Class 1 allows a second placement with A and E exchanged. It is counted once with the shorter proof. The information proof covers all 13 classes. Five admit the shorter argument, leaving eight additional direct matches. Applying these direct proofs to the 37 baseline classes leaves **24** before any further propagation. This means 368 of 392 retained classes and 856 of 880 retained structures have a proof by either route. All seven of Blaschke's examples are covered. The numbers in this table keep their original meaning even after a class is resolved.

| Evidence counted | Classes with a gap | Classes left |
|---|---:|---:|
| Automated search before the cardinality certificate, district filter fixed | 350 | 42 |
| Automated search with cardinality | 355 | 37 |
| Also apply the one-pair reference certificate | 360 | 32 |
| Also apply information bounds where still needed | 368 | 24 |

No minimal size or completeness is claimed. A class outside these matches could admit a different witness. The 24 baseline numbers left by this comparison are 2–7, 10, 12, 14, 15, 17 and 18–30.

## Reproduce the mapping

With the [repository dependencies](../../README.md#installation) installed, run from the repository root.

```sh
poetry run python manuscript/information-bounded-prediction/check_census.py
```

The script runs the existing search with the five-visible intermediate limit and the cache disabled. It uses the resulting 37 open classes, tries all 24 permutations for each graph and prints each matching key and role assignment. Compare the resulting graph descriptions and ordering with the [baseline in this repository](../district_census.md#open-classes-with-both-historical-numbers). The script also checks that the existing cardinality matcher gives no direct placement on the 13 graphs. It checks a graph pattern. It cannot validate the proof or certify completeness of the search.
