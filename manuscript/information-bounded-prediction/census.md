# Which open graphs would the proof cover?

We use the [37 district-irreducible open classes after PR #28](../district_census.md#open-classes-with-both-historical-numbers). These are classes of graphs identified by rules that preserve both classical and quantum observable distributions. Here each open class has a single retained graph up to relabelling. Each shared source in this catalogue may distribute quantum systems. The comparisons below use only **direct placements** of the four roles. The proposed result remains outside the proof search.

## Graph family

Try every assignment of the four visible nodes to $(F,X,A,E).$ In the table below, a group such as XAE is one independent source reaching exactly those three sites. A comma separates independent sources.

* Require the visible arrows $F\to X$ and $X\to A.$ The only other arrows are a nonempty subset of $X\to E$ and $A\to E.$ This describes the family tested here.
* Require separate sources FA and FE. Allow any further sources confined to XAE. In particular no source can reach F and X together, or reach F and both receivers.
* For the shorter proof also require that no source reaches both X and A.

**The quantum direction.** Use the experiment in the [main proof](README.md#the-quantum-direction). The FA source supplies entangled pairs and the FE source supplies the classical label. At X, use private randomness. At A, read X. At E, report the label from FE regardless of the incoming arrows. This construction uses no other source. It still works if either arrow into E is absent.

**The classical direction.** Combine all remaining sources and downstream private coins into W. Grant X, A and E access to the whole block. This can only enlarge the available set of classical explanations. Any missing input in the main response functions can be ignored. The [information argument](README.md#the-classical-direction) excludes the chosen distribution even with all these inputs. No monotonicity of a gap under arbitrary edge deletion or addition is needed.

## When one pair suffices

If X and A share no source, split the downstream randomness into independent blocks V and R. Put every source reaching X and its private randomness in V. Put the remaining downstream randomness in R. The four blocks U, L, V and R are independent. The responses are then of the form

```math
F=\phi(U,L),\qquad X=g(F,V),\qquad A=d(X,U,R),\qquad E=e(X,A,L,V,R).
```

The reference trial fixes $Y=\psi(L)$ by the same majority argument. At fixed $u,\ell,r$ the chance of any branch is $p_x$ because only V decides it once F is known. Conditioning on the branch leaves the joint distribution of U, L and R unchanged. The table $T=(d(0,U,R),d(1,U,R))$ therefore has both required marginals with F and is independent of Y.

With one pair, the two parity tests would give a guess $A_0\oplus A_1$ for the fair bit Y with error at most $1-1/\sqrt 2\lt1/2.$ An independent table can only guess with error $1/2.$ Thus the direct reference argument alone excludes this law. When X and A share a source this step can fail, as the [one-pair simulation](README.md#why-one-pair-is-inconclusive) demonstrates.

## Direct matches

The node order in the existing catalogue is $(0,1,2,3)=(F,X,A,E)$ in the displayed placements. Each row includes the required arrows and sources FA and FE. The names in the fourth column follow [Blaschke's seven graphs](https://github.com/chrisblaschke/causal-latent-hyperedges/blob/3b6526044958ab91d786fd90dc9aba69a610e5c4/paper/causal-latent-hyperedges.tex#L165-L184).

| Class | Parents of E among visible nodes | Extra sources | Graph | Sufficient number of pairs |
|---:|---|---|---|---:|
| 1 | X | XE | | 1 |
| 8 | A | XAE | | 40 |
| 9 | A | XE | | 1 |
| 11 | A | XA, XE | | 40 |
| 13 | A | XE, AE | | 1 |
| 16 | A | XA, XE, AE | | 40 |
| 31 | X, A | XA | $G_a$ | 40 |
| 32 | X, A | XE | $G_c$ | 1 |
| 33 | X, A | XAE | $G_g$ | 40 |
| 34 | X, A | XA, XE | $G_e$ | 40 |
| 35 | X, A | XA, AE | $G_b$ | 40 |
| 36 | X, A | XE, AE | $G_d$ | 1 |
| 37 | X, A | XA, XE, AE | $G_f$ | 40 |

Class 1 allows a second placement with A and E exchanged. It is counted once with the shorter proof. The information proof covers all 13 classes. Five admit the shorter argument, leaving eight additional direct matches. If accepted, these proofs would reduce the open list from 37 to 24 before any further search. The calculation does not establish necessity of any witness size.

## Reproduce the mapping

With the [repository dependencies](../../README.md#installation) installed, run from the repository root.

```sh
poetry run python manuscript/information-bounded-prediction/check_census.py
```

The script runs the existing search with the five-visible intermediate limit and the cache disabled. It uses the resulting 37 open classes, tries all 24 permutations for each graph and prints each matching key and role assignment. Compare the resulting graph descriptions and ordering with the [baseline in this repository](../district_census.md#open-classes-with-both-historical-numbers). The script checks a graph pattern. It cannot validate the proof or certify completeness of the search.
