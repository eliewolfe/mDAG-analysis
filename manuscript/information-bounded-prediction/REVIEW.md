# Verification checklist for generalized Fritz prediction

[Independent review of the 40-pair argument](https://github.com/eliewolfe/mDAG-analysis/pull/29#pullrequestreview-6499128698) · [Main proof](README.md) · [Illustrated guide](generalized-fritz-prediction.pdf)

The original review addressed commit `0ea8780`. It found no blocking issue. The questions below retain that scope. The guide also gives a [subsequent 27-pair calculation](extensions.md#counting-errors-at-27-pairs). To check this refinement, fix any table under the product law, count strings at each Hamming distance, multiply by the density cap of 25 and bound the expected shortfall below nine. The checker independently fills the allowed masses from the smallest distance upward. The external verdict covers the common coupling and the reviewed 40-pair theorem. The 27-pair calculation came later.

**Main question.** Does the [specified quantum distribution](README.md#the-quantum-direction) exclude every classical realization on the four-vertex graph drawn in the [main note](README.md)? A counterexample on this graph would outweigh any numerical or census check.

Start by deriving what a classical model can do from the graph and the experimental probabilities. Try to falsify the claim before reading the proposed classical proof. The decisive test is the graph with one source shared by all of X, A and E. The selector can read the whole of F. The classical laboratories can use a single strategy for all 40 positions and arbitrarily correlated errors.

## Priority 1. Check the core proof

Please return a separate verdict for each item. Use the numbered steps in the [classical direction](README.md#the-classical-direction) to locate any disputed inference.

1. **Graph and quantum law.** Reconstruct the allowed source blocks and private coins from the arrows and source incidences. Derive the parity law from the state and measurements. Verify the branch probabilities at fixed full reports, including the output string B. Check that there is just one choice of X for the entire experiment.
2. **Selection and the reference branch.** Can a stochastic mechanism hide extra information from the conditional law of X given F? Check the passage to fixed upstream variables and the almost-sure majority argument. Try to build a model in which the label still varies with U at fixed L.
3. **Joint table.** Derive both required marginals from first principles. Is it legitimate to keep the same Y and B while redrawing W conditional on different branches? Which independences are structural, and which are choices in an auxiliary coupling? Look for a missing normalization or an unsupported independence.
4. **Information bound.** Write the two measures on the same sample space. Check absolute continuity, the likelihood ratio, independence under the comparison law and the product divergence identity. In particular, determine whether the cost is paid twice per block or twice per coordinate.
5. **Contradiction.** Derive the bit error bound under arbitrary dependence. Check the conditional entropy proof and the [Hamming-distance calculation](extensions.md#an-independent-check-of-the-last-step) independently, including the direction of Jensen's inequality and the exact integer comparison. These two calculations share the same coupling, so agreement cannot settle item 3.

## Priority 2. Test scope separately

* **Boundary cases.** Check the [one-pair simulation](README.md#why-one-pair-is-inconclusive) and both [failure examples](extensions.md#two-ways-the-majority-inference-can-fail). Can the assumptions be weakened without losing the proof?
* **Generalization.** Evaluate the [arbitrary reference probability and several active settings](extensions.md#a-selection-lemma-for-several-active-settings) independently of the majority case. Check the list size at fixed L and the mutual information chain rule. Separate a problem in this stronger statement from a problem in the main example.
* **Attribution.** Compare the arguments to Blaschke's [decoder inequalities](https://github.com/chrisblaschke/causal-latent-hyperedges/blob/3b6526044958ab91d786fd90dc9aba69a610e5c4/paper/causal-latent-hyperedges.tex#L599-L634) and [information revealed by selection](https://github.com/chrisblaschke/causal-latent-hyperedges/blob/3b6526044958ab91d786fd90dc9aba69a610e5c4/paper/causal-latent-hyperedges.tex#L771-L821). Flag any overstatement about novelty or the range of switches recovered.
* **Application to other graphs.** Audit the [graph restrictions](census.md) in each direction. Independently identify the affected graphs from the original [open table](../district_census.md#open-classes-with-both-historical-numbers). Check the shorter argument when the selector and response share no source. Explain any discrepancies in role assignments or counts.

## Reproduction and requested report

From the repository root, the first check requires only Python 3.10 or later. The second uses the project environment and rebuilds the baseline without adding new seeds.

```sh
python manuscript/information-bounded-prediction/check_witness.py
poetry run python manuscript/information-bounded-prediction/check_census.py
```

Please identify the reviewed commit. Lead with any blocking issue and the earliest affected equation or inference. For each item give a verdict of **valid**, **invalid**, or **unresolved**, and a short justification. Where possible include a concrete countermodel or a minimal correction. State which claims survive any flaw and distinguish mathematical derivations from checks you ran. Include the verdict on the 40-pair example even if the optional extensions remain unresolved.

The scripts check finite calculations and graph placements. The general classical impossibility argument is mathematical. These additional proofs are outside the automated search.
