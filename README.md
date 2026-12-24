# mDAG-analysis

The [illustrated guide to generalized Fritz prediction](manuscript/information-bounded-prediction/generalized-fritz-prediction.pdf) presents three sufficient certificates. It compares a bound on the cardinality of a message, a fixed response at a reference setting, and an information bound on a joint table of responses. See also the [proof and examples](manuscript/information-bounded-prediction/README.md).

For an illustrated introduction to proving quantum–classical gaps, see [Piggyback rules for quantum–classical gaps](manuscript/piggyback%20rules/piggyback_rules.pdf). The [short note on cardinality-aware Fritz prediction](manuscript/cardinality-aware-fritz/cardinality-aware-fritz.pdf) compares the extended KPC graph, the original graph and Bell with a copy. A single node reports $B,Y$ and predicts the separate setting $Y$. The three panels show which deletion uses the binary bound on $A$. See the [full census and proofs](manuscript/piggybacks.md) and the [remaining open classes](manuscript/open_classes.md).

## Maintained branches

The repository maintains [`main`](https://github.com/eliewolfe/mDAG-analysis/tree/main) and [`reversed-piggybacks`](https://github.com/eliewolfe/mDAG-analysis/tree/reversed-piggybacks) as separate development branches. See [the branch guide](BRANCHES.md) for their search modes, HLP rules, results, and maintenance policy.

## Installation

Clone with `git clone --recurse-submodules https://github.com/eliewolfe/mDAG-analysis.git`, or run
`git submodule update --init --recursive` in an existing checkout. Run `poetry install` with Poetry 2.2 or newer
at the repository root. The lockfile installs the pinned `external/classical-supports` checkout as a local
dependency. Run scripts and tests with `poetry run python` and `poetry run pytest`.

Graph methods such as `mDAG.support_testing_instance` retain their indexed NumPy interface. For direct use,
import `SupportTester`, `SupportTesting`, `SmartSupportTesting`, `CumulativeSupportTesting`, `one_off` and the
separation filters from `support_backend`. This replaces the former `supports` and `supports_beyond_esep`
modules. Ordinary decisions use the district solver. Model-returning calls and custom causal symmetries keep
their explicit indexed response-table clauses. The standalone package also exposes replayable certificates
through `classical_supports.decide` and `classical_supports.verify_decision`. Run
`poetry run python example_of_testing_supports.py triangle` for the named model and core example, or select
`separation` to run the d-separation and e-separation examples.

The support regression suite compares verdicts, catalogue IDs and ordering, filters, mixed cardinalities, and
partial supports against a frozen snapshot. Set `MDAG_SUPPORTS_REFERENCE` to a checkout of upstream revision
`361c9f900542a40f33d78ec4175ab203c6059b5b` to regenerate that snapshot in a separate interpreter and compare
it in the same run. CI runs both checks on Python 3.12.

Two optional dependencies are available.

* `numba` (optional group `jit`, `poetry install --with jit`) compiles the kernels of `semigraphoid.py`: the
  semigraphoid closure used for Fritz certificates based on conditional independence (manuscript Section 7) and the
  Bayes-ball enumerator of d-separations and e-separations on bitmasks that `mDAG` uses for its conditional-
  independence and e-separation sets, its equivalence-class keys and the metagraph edge tests. Without it the same
  code runs on numpy, about ten times slower, still well ahead of the LP.
* `mosek` (optional group `lp`, `poetry install --with lp`; a licence file is needed) enables the entropic LP
  (manuscript Appendix B) as an alternative engine: `python "Special Applications/proving_QC_Gaps.py" --engine lp`, or `--engine both` to
  compare the two engines on each candidate for a conditional independence certificate.

## Four-node census

The automated [district-irreducible census](manuscript/district_census.md) has **355 of 392 classes with a gap** (843 of 880 structures). The 37 classes left by the search each contain one retained structure. Counts use the fundamental members of each class. All members remain available to the search. Reconstructing the original catalogue from these certified factors gives **389 of 426 classes** (959 of 996 structures).

[Direct proofs using reference settings and information bounds](manuscript/information-bounded-prediction/census.md) cover 13 more classes. Counting these alongside the automated results gives **368 of 392 district-irreducible classes** with a gap and **24 left** before further propagation. The scripts still report the automated results.

The underlying forward search proves a quantum–classical gap for **385 of 426 candidate classes** (951 of 996 structures up to relabelling). The remaining 41 classes contain 45 structures. Five classes covering 16 structures are resolved by combining perfect prediction with a bound on the number of values a visible node can report. The Bell and Instrumental witnesses each suffice for those five classes.

Run the four-node census with `python "Special Applications/proving_QC_Gaps.py"`. The default search allows
one Fritz step to grow a structure to six nodes. Its first run also builds a five-node screening table, which
later runs reuse. Pass `--no-cache` to recompute the search or `--depth-one` to run only the eleven-stage cascade.
Use `--all-structures` to print the full proof search, including the stage breakdown. The same option restores the unfiltered numbering in `open_classes_analysis.py`. Use `--no-cardinality` independently to omit PR #27, or both options together for the earlier 380-class result.

A seed is a graph with a known gap. [The seed catalogue](known_QC_gaps.py) records graphs in `SEEDS` and particular experiments in `SEED_WITNESSES`. For example, `SEED_WITNESSES['QG_Bell_Edge_Edge'].size('D')` returns `2` for the CHSH experiment. The [cardinality-aware rule](cardinality_fritz.py) checks the bound on the complete report at $A$ (stored role `D`), one of the parents of $Y$. The ordinary rules can use a seed even when no witness bounds are recorded.

Node stitching can identify a free setting (a visible node with no parents or shared sources)
with any distinct visible node outside its directed descendants, including a node that already has children.
The census searches over quantum observational equivalence classes. `metagraph_advanced.QuantumMetagraph`
builds the metagraph whose edges are quantum-valid (structural dominance, face splitting for the families of facets
whose parts $C_i$ no other facet touches, and the HLP edge rule in its pre-measurement form). For an HLP edge
$a\to b$, the quantum rule applies if $a$ has one facet and all its other members see every visible parent of $a$,
or if every member of $a$'s facets except $a$ and $b$ is premeasurable.
`ClassicalMetagraph.from_quantum` uses the unrestricted HLP edges and strong
face splitting for the classical classes (both fail for quantum models; the statements, proofs and counterexamples
are in `manuscript/observational classification/observational_classification.pdf`), and `equivalence_classes.ClassIndex` keys every structure by its class. The nodes
of the metagraph are enumerated by orbits from permutation tables (`canonical_forms.py`: canonical ids on demand,
no dictionary over the labelled mDAGs) and held as scipy sparse matrices; both five-node metagraphs (1,718,596
unlabelled mDAGs, 490,800 classical and 595,871 quantum classes) build in about five minutes within 3.5 GB. Tests:
`pytest` (fast suite) and `pytest -m slow` (the census pins).

Full metagraph enumeration supports up to five visible nodes with the current 64-bit permutation tables. Larger
requests fail before generating directed structures or hypergraph families. The standalone `CanonicalForms` API
still accepts explicitly supplied larger-node families when their encodings fit its bit limits.

Hypergraph permutation integers are shared across equal numeric parts, in the original permutation order, and
remain cached on each object. Shared entries have no automatic eviction, so related searches retain their reuse.
After a completed batch, when its derived results are no longer useful, `quantum_mDAG.clear_search_caches()` releases
the canonical-ID, piggyback-child, LP and semigraphoid-model caches and closes cached solver tasks. Its keyword
switches allow retaining selected groups; for example, `canonical_ids=False, piggyback_children=False` keeps both
of those caches. Call it only between searches, with no LP task in use. It preserves recorded proofs and shared
hypergraph permutations. Clear those separately with `hypergraphs.clear_permutation_cache()` only when future
work will not reuse the same parts. Neither cleanup is invoked automatically by a search or report operation.

Compare the shared permutation results with the previous implementation using
`python benchmarks/benchmark_permutation_cache.py --census --repeat 3`; omit `--census` for only the part-level
benchmarks. The full comparison includes both fresh and related repeated searches and verifies their proofs.
