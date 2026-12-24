# Fritz piggybacks as cut inflations: equivalence for source-only networks, and directed obstructions

*Research note — 24 December 2026.*

This note compares the sibling-prediction/d-separation piggyback (Fritz II in [fritz.tex](fritz.tex), Section "Fritz II. Sibling prediction by d-separation") with a non-fan-out cut-inflation argument. The question is whether a single central injectable set, together with smaller injectable sets encoding perfect predictions, determines a distribution on an inflation whose projected graph is observationally equivalent to the desired reduced graph.

**Conclusion.** This construction works generally for source-only networks, on the classical compatibility side of the piggyback. For general mDAGs with directed visible edges, d-separation alone does not guarantee that the necessary copies can be wired. Below are explicit obstructions to this particular inflation/projection construction, including a Fritz step that reaches Bell. They do **not** prove that no more elaborate non-fan-out inflation argument could reproduce the Fritz step.

## 1. The triangle motivating example

Let the triangle laboratories report

$$
A=(x,a),\qquad B=(y,b),\qquad C=(\hat x,\hat y),
\qquad \hat x=x,\quad \hat y=y\quad\text{a.s.}
$$

The last two equalities are perfect predictions. Cut the triangle open at $C$ to form a path, using independent copies of the unused sources at its endpoints. Only the shared source of $A,B$ connects the middle laboratories.

```mermaid
flowchart LR
    L["C_L: retain x-hat"] ---|AC source| A["A = (x,a)"]
    A ---|AB source| B["B = (y,b)"]
    B ---|BC source| R["C_R: retain y-hat"]
```

The diagram suppresses the independent private source copies at the two endpoints. Each full $C$ copy has the same kinds of inputs as the original $C$, but no source copy supplies both $C$ copies. Thus this is a non-fan-out inflation.

The middle pair $`\{A,B\}`$ is injectable, as are $`\{C_L,A\}`$ and $`\{B,C_R\}`$. The latter two injectable marginals enforce $\hat x_L=x$ and $\hat y_R=y$ almost surely. Consequently,

```math
p_{\mathrm{inf}}(x,a,y,b,\hat x_L,\hat y_R)
=
p(x,a,y,b)\,\mathbf{1}_{\hat x_L=x}\,\mathbf{1}_{\hat y_R=y}.
```

This is exactly the original triangle distribution on the relevant fields, after identifying the two retained $C$ fields with $x,y$ and marginalizing the other fields.

The endpoints of the path function as Bell settings: they are independent of each other and of the middle source. A classical model of the path therefore gives a Bell-local conditional distribution of $a,b$ given $x,y$ (for settings of positive probability). A Bell violation in the constructed triangle experiment contradicts such a model.

## 2. A general construction for source-only networks

Work at the stage of the Fritz rule after any preliminary node splitting: all visible vertices are distinct types in the graph being inflated. Assume independent latent sources feeding visible laboratories and **no visible-to-visible arrows**. The sources may have arbitrary hyperedge sizes. Use the same definitions as the manuscript:

- $\mathbf X$ is the tuple of predictor vertices; $S_i$ are one or more predicted vertices, disjoint from the predictors.
- $S_i=f_i(\mathbf X)$ almost surely (or use a designated subtuple $\mathbf X_i$ for each $i$).
- $K_i$ consists of the parents of $S_i$ that are also parents of at least one of its predictors.
- $D_i$ consists of the remaining parents, including private noise.

For the Fritz reduction, retain the sources in $K_i$ at $S_i$ and remove the connections from $D_i$ to $S_i$. In the hybrid quantum graph, retained inputs to a restricted laboratory are classical registers; the following argument concerns **classical compatibility**, which is the direction needed to transfer a quantum–classical gap.

**Proposition.** Any classical model of a source-only target distribution satisfying these perfect predictions yields a classical model of the corresponding Fritz-restricted graph with the same visible distribution. Moreover, this implication can be exhibited by a non-fan-out inflation with a central injectable set and peripheral prediction sets.

**Construction and proof.**

1. Let $V_0$ be all the nonpredicted visible vertices, including every predictor. Make $V_0$ an injectable central set using one common copy of the original sources incident on it.
2. For each predicted vertex $S_i$, attach a copy $`S_i^*`$ that takes the original central source copy for each source in $K_i$, and a fresh independent source copy for each source in $D_i$. Each such fresh copy feeds only $`S_i^*`$ in the inflation; use distinct fresh copies for distinct discarded incidences.
3. The set $`\{S_i^*\}\cup\mathbf X_i`$ is injectable: every source shared between $S_i$ and any predictor has the matching central copy, while none of the discarded sources is incident on a predictor in $\mathbf X_i$. There is no directed visible ancestry to match. There is no inflationary fan-out: the central set and peripheral copies together have at most one visible vertex of each type.
4. A classical model of the target can be lifted to these independent source copies using the original response kernels. Injectability fixes its central marginal to the original $p(v_0)$, and fixes $`S_i^*=f_i(\mathbf X_i)`$ almost surely for every $i$. Hence the entire visible distribution is fixed:

```math
p_{\mathrm{inf}}(v_0,s_1^*,\ldots,s_m^*)
=p(v_0)\prod_{i=1}^m
\mathbf{1}_{s_i^*=f_i(\mathbf x_i)}
=p(v_0,s_1,\ldots,s_m).
```

5. The independent fresh sources are private randomness at their respective predicted vertices and can be absorbed into their response kernels. The resulting classical graph is exactly the ordinary Fritz-restricted graph $G_1$ (with the predictors still present). Apply the manuscript's predictor-marginalization step to reach the familiar graph.

Thus the triangle example is not a coincidence: for source-only hypergraphs the classical part of Fritz II is a cut-inflation argument. The ordinary quantum witness construction and predictor-marginalization argument still supply the other direction needed for gap transfer.

Two qualifications:

- The proposition is about the graph at the point where the Fritz restriction is applied. If several predicted fields were first split from one physical laboratory, non-fan-out relative to the **original unsplit** laboratory types is a separate question. In the triangle cut in Section 1 the two copies really do use disjoint source copies, so that stronger claim holds directly.
- Classical graph equivalence here does not assert quantum observational equivalence of an arbitrary inflated quantum graph to the hybrid restricted graph. In particular, a peripheral vertex receiving several quantum systems is not automatically equivalent to a vertex receiving only classical registers.

## 3. Directed obstruction: a dropped parent is an ancestor of a retained parent

Take four visible vertices $D,K,S,X$, with $X$ a childless predictor of $S$, and an independent latent source $L$ shared by $X,S$. Omit private noise vertices from the drawings.

```mermaid
flowchart TD
    D["D: discarded parent"] --> K["K: retained parent"]
    D --> S["S: predicted"]
    K --> S
    K --> X["X: predictor"]
    L(("L")) --> S
    L --> X
    linkStyle 1 stroke:#d62728,stroke-width:3px
```

Red marks the edge to be removed. Here

```math
K_S=\{K,L\},\qquad D_S=\{D,N_S\},\qquad
X\perp_d D_S\mid K_S,
```

where $N_S$ is the private seed of $S$. The shared source $L$ also meets the Fritz seed-sharing requirement.

Assume the engineered perfect prediction $S=f(X)$. In an arbitrary deterministic classical realization, $S$ is a function of $(K,L,D,N_S)$ and also of $X$. Conditioned on $(K,L)$, the two arguments $(D,N_S)$ and $X$ are independent. Their functions agree almost surely, so the common value must be deterministic given $(K,L)$. This gives a response kernel for $S$ using only $K,L$, and the red edge can be deleted, without changing the visible distribution.

```mermaid
flowchart TD
    D["D"] --> K["K"]
    K --> S["S"]
    K --> X["X"]
    L(("L")) --> S
    L --> X
```

Now attempt to reproduce this by keeping a central injectable set $`\{D,K,X\}`$ and attaching $`S^*`$ with a fresh copy $`D^*`$ of the unwanted input, while preserving the central $K,L$.

```mermaid
flowchart TD
    subgraph core["Central injectable set and its ancestors"]
        D["D"] --> K["K"]
        K --> X["X"]
        L(("L")) --> X
    end
    Dstar["D* (fresh copy)"] --> Sstar["S*"]
    K --> Sstar
    L --> Sstar
    linkStyle 3 stroke:#d62728,stroke-width:3px
```

This is **not a valid injectable extension**. In the ancestral subgraph of $`\{S,X\}`$, $D$ occurs once: it is both a parent of $S$ and an ancestor of $K$. In the attempted ancestral subgraph of $`\{S^*,X\}`$, both $D$ and $`D^*`$ occur, projecting to the same original vertex. The two ancestral subgraphs are not isomorphic. Indeed the singleton $`\{S^*\}`$ is already noninjectable in that diagram.

To restore injectability with the central $K$, the incoming $D$ at $`S^*`$ must be the original ancestor $D$, not a fresh copy. But that restores the arrow we wanted to cut.

This is a counterexample to the direct construction of Section 2 with directed edges. It is not a claim that this small graph admits no other proof: for example, here $X$ itself has only the retained inputs and can sometimes be used as a proxy for $S$.

The distinction is structural: d-separation permits dependence between a discarded parent and a predictor **through a conditioned retained ancestor**, whereas injectability must identify even those ancestral paths blocked by the conditioning.

## 4. A non-fan-out-specific obstruction in both orientations

There is also a useful symmetric example where the retained inputs are latent roots. Take independent latent sources $R,L,U,V$ with recipients

```math
R:\{D,S,X\},\quad L:\{E,S,X\},\quad
U:\{D,Z\},\quad V:\{E,W\},
```

and visible arrows $D\to S$, $E\to X$. Let $X$ predict $S$ perfectly.

```mermaid
flowchart TD
    R(("R")) --> D["D"]
    R --> S["S: predicted"]
    R --> X["X: predictor"]
    L(("L")) --> E["E"]
    L --> S
    L --> X
    U(("U")) --> D
    U --> Z["Z"]
    V(("V")) --> E
    V --> W["W"]
    D --> S
    E --> X
    linkStyle 10 stroke:#d62728,stroke-width:3px
```

Fritz II applies: $`K_S=\{R,L\}`$ and $`X\perp_d\{D,N_S\}\mid R,L`$. After deleting $D\to S$ and removing the childless predictor $X$, the reduced graph implies $S\perp Z$ and $S\perp W$.

- If the central injectable set contains $D,E,Z,W,X$, any peripheral $`S^*`$ injectable with $X$ must use the same $R,L$ copies as $X$. Its $D$ parent must also receive that same $R$ copy (ancestral injectability of the prediction pair). Giving that $R$ copy to a new $`D^*`$ alongside the central $D$ would be inflationary fan-out. Hence $`D^*=D`$ and the unwanted path $`Z\leftarrow U\to D\to S^*`$ persists. The inflated graph alone permits $Z$ and $`S^*`$ to be correlated.
- Reversing the prediction equality in the natural proxy construction does not fix matters: if the central set contains $D,E,Z,W,S$, an injectable $`X^*`$ must share $L$ with $S$ and its ancestor $E$. Non-fan-out forces that ancestor to be the central $E$. Using the field $`f(X^*)`$ as the new setting leaves the path $`W\leftarrow V\to E\to X^*`$. The graph alone permits this field and $W$ to be correlated.

For the second assertion take the prediction to be equality of a field of $X$ with $S$; in isolation that field may carry the value of $E$. Both incompatibilities are with equality of the **unconstrained classical graph models**, not with a particular distribution after imposing the perfect-prediction constraints. Those additional constraints may force the unwanted correlations to vanish, exactly as the Fritz argument does.

Moreover, for this example an injectable prediction pair must share both $R$ and $L$, and non-fan-out allows each such source copy at most one recipient of type $S$ and one of type $X$. Thus chains of such prediction pairs cannot simply move the equality to unrelated copies.

## 5. An obstruction in a genuine Bell piggyback

The following directed graph makes the issue relevant to a gap transfer, not just a redundant edge in an otherwise uninteresting DAG. Let $R$ be a root setting, $D,T$ be outcomes, and $S$ be a second setting. A quantum source $Q$ feeds $D,T$, and an independent classical source $L$ feeds $S,X$, where $X$ is a childless predictor of $S$.

```mermaid
flowchart TD
    R["R: Bell setting"] --> D["D: outcome"]
    Q(("Q: quantum")) --> D
    Q --> T["T: outcome"]
    D --> S["S: predicted setting"]
    S --> T
    L(("L: classical")) --> S
    L --> X["X: predictor"]
    linkStyle 3 stroke:#d62728,stroke-width:3px
```

Again $`K_S=\{L\}`$, $`D_S=\{D,N_S\}`$, and $X\perp_d D_S\mid L$. A quantum witness is obtained by ignoring $D\to S$, sampling independent settings $R,S$, perfectly copying $S$ at $X$ using $L$, and performing a Bell experiment at $D,T$ using $Q$.

The classical Fritz II argument lets us remove $D\to S$ while preserving that witness. Marginalizing $X$ makes $L$ private to $S$. The familiar graph is Bell:

```mermaid
flowchart TD
    R["R: setting"] --> D["D: outcome"]
    S["S: setting"] --> T["T: outcome"]
    Q(("Q: quantum")) --> D
    Q --> T
```

However, any central injectable set containing both unpredictable Bell outcomes $D,T$ must preserve their **entire ancestral structure**, including the directed path $D\to S\to T$. We cannot cut the arrow $D\to S$ while maintaining this injectability. Attaching a peripheral setting copy and projecting out the old setting does not remove that causal path: the old $S$ is still an ancestor of $T$.

The projected inflation graph therefore allows distributions forbidden by Bell, for example a fair root $R$ copied through $D,S,T$ with the representative second setting fixed. In a genuine Bell graph $R$ is independent of $T$ marginally. This is a graph-level obstruction even though the constructed witness, with its perfect-prediction constraints, does not exhibit such signalling.

Thus even a Fritz II step reaching a known gap graph need not admit the uncomplicated "central injectable set + peripheral prediction sets + marginalization = observationally equivalent graph" proof.

## 6. Remaining question

The counterexamples distinguish two notions:

1. **Direct cut-inflation reformulation:** one identifies the desired law from injectable marginals and perfect prediction, then obtains the reduced graph simply by projection, relabeling and absorbing private sources. This is valid in Section 2 but is not valid in general.
2. **Arbitrary non-fan-out inflation proof:** one might use other inflations, additional engineered prediction relations, or derive conditional independences or perform equality-justified rewiring within an inflated model. The examples here do not rule that out.

A promising next step is to characterize when the relevant ancestral subgraphs admit consistent copy assignments after the requested input cut, with non-fan-out enforced at every latent copy. Such an ancestral-separability condition would explain precisely which directed Fritz steps admit the direct proof. It would also make clear whether a conditional-resampling analogue of inflation, rather than independent source copying alone, is needed to recover the general d-separation theorem.
