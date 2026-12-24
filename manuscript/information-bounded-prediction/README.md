# Generalized Fritz prediction

[**Read the illustrated guide**](generalized-fritz-prediction.pdf) · [Graph placements and counts](census.md) · [Extensions and finite examples](extensions.md) · [Verification checklist](REVIEW.md)

In a Fritz experiment one report predicts another perfectly. Can the extra communication or shared randomness on the target graph explain that agreement classically? We give **three sufficient certificates** for ruling out a classical explanation of a specified quantum experiment. Each needs both a quantum construction on the target and a classical argument. A gap on a related graph alone need not transfer.

| Certificate | What to check | What follows in the example |
|---|---|---|
| [Cardinality](../cardinality-aware-fritz/cardinality-aware-fritz.pdf) | At most two values for the **whole** message $A,$ exact prediction and $Y\perp(X,A)$ under the source assumptions of the [binary proposition](../piggyback%20rules/cardinality.tex) | A new classical representation with an independent setting. Two active settings suffice on the extended Khanna–Pusey–Colbeck graph. |
| [Reference settings](census.md#when-one-pair-suffices) | Freeze the message on a reference branch. Prove overlap of decoder inputs and check that selecting an active branch preserves the response sources. | An independent response table. One pair suffices on Blaschke's $G_d.$ |
| [Information bounds](#the-classical-direction) | Control how much dependence selection can create in a **joint** table of responses. | Even on $G_g,$ with a source shared by the selector and responder, one choice for a long block leaks at most $\log_2 25$ bits. |

## Information-bounded prediction

This note proves a quantum–classical gap on graph $G_g$ of [Chris Blaschke's manuscript](https://github.com/chrisblaschke/causal-latent-hyperedges/blob/3b6526044958ab91d786fd90dc9aba69a610e5c4/paper/causal-latent-hyperedges.tex#L165-L184). It is class **33** in the [district census](../district_census.md#open-classes-with-both-historical-numbers). The two newer certificates cover 13 classes directly, in addition to the results of the automated search. The search itself is unchanged.

The challenge is selection. A selector can read an upstream report and share hidden randomness with a receiver. Even when the selector looks independent of the report, the receiver can learn something about it from the chosen branch. We give an explicit [one-pair simulation](#why-one-pair-is-inconclusive) below. The experiment uses **one selector for 40 entangled pairs**. The cost of selection stays fixed while the amount of information required by the observed correlations grows.

The proof below keeps the 40 pairs of the [independently reviewed experiment](https://github.com/eliewolfe/mDAG-analysis/pull/29#pullrequestreview-6499128698). The same entropy inequality works with 37 pairs. A [direct count of errors](extensions.md#counting-errors-at-27-pairs) after review reduces this to **27** at the same probabilities. This is sufficient. The minimum is unknown.

## Claim and graph

A graph has a gap if some distribution of its finite visible reports is attainable with independent quantum sources and local measurements but admits no classical explanation using independent sources on the same graph. Visible arrows transmit the entire classical report. All source alphabets and private randomness in a classical explanation are unrestricted.

The four visible vertices, in order, are $F,X,A,E.$ The two fields of $F=(Y,B)$ form **one report**. There are three mutually independent sources. The diagram shows every arrow and every shared source.

```mermaid
flowchart LR
    U(("U")) --> F["F = (Y, B)"]
    U --> A["A"]
    L(("L")) --> F
    L --> E["E"]
    F --> X["X"]
    X --> A
    X --> E
    A --> E
    W(("W")) --> X
    W --> A
    W --> E
```

**Proposition.** The following 40-pair experiment has no classical explanation on this graph. Only the shared source on $FA$ needs to be quantum.

## The quantum direction

We construct the entire joint distribution on this graph. The proof uses this specific witness. An arbitrary nonclassical distribution on a smaller graph need not have the required properties.

Let $n=40.$ The source $L$ sends a uniform string $Y$ of $n$ bits to $F$ and $E.$ Vertex $E$ outputs $Y$ on every trial. The source $U$ distributes $n$ independent copies of $|\Phi^+\rangle=(|00\rangle+|11\rangle)/\sqrt 2$ to $F,A.$ Vertex $X$ ignores its inputs and draws one value for the entire block. The source $W$ can be ignored.

| Selector value | Probability | Report at A |
|---|---:|---|
| Reference $\star$ | $3/5$ | The fixed string $0^n$ |
| Active 0 | $1/5$ | Measure Pauli $Z$ on every qubit |
| Active 1 | $1/5$ | Measure Pauli $X_{\rm P}$ on every qubit |

On every trial $F$ measures each qubit $i$ with the observable $(Z+(-1)^{Y_i}X_{\rm P})/\sqrt 2$ and reports $(Y,B).$ Both measurement sites encode eigenvalues $+1,-1$ as bits $0,1$ respectively. Write $p$ for the observed law and $p_x=p(X=x).$ The state has unit $ZZ$ and $X_{\rm P}X_{\rm P}$ correlations, zero cross correlations and unbiased local outcomes. Hence for each active $x$ and each bit $y,$

```math
\mathbb E[(-1)^{A_i+B_i}\mid X=x,Y_i=y]=(-1)^{xy}/\sqrt 2,\qquad
p(A_i\oplus B_i=xy\mid X=x,Y_i=y)=s=\frac{1+1/\sqrt 2}{2}.
```

Here $\oplus$ is addition modulo two. Each satisfying output pair has probability $s/2$ and each other pair has probability $(1-s)/2$ at those inputs. Across coordinates the quantum responses are independent given the inputs. In particular, $F$ has the same law on all three branches.

## The classical direction

Assume an explanation of this distribution. We will derive a joint law that two hypothetical responses must satisfy and give incompatible bounds on its mutual information with $Y.$ All logarithms are base two.

### 1. From observable branch rates to the hidden variables

Take deterministic responses by including private random seeds in the independent sources. For instance put the coins of $F$ in $U$ and the other coins in $W,$ letting $A$ see the coin of $F$ and letting $X,A,E$ see one another's coins. This only enlarges the classical model. Every original strategy therefore has the form

```math
F=(Y,B)=\phi(U,L),\qquad X=g(F,W),\qquad
A=d(X,U,W),\qquad E=e(X,A,L,W).
```

Crucially, the selector can access $U,L$ only through the **full** report $F.$ Put $S_x(f)=\lbrace w:g(f,w)=x\rbrace.$ Write $\mu_U,\mu_L,\mu_W$ for the independent source laws. For each supported $f,$

```math
\mu_W(S_x(f))=p(X=x\mid F=f)=p_x.
```

Indeed $W$ is independent of $F.$ At fixed $u,\ell$ the selector uses the same set $S_x(\phi(u,\ell)),$ and $W$ is still drawn from $\mu_W.$ Thus the branch rate is also $p_x$ at almost every such pair. In particular, selecting a branch preserves the joint law of $U,L.$ It can still correlate $W$ with that pair.

### 2. The reference branch identifies the label

This uses [Blaschke's singleton-row argument](https://github.com/chrisblaschke/causal-latent-hyperedges/blob/3b6526044958ab91d786fd90dc9aba69a610e5c4/paper/causal-latent-hyperedges.tex#L667-L675) for the field $Y$ of a larger report. Fix $\ell.$ For almost every $u,$ the set $S_\star(\phi(u,\ell))$ has mass $3/5.$ On that set the data force $A=0^n$ and the decoder must return the entire label $Y(u,\ell).$ Consequently

```math
\mu_W\{w:e(\star,0^n,\ell,w)=Y(u,\ell)\}\ \geq\ 3/5.
```

The same function of $w$ cannot take two distinct string values each on a strict majority. Hence $Y=\psi(L)$ almost surely, and $Y$ is independent of $U.$ This holds on active trials too, since $F$ never reads $W$ or $X.$ For general latent spaces apply Fubini first to fix almost every $\ell$ and then almost every $u.$ The finitely many possible labels make the majority choice measurable.

### 3. Construct a table with both required marginals

Keep one draw of $(U,L)$ from its original law and compute $F=\phi(U,L)$ once. Given this pair, draw $W_0,W_1$ independently with respective laws

```math
K_x(dw\mid f)=\frac{\mathbf 1_{S_x(f)}(w)}{p_x}\,\mu_W(dw),\qquad x=0,1.
```

Set $A_x=d(x,U,W_x)$ and $T=(A_0,A_1).$ Call this coupled law $P.$ These are mathematical draws from the hypothetical classical functions. No simultaneous quantum measurement is required. The two rows use the **same** $Y,B$ and the same upstream sources.

Step 1 normalizes each kernel. Let $\mu$ be the original product law of $U,L,W.$ For any event $C$ of the pair of visible reports, integrate out the other draw to obtain

```math
P((F,A_x)\in C)=\frac{1}{p_x}
\mathbb E_{\mu}\left[
\mathbf 1_{S_x(F)}(W)\,\mathbf 1_C(F,d(x,U,W))
\right].
```

Inside this expectation the first indicator selects precisely the original trials with $X=x.$ On those trials $d(x,U,W)=A.$ Consequently

```math
P((F,A_x)\in C)=\frac{p((F,A)\in C,X=x)}{p_x}
=p((F,A)\in C\mid X=x).
```

This identity uses both the observed rates and the graph. No independence between the two responses is inferred from the data.

### 4. The table can carry at most 4.644 bits

Compare $P$ on $(U,L,W_0,W_1)$ to $R=\mu_U\otimes\mu_L\otimes\mu_W\otimes\mu_W.$ Use the same deterministic maps for the derived variables under both laws. Multiplying [Blaschke's one-branch density bound](https://github.com/chrisblaschke/causal-latent-hyperedges/blob/3b6526044958ab91d786fd90dc9aba69a610e5c4/paper/causal-latent-hyperedges.tex#L800-L811) on our conditionally independent draws gives the exact likelihood ratio

```math
\frac{dP}{dR}
 =\frac{\mathbf 1_{S_0(F)}(W_0)\mathbf 1_{S_1(F)}(W_1)}{p_0p_1}.
```

This equals 25 almost surely under $P.$ It follows that $D(P\Vert R)=\log_2 25.$ Under $R,$ the table uses only $U,W_0,W_1,$ while $Y=\psi(L).$ The upstream law is the same under both measures, so $R_{YT}=P_Y R_T.$ Data processing and the product decomposition of relative entropy give

```math
\log_2 25 \ \geq\ D(P_{YT}\Vert P_Y R_T)
 = I_P(Y;T)+D(P_T\Vert R_T)\ \geq\ I_P(Y;T).
```

There are two selection events for the whole block. There is no factor of $n$ in this bound. The [twenty-label construction](extensions.md#why-both-selection-factors-matter) rules out replacing both factors by a single factor of five. The same section explains why separate bounds on the two rows lose the contradiction.

### 5. The data require more than 5.102 bits

For each coordinate guess $\widehat Y_i=A_{0i}\oplus A_{1i}.$ If both parity tests succeed, the common bit $B_i$ cancels and the guess equals $Y_i.$ Step 3 gives the error rate of each test. A union bound gives

```math
P(\widehat Y_i\ne Y_i)\le 2(1-s)=1-1/\sqrt 2=\epsilon.
```

Given $T,$ a single error indicator determines $Y_i.$ Since the error rate is at most $\epsilon\lt 1/2$ and binary entropy increases up to $1/2,$ we have $H_P(Y_i\mid T)\le h_2(\epsilon),$ where $h_2$ is binary entropy. The labels are independent fair bits under $P$ because the draw of $F$ is unchanged. Conditional subadditivity gives

```math
I_P(Y;T)=n-H_P(Y\mid T)
\geq n-\sum_{i=1}^n H_P(Y_i\mid T)
\geq 40[1-h_2(\epsilon)]=5.102826\ldots
```

This contradicts $\log_2 25=4.643856\ldots.$ No independence of classical errors, responses or hidden strategies across coordinates is assumed.

**Exact check.** Since $\epsilon\lt 3/10$ and binary entropy is increasing up to $1/2,$ it suffices that $40[1-h_2(3/10)]\gt\log_2 25.$ Exponentiating gives the integer inequality

```math
3^{12}7^{28}>25\cdot5^{40}.
```

The [alternative derivation](extensions.md#an-independent-check-of-the-last-step) reaches this same inequality by counting errors. For 37 pairs, use $\epsilon\lt293/1000$ since $2\cdot707^2\lt10^6.$ The [integer check](check_witness.py) verifies
$2^{37000}293^{10841}707^{26159}\gt25^{1000}1000^{37000}.$
This is the exponentiated entropy comparison. The witness uses finite, potentially large alphabets. We assume exact reference decoding, an exactly fixed message there and exact branch probabilities at each full report. We give no tolerance for errors in those assumptions.

## Why one pair is inconclusive

For $n=1$ the very same three-branch experiment has a classical simulation on $G_g.$ Let $L$ give a fair bit $Y,$ let $U$ give an independent fair bit $B,$ and let $W$ give a fair guess $Z$ and an independent uniform ticket from 1 to 5. Vertex $F$ reports $(Y,B)$ and $E$ copies $Y.$

| Ticket and guess | Selector | Response before noise |
|---|---|---|
| 1 | 0 | $B$ |
| 2 or 3, with $Z=Y$ | 1 | $B\oplus Z$ |
| All other cases | $\star$ | 0 |

On active trials flip the response with independent probability $1-s.$ At each $F$ the two active rates are $1/5$ and $(2/5)(1/2)=1/5.$ On branch 1 the receiver's guess is correct. This reproduces the complete single-pair distribution. The [small checker](check_witness.py) compares all 48 cells, including zeros, separately for each value of the noise bit.

In fact, [five pairs still have a classical simulation](extensions.md#five-pairs-still-have-a-classical-model) on this graph at these rates.

## Attribution

[Chris Blaschke's switch](https://github.com/chrisblaschke/causal-latent-hyperedges/blob/3b6526044958ab91d786fd90dc9aba69a610e5c4/paper/causal-latent-hyperedges.tex#L249-L263) motivates the frozen trial. His [decoder argument](https://github.com/chrisblaschke/causal-latent-hyperedges/blob/3b6526044958ab91d786fd90dc9aba69a610e5c4/paper/causal-latent-hyperedges.tex#L599-L634) and [information bound for one branch](https://github.com/chrisblaschke/causal-latent-hyperedges/blob/3b6526044958ab91d786fd90dc9aba69a610e5c4/paper/causal-latent-hyperedges.tex#L771-L821) supply the key selection ideas. The extension uses a field of the upstream report, several jointly coupled responses and a repeated quantum parity experiment with a single selector. The [general formulation](extensions.md) explains what this recovers from the ordinary switch.

## Rebuilding the guide

Run `python build_guide.py` in this directory with Python 3.10+, ReportLab 4 and pdfLaTeX from TeX Live (including the recommended fonts and LaTeX extras). The script draws the vector figures and typesets [the guide](generalized-fritz-prediction.tex) in a temporary directory, then replaces the PDF after compilation succeeds. The proof checks are separate and listed in [the checklist](REVIEW.md#reproduction-and-requested-report).
