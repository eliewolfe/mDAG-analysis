# Further checks on the selection argument

The [main proof](README.md) uses a majority reference and two active settings. The first calculation below independently checks its last step. The remaining claims can be evaluated separately from the 40-pair example.

## An independent check of the last step

Keep the selected law $P$ and unrestricted comparison law $R$ of steps 3 and 4. This argument shares those steps. It avoids the entropy calculation.

Let $D$ count the positions where $A_0\oplus A_1$ differs from $Y.$ The parity union bound gives $\mathbb E_P D\lt12$ for 40 positions. Under $R,$ conditioning on the whole response table fixes the proposed guess and leaves a uniform, independent 40-bit string $Y.$ Thus $D$ is binomial with parameters $40,1/2$ under $R.$ We make no such claim under $P.$

Put $z=3/7.$ The function $d\mapsto z^d$ is decreasing and convex. Jensen's inequality, followed by the likelihood ratio bound $dP/dR\le25,$ gives

```math
(3/7)^{12}
< z^{\mathbb E_P D}
\le \mathbb E_P z^D
\le 25\,\mathbb E_R z^D
=25\left(\frac{1+z}{2}\right)^{40}
=25(5/7)^{40}.
```

This would require $3^{12}7^{28}\lt 25\cdot 5^{40}.$ The reverse strict inequality holds by integer arithmetic. This check also illustrates why dependence across positions in a classical strategy does not help.

## A selection lemma for several active settings

**Hypotheses.** Take independent source blocks $U,L,W$ with deterministic responses

```math
F=\phi(U,L),\quad Y=h(F),\quad X=g(F,W),\quad
A=d(X,U,W),\quad E=e(X,A,L,W).
```

All visible alphabets are finite. Each supported $f$ must have the same positive probabilities $p_x$ for each $X=x$ given $F=f.$ Write $J$ for the active settings and $r=p_\star$ for the reference probability. On the reference branch require $A=a_\star$ and $E=Y$ with certainty. On the active branches the decoder $E$ is unrestricted.

**Claim.** Every such classical model gives a single joint table $T=(A_x:x\in J)$ with $(F,A_x)$ distributed as $(F,A)$ given $X=x,$ and

```math
 I_P(Y;T)\leq \log_2\lfloor 1/r\rfloor+\sum_{x\in J}\log_2(1/p_x).
```

**Proof.** For almost every fixed $\ell,$ consider each distinct label with positive conditional probability given $L=\ell.$ Pick a representative $u$ producing that label where the reference requirement holds almost surely in $w$ on the appropriate selector set. Each such set has prior mass $r.$ The decoder sees $(\star,a_\star,\ell,w)$ there. Sets requiring different answers are disjoint up to null sets. Hence at most $\lfloor 1/r\rfloor$ labels are possible at that $\ell.$ The same reasoning applies when several full reports $F$ have the same label. Independence of $L,U$ gives

```math
I(Y;U)\le I(Y,L;U)=I(Y;U\mid L)\le H(Y\mid L)
\le\log_2\lfloor1/r\rfloor.
```

Use one common upstream draw and one conditionally independent restricted draw $W_x$ per active setting, exactly as in [step 3](README.md#3-construct-a-table-with-both-required-marginals). Write $W_J$ for the collection of draws. The likelihood ratio with respect to the original upstream law times independent unrestricted draws is $\prod_{x\in J}1/p_x$ almost surely under the selected law. The resulting divergence dominates $I_P(U,L;W_J)$ by the product decomposition. Since $T$ is a function of $U,W_J$ and $Y$ a function of $U,L,$

```math
I_P(Y;T)\le I_P(Y;U)+I_P(Y;W_J\mid U)
\le I_P(Y;U)+I_P(U,L;W_J).
```

This proves the claim. For $r\gt 1/2$ we also have $Y=\psi(L)$ and the unrestricted law makes $Y$ independent of $T.$ Summing the likelihood ratio bound over hidden variables gives the pointwise version

```math
P_{YT}(y,t)\le P_Y(y)R_T(t)\prod_{x\in J}1/p_x.
```

## From the ordinary switch to a repeated test

In [Blaschke's notation](https://github.com/chrisblaschke/causal-latent-hyperedges/blob/3b6526044958ab91d786fd90dc9aba69a610e5c4/paper/causal-latent-hyperedges.tex#L591-L634) his visible nodes $(A,B,C,D)$ correspond to our $(F,X,A,E),$ and his sources $(Y,Z,X)$ correspond to our $(U,L,W).$

**One active branch.** Set $Y=F.$ Let the reference branch select the second receiver with probability $r\gt 1/2$ and set $A=0,E=F.$ On the other branch, of probability $t=1-r,$ require $A=F,E=0.$ Then $T=F$ under $P.$ For every supported symbol $f$ the pointwise inequality gives

```math
P_F(f)=P(F=f,T=f)\le P_F(f)R_T(f)/t.
```

Thus $R_T(f)\ge t.$ With $m$ supported symbols this implies $mt\le1,$ the necessary part of [the biased-switch criterion](https://github.com/chrisblaschke/causal-latent-hyperedges/blob/3b6526044958ab91d786fd90dc9aba69a610e5c4/paper/causal-latent-hyperedges.tex#L636-L675) for this orientation on $G_g.$ Blaschke also proves achievability and analyzes fair switches and weaker graphs. An excluded classical switch distribution by itself supplies no quantum implementation.

**Several active branches.** The general principle needs two verifications for each proposed transfer.

* **The quantum direction.** Construct an experiment on the target graph with independent labels $Y_1,\ldots,Y_n,$ a single selector for the block and the required reference and active marginals. Verify the branch probabilities at the entire upstream report.
* **The classical direction.** Derive a table $T$ obeying the selection bound. For each position require that the law of $(Y_i,T_i),$ with $T_i$ read from $T,$ lies in a fixed compact set of finite distributions $\mathcal C$ imposed by the data. Additional records can be included in this set. If no law in the nonempty set makes its label independent of its table, continuity gives a strictly positive minimum mutual information $\Delta.$

Independent labels and conditional subadditivity imply $I(Y_1,\ldots,Y_n;T)\ge\sum_i I(Y_i;T_i)\ge n\Delta.$ Any block length for which this exceeds the selection bound gives a contradiction. A general gap result on another graph need not supply these data. In particular one must establish all the required table marginals on a common draw. Independent couplings chosen separately for each response would leave the joint information uncontrolled.

## Two ways the majority inference can fail

**Exactly one half.** Let $U,Z$ be independent fair bits with $Z$ in block $W.$ Report $Y=U$ at $F.$ Choose the reference iff $Y=Z,$ and the sole active branch otherwise. Keep $A=0.$ Let $E$ report $Z$ on the reference and $1-Z$ otherwise. The reference rate is $1/2$ at every $F$ and $E=Y$ always. The label is independent of $L$ and nonconstant. This saturates the list term.

**A source shared by F and X.** Add an independent bit $H$ shared by those two sites with $P(H=1)=3/5.$ Take $L,U$ independent fair bits. At $F$ report $Y=L$ when $H=1$ and $Y=U$ otherwise. Use $X=\star$ iff $H=1.$ Use a single active setting. At the reference send $A=0$ and $E=L.$ On the active branch send $A=U$ and $E=A.$ The observed rate is $3/5$ at every $F=Y,$ since either choice gives a fair bit. Yet $Y$ can vary at fixed $L.$ The selector has access to upstream randomness beyond the visible report. Step 1 of the main proof no longer applies.
