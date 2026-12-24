# Further checks on the selection argument

The [main proof](README.md) uses a majority reference and two active settings. The first calculation below independently checks its last step. The 27-pair argument sharpens the conclusion using the same two measures. We also give the general selection lemma and limits on its use.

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

## Counting errors at 27 pairs

This calculation was added after the [independent review](https://github.com/eliewolfe/mDAG-analysis/pull/29#pullrequestreview-6499128698). Use precisely the same experiment with $n=27$ and rates $3/5,1/5,1/5.$ Let $D$ again count wrong bits of the guess $A_0\oplus A_1.$ Each error requires at least one failed parity test. Consequently,

```math
\mathbb E_P D\le 27(1-1/\sqrt 2)<8,
\qquad 27^2>2\cdot 19^2.
```

The comparison law $R$ makes $Y$ a uniform string independent of the table. For **every** fixed table, exactly $\binom{27}{j}$ strings give $D=j.$ The likelihood ratio is at most 25, so $P(D=j)\le25\binom{27}{j}/2^{27}.$ To get a mean below eight, the mean shortfall below nine would have to exceed one. Writing $u_+=\max(u,0),$ we get

```math
9-\mathbb E_P D
\le \mathbb E_P(9-D)_+
\le \frac{25}{2^{27}}\sum_{j=0}^8(9-j)\binom{27}{j}
=\frac{132\,876\,675}{134\,217\,728}<1.
```

Thus $\mathbb E_P D\gt8,$ a contradiction. This uses the pointwise bound before passing to mutual information. There is no assumption that classical errors are independent. The [checker](check_witness.py) also fills the allowed probabilities starting at the smallest distance. For this bound the last partially filled distance is nine, which explains the cutoff.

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

**Proof.** Apply [Blaschke's decoder inequalities](https://github.com/chrisblaschke/causal-latent-hyperedges/blob/3b6526044958ab91d786fd90dc9aba69a610e5c4/paper/causal-latent-hyperedges.tex#L599-L634) and [local lists](https://github.com/chrisblaschke/causal-latent-hyperedges/blob/3b6526044958ab91d786fd90dc9aba69a610e5c4/paper/causal-latent-hyperedges.tex#L1569-L1590) to the predicted field. For almost every fixed $\ell,$ consider each distinct label with positive conditional probability given $L=\ell.$ Pick a representative $u$ producing that label where the reference requirement holds almost surely in $w$ on the appropriate selector set. Each such set has prior mass $r.$ The decoder sees $(\star,a_\star,\ell,w)$ there. Sets requiring different answers are disjoint up to null sets. Hence at most $\lfloor 1/r\rfloor$ labels are possible at that $\ell.$ The same reasoning applies when several full reports $F$ have the same label. As in [Blaschke's information argument](https://github.com/chrisblaschke/causal-latent-hyperedges/blob/3b6526044958ab91d786fd90dc9aba69a610e5c4/paper/causal-latent-hyperedges.tex#L807-L813), independence of $L,U$ gives

```math
I(Y;U)\le I(Y,L;U)=I(Y;U\mid L)\le H(Y\mid L)
\le\log_2\lfloor1/r\rfloor.
```

Use one common upstream draw and one conditionally independent restricted draw $W_x$ per active setting, exactly as in [step 3](README.md#3-construct-a-table-with-both-required-marginals). Write $W_J$ for the collection of draws. Multiplying the [one-branch densities](https://github.com/chrisblaschke/causal-latent-hyperedges/blob/3b6526044958ab91d786fd90dc9aba69a610e5c4/paper/causal-latent-hyperedges.tex#L800-L806), the likelihood ratio with respect to the original upstream law times independent unrestricted draws is $\prod_{x\in J}1/p_x$ almost surely under the selected law. The resulting divergence dominates $I_P(U,L;W_J)$ by the product decomposition. Since $T$ is a function of $U,W_J$ and $Y$ a function of $U,L,$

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

[Blaschke's observable entropy bound for a biased switch](https://github.com/chrisblaschke/causal-latent-hyperedges/blob/3b6526044958ab91d786fd90dc9aba69a610e5c4/paper/causal-latent-hyperedges.tex#L1136-L1160) also treats imperfect copying on a single active branch. Here we require exact copying on the reference branch. The noisy parity data enter through several active branches and a common report.

## Why both selection factors matter

These examples come from the [review of the 40-pair proof](https://github.com/eliewolfe/mDAG-analysis/pull/29#pullrequestreview-6499128698). Take $Y=(j,k)$ uniform on $\mathbb Z_5\times\mathbb Z_4$ from $L,$ let $F=Y,$ take $U$ constant and let $W=(c,d)$ be uniform on the same product. If $c=j,$ set $X=1$ and $A=c.$ Otherwise if $d=k,$ set $X=0$ and $A=d.$ In all remaining cases use the reference and $A=0.$ At $E$ copy $Y$ from $L.$ This is a classical strategy on $G_g.$ Both active probabilities are $1/5$ at every report. The table recovers $(k,j)$ exactly. Thus $I_P(Y;T)=\log_2 20,$ exceeding $\log_2 5$ and within $\log_2(25/20)\lt0.322$ bits of the joint bound. This example does not prove optimality of 25.

**Why putting separate entropy bounds side by side loses information.** Write $h=h_2(1-s)\approx0.601.$ Under either selected row the upstream law is unchanged and $I(F;W_x\mid U)\le\log_2 5$ by the density bound. Given $U,W_0,$ the first row predicts $B$ with uncertainty at most $nh.$ Thus $H(B\mid U)\le nh+\log_2 5.$ Given $B,U,W_1,$ the second predicts $Y$ with uncertainty at most $nh.$ Using $Y\perp U$ and the chain rule gives

```math
n(1-h)\le I(Y;B,W_1\mid U)\le H(B\mid U)+\log_2 5.
```

Combining gives only $n(1-2h)\le2\log_2 5,$ which is vacuous. The common draw lets us cancel $B$ before applying entropy.

## Five pairs still have a classical model

Here is the [reviewer's five-pair construction](https://github.com/eliewolfe/mDAG-analysis/pull/29#pullrequestreview-6499128698) at the quantum success probability $s=(1+1/\sqrt2)/2.$ Take independent uniform five-bit strings $Y=(j,k)$ from $L$ and $U,$ with $j$ three bits and $k$ two. Report $F=(Y,B)$ with $B=U\oplus(j,00).$ Copy $Y$ at $E.$ Define $q_m(t)=s^{m-|t|}(1-s)^{|t|},$ where $|t|$ counts ones. This is the probability of a particular $m$-bit error pattern.

Let $W$ provide independent uniform proposals $c,d$ of three and two bits respectively, fresh uniform coins for the two tests, and independent noise strings $N_m$ of laws $q_m.$ The selector reads $j,k$ from the report and uses the following tests in order.

1. Accept setting 0 with probability $8q_3(c\oplus j)/5.$ On this branch $A=U\oplus(c,N_2).$
2. After rejection accept setting 1 with probability $q_2(d\oplus k).$ Now $A=U\oplus(N_3,d).$
3. Otherwise use the reference with $A=0^5.$

Both tests are valid probabilities since $8s^3/5\lt1.$ Averaging over the proposals gives $1/5$ for the first test and $1/4$ for the second conditional on reaching it. Thus each active branch has probability $1/5$ at every full report. On acceptance the corresponding proposal error has exactly law $q_3$ or $q_2$ by normalization. The rest of $A\oplus B\oplus xY$ is fresh independent noise. Since $B$ is uniform at each $Y,$ this gives the entire quantum law. For smaller lengths pad the missing label bits with fixed zeros inside the tests and keep only the requested coordinates in the visible reports. This works at each padded label because the error law is the same at every label. The minimum length for these rates on $G_g$ is therefore between 6 and 27.

## Two ways the majority inference can fail

**Exactly one half.** Let $U,Z$ be independent fair bits with $Z$ in block $W.$ Report $Y=U$ at $F.$ Choose the reference iff $Y=Z,$ and the sole active branch otherwise. Keep $A=0.$ Let $E$ report $Z$ on the reference and $1-Z$ otherwise. The reference rate is $1/2$ at every $F$ and $E=Y$ always. The label is independent of $L$ and nonconstant. This saturates the list term.

**A source shared by F and X.** Add an independent bit $H$ shared by those two sites with $P(H=1)=3/5.$ Take $L,U$ independent fair bits. At $F$ report $Y=L$ when $H=1$ and $Y=U$ otherwise. Use $X=\star$ iff $H=1.$ Use a single active setting. At the reference send $A=0$ and $E=L.$ On the active branch send $A=U$ and $E=A.$ The observed rate is $3/5$ at every $F=Y,$ since either choice gives a fair bit. Yet $Y$ can vary at fixed $L.$ The selector has access to upstream randomness beyond the visible report. Step 1 of the main proof no longer applies.
