# TRACE Supplement

## Visual comparison

### Road-surface artifacts on Waymo val_0090, query 10

![Three aligned renders showing road-surface artifacts in StreetForward and their suppression by the static-opacity graph variant](road-val0090-q10.png)

From left to right, the archived panels show the reference photograph (GT), frozen StreetForward (Native), and our static-opacity observation-response graph variant (Ours). Look at the center of the road. StreetForward renders dark bands and blotches across the asphalt. The graph variant suppresses these artifacts, making the thin cracks visible in the photograph easier to distinguish. Full-frame PSNR for this query increases from **25.54 to 27.68 dB**.

The panels are the original exports from the Waymo validation run `full_data_epoch1_01 / step_1596`. This experimental variant updates static Gaussian opacity. The next section describes the paper's center-displacement model.

## The 15-dimensional observation–Gaussian edge descriptor

### 1. Build edges from rendering responses

For source observation $s$ and Gaussian $i$, differentiate each typed source-view rendering loss with respect to the Gaussian's two local displacement coordinates. The types $k$ follow the order RGB, horizontal finite difference, vertical finite difference.

```math
\mathbf r_{isk}=\left.\nabla_{\boldsymbol\delta_i}\mathcal L_{sk}\right|_{\boldsymbol\delta_i=\mathbf 0}\in\mathbb R^2,\qquad
\rho_i=\sqrt{\frac{1}{3V}\sum_{s,k}\|\mathbf r_{isk}\|_2^2}.
```

```math
\tilde{\mathbf r}_{isk}=\mathrm{clip}\!\left(\frac{\mathbf r_{isk}}{\rho_i+\epsilon},-8,8\right).
```

Here $V$ is the total source count. The stabilizer $\epsilon$ is 1% of the median positive RMS within the scene's static or dynamic group, with numerical safeguards. A source–Gaussian pair contributes an edge when at least one response is nonzero.

### 2. Encode each edge with its neighborhood context

Let $\mathbf u_{ik}=\sum_{s=1}^{V}\tilde{\mathbf r}_{isk}$ be the sum of same-type responses at Gaussian $i$. Define $m_{isk}=\|\tilde{\mathbf r}_{isk}\|_2$ and let $o_i$ denote the Gaussian's source of origin. The 15-dimensional input is the concatenation of four feature blocks.

```math
\begin{aligned}
\mathbf x_{is}&=\operatorname{concat}(\mathbf d_{is},\mathbf m_{is},\mathbf c_{is},\mathbf p_{is}),\\
\mathbf d_{is}&=\operatorname{concat}_{k=0}^{2}(\tilde{\mathbf r}_{isk}),\\
\mathbf m_{is}&=\bigl(\log(1+m_{isk})\bigr)_{k=0}^{2},\\
\mathbf c_{is}&=\left(\frac{\tilde{\mathbf r}_{isk}^{\top}\mathbf u_{ik}}{m_{isk}\|\mathbf u_{ik}\|_2+10^{-8}}\right)_{k=0}^{2},\\
\mathbf p_{is}&=\left(\mathbf 1_{s=o_i},\,\frac{t_s-t_{o_i}}{\max(t_{V-1}-t_0,10^{-6})},\,b_i\right).
\end{aligned}
```

| Positions | Meaning |
| --- | --- |
| 1–6 | Two signed displacement-response components per type, in RGB, Grad-x, Grad-y order |
| 7–9 | Log-compressed response magnitudes in the same order |
| 10–12 | Cosine agreement with the same-type neighborhood sum, which includes the current edge |
| 13 | Whether this observation is the Gaussian's source of origin |
| 14 | Signed time offset from the source of origin, scaled by the source sequence's time span |
| 15 | Static (0) or dynamic (1) Gaussian group |

### 3. Route typed messages and update the Gaussian center

A shared MLP $\phi$ (15 → 24 → 3, SiLU) assigns three scalar gates per edge. Each gate scales both signed components of its corresponding response. The resulting messages are summed over the source neighbors and divided by the total source count $V$.

```math
\mathbf a_{is}=2\sigma\bigl(\phi(\mathbf x_{is})\bigr),\qquad
\mathbf h_{ik}=\frac{1}{V}\sum_{s\in\mathcal N(i)}a_{isk}\tilde{\mathbf r}_{isk}.
```

Learned type steps $\lambda_k=\sigma(\ell_k)$ combine the three aggregates. Componentwise tanh bounds the two local update components, and the fixed local basis $B_i\in\mathbb R^{3\times2}$ maps the correction to a 3D Gaussian center displacement.

```math
\boldsymbol\delta_i=-\tanh\!\left(\sum_{k=0}^{2}\lambda_k\mathbf h_{ik}\right),
\qquad
\boldsymbol\mu_i'=\boldsymbol\mu_i+B_i\boldsymbol\delta_i.
```
