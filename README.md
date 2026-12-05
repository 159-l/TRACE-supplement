# TRACE Supplement

## Visual comparison

### Road-surface artifacts on Waymo val_0090, query 10

![Three aligned renders showing road-surface artifacts in StreetForward and their suppression by the static-opacity graph variant](road-val0090-q10.png)

From left to right, the archived panels show the reference photograph (GT), frozen StreetForward (Native), and our static-opacity observation-response graph variant (Ours). Look at the center of the road. StreetForward renders dark bands and blotches across the asphalt. The graph variant suppresses these artifacts, making the thin cracks visible in the photograph easier to distinguish. Full-frame PSNR for this query increases from **25.54 to 27.68 dB**.

The panels are the original exports from the Waymo validation run `full_data_epoch1_01 / step_1596`. This experimental variant updates static Gaussian opacity. The next section describes the paper's center-displacement model.

## The 15-dimensional observation–Gaussian edge descriptor

TRACE represents source observations and Gaussians as the two node sets of a directed bipartite graph. A source-view rendering loss supplies three local displacement responses on each active edge. The descriptor gives the router both the evidence on that edge and its relationship to the other observations of the same Gaussian.

### Renderer-derived edge evidence

Let $\mathcal S=\{0,\ldots,V-1\}$ index the source observations, $\mathcal G$ the Gaussians, and $\mathcal K=(\mathrm{RGB},\mathrm{Grad\!-\!x},\mathrm{Grad\!-\!y})$ the ordered response types. Write $e_s$ for the source render minus the observed image. In the implementation, $D_x$ and $D_y$ take centered two-pixel differences, and $\operatorname{MSE}_0$ denotes the mean squared value of its argument.

```math
\begin{aligned}
(\mathcal L_{s,k})_{k\in\mathcal K}
&=\bigl(\operatorname{MSE}_0(e_s),\,
0.05\,\operatorname{MSE}_0(D_x e_s),\,
0.05\,\operatorname{MSE}_0(D_y e_s)\bigr),\\
\mathbf r_{is,k}
&=\left.\nabla_{\boldsymbol\eta_i}\mathcal L_{s,k}\right|_{\boldsymbol\eta_i=\mathbf 0}
\in\mathbb R^2,\qquad
\mathcal E=\bigl\{s\to i:\ \textstyle\sum_{k\in\mathcal K}\|\mathbf r_{is,k}\|_2>0\bigr\}.
\end{aligned}
```

The type index $k$ identifies the image error being differentiated. Both components of $\mathbf r_{is,k}$ are derivatives with respect to the two coordinates of the local displacement $\boldsymbol\eta_i$. All three types therefore supply vectors in the same local coordinate system. TRACE uses one RMS scale per Gaussian, shared across sources and types, so the descriptor retains relative response strengths within that Gaussian's evidence.

```math
\begin{aligned}
\rho_i
&=\left(\frac{1}{3V}\sum_{s\in\mathcal S}\sum_{k\in\mathcal K}\|\mathbf r_{is,k}\|_2^2\right)^{1/2},\\
\mathbf z_{is,k}
&=\operatorname{clip}_{[-8,8]}
\left(\frac{\mathbf r_{is,k}}{\rho_i+\epsilon}\right),
\qquad
Z_{is}=\bigl[\mathbf z_{is,k}\bigr]_{k\in\mathcal K}\in\mathbb R^{2\times3}.
\end{aligned}
```

Clipping acts componentwise. The implementation sets $\epsilon$ to 1% of the median positive RMS within the scene and static/dynamic group, with a numerical floor and a fallback for empty groups.

### Edge encoding with cross-observation agreement

For Gaussian $i$, let $\mathcal N(i)=\{s\in\mathcal S:s\to i\in\mathcal E\}$. The neighborhood resultant $\mathbf u_{i,k}$ summarizes the orientations of same-type responses. The normalized dot product measures how the current response aligns with that resultant, which includes the current edge.

```math
\begin{aligned}
\mathbf u_{i,k}&=\sum_{s'\in\mathcal N(i)}\mathbf z_{is',k},\qquad
m_{is,k}=\|\mathbf z_{is,k}\|_2,\\
c_{is,k}&=\frac{\mathbf z_{is,k}^{\top}\mathbf u_{i,k}}
{m_{is,k}\|\mathbf u_{i,k}\|_2+10^{-8}},\qquad
\tau_{is}=\frac{t_s-t_{o_i}}{\max(t_{V-1}-t_0,10^{-6})}.
\end{aligned}
```

Here $o_i$ is the source of origin, $t_s$ the source timestamp, and $b_i\in\{0,1\}$ the static/dynamic group indicator. With $\oplus$ denoting concatenation and $\operatorname{vec}$ stacking the columns in type order, the descriptor is

```math
\boxed{
\mathbf x_{is}=
\underbrace{\operatorname{vec}(Z_{is})}_{6}
\ \oplus\
\underbrace{\bigl(\log(1+m_{is,k})\bigr)_{k\in\mathcal K}}_{3}
\ \oplus\
\underbrace{(c_{is,k})_{k\in\mathcal K}}_{3}
\ \oplus\
\underbrace{\bigl(\mathbf 1[s=o_i],\,\tau_{is},\,b_i\bigr)}_{3}
}
```

| Positions | Signal supplied to the router |
| --- | --- |
| 1–6 | Signed local direction for RGB, Grad-x, and Grad-y |
| 7–9 | Log-compressed magnitude of each response |
| 10–12 | Signed agreement with the corresponding neighborhood resultant |
| 13–15 | Source of origin flag, relative time, and static (0) or dynamic (1) group |

### From learned edge weights to one center update

A shared two-layer MLP $\phi_\theta$ (15 → 24 → 3, SiLU) maps each descriptor to three response weights $\mathbf a_{is}=2\sigma(\phi_\theta(\mathbf x_{is}))$. Writing these weights as a diagonal matrix makes the routing operation explicit. Right multiplication scales each column of $Z_{is}$ and preserves its two-component direction on that edge.

```math
M_{s\to i}=Z_{is}\operatorname{diag}(\mathbf a_{is})
\in\mathbb R^{2\times3},
\qquad
H_i=\frac{1}{V}\sum_{s\in\mathcal N(i)}M_{s\to i}.
```

The same neighborhood enters the calculation twice. Its response sum conditions each edge through the agreement features, and its routed messages are then gathered at the receiving Gaussian. The denominator is the total number of source observations $V$. The three columns of $H_i$ remain separate until the learned type steps $\boldsymbol\lambda=\sigma(\boldsymbol\ell)$ combine them into a local vector.

```math
\boxed{
\boldsymbol\mu_i^{+}=\boldsymbol\mu_i-B_i\tanh(H_i\boldsymbol\lambda),
\qquad B_i\in\mathbb R^{3\times2}.
}
```

The negative sign converts the aggregated response into a correction. Componentwise $\tanh$ bounds the two local components, and the fixed basis $B_i$ maps them to the three-dimensional center displacement.
