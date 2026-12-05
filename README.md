# TRACE Supplement

## Visual comparison

### Road-surface artifacts on Waymo val_0090, query 10

![Three aligned renders showing road-surface artifacts in StreetForward and their suppression by the static-opacity graph variant](road-val0090-q10.png)

From left to right, the archived panels show the reference photograph (GT), frozen StreetForward (Native), and our static-opacity observation-response graph variant (Ours). Look at the center of the road. StreetForward renders dark bands and blotches across the asphalt. The graph variant suppresses these artifacts, making the thin cracks visible in the photograph easier to distinguish. Full-frame PSNR for this query increases from **25.54 to 27.68 dB**.

The panels are the original exports from the Waymo validation run `full_data_epoch1_01 / step_1596`. This experimental variant updates static Gaussian opacity. The next section describes the paper's center-displacement model.

## The 15-dimensional observation–Gaussian edge descriptor

**Start with three responses.** TRACE compares each source image with its rendering using color, horizontal image differences, and vertical image differences. For each Gaussian, it computes how each of these three errors responds to a small move along the Gaussian's two local axes. A source observation forms an edge with that Gaussian if it produces a nonzero response.

**Put the responses on a common scale.** TRACE computes one RMS scale for each Gaussian from all its source observations and all three response types. It divides each response by that scale plus a small stabilizer, then clips each component to the range −8 to 8.

| Positions | What TRACE records |
| --- | --- |
| 1–6 | The two signed components of each normalized response, ordered RGB, Grad-x, then Grad-y. |
| 7–9 | The strength of each response, encoded as the logarithm of one plus its length. |
| 10–12 | How closely each response points in the same direction as the sum of responses of that type for the same Gaussian. This sum includes the current observation. |
| 13–15 | Whether this is the Gaussian's original source, the time difference from that source divided by the source sequence's time span, and whether the Gaussian is static or dynamic. |

### Graph-conditioned evidence routing

The graph preserves which observation produced each response and which Gaussian receives it. It also compares each edge response with evidence from the same Gaussian's other observations. This cross-observation agreement becomes part of the edge descriptor, so the router learns a separate, context-dependent weight for every observation–Gaussian edge and response type.

$$
c_{isk}
=
\frac{\tilde{\mathbf r}_{isk}^{\top}
\displaystyle\sum_{s'\in\mathcal N(i)}\tilde{\mathbf r}_{is'k}}
{\|\tilde{\mathbf r}_{isk}\|_2
\left\|\displaystyle\sum_{s'\in\mathcal N(i)}\tilde{\mathbf r}_{is'k}\right\|_2+10^{-8}},
\qquad
a_{isk}
=
2\,\mathrm{sigmoid}\!\left(\phi_k(\mathbf x_{is})\right).
$$

Here $c_{isk}$ measures whether observation $s$ supports the same local correction as the other observations of Gaussian $i$. The router uses this agreement together with the response direction, strength, source identity, time offset, and motion state in the 15-dimensional descriptor $\mathbf x_{is}$. It therefore learns which source evidence to trust for each Gaussian, rather than applying one shared weight to all observations.

The learned edge weights guide a single bounded update of the Gaussian center:

$$
\boldsymbol\mu_i^{\mathrm{new}}
=
\boldsymbol\mu_i
-
B_i\,\tanh\!\left[
\frac{1}{V}
\sum_{s\in\mathcal N(i)}
\sum_{k\in\{\mathrm{RGB},\,\mathrm{Grad\!\!-x},\,\mathrm{Grad\!\!-y}\}}
\lambda_k\,a_{isk}\,\tilde{\mathbf r}_{isk}
\right].
$$

Each edge weight scales the two signed components of its response. The graph organizes the evidence by its source and receiving Gaussian, while cross-observation agreement informs the learned routing. The type step $\lambda_k$ balances the three response types, $\tanh$ bounds the local correction, and the local basis $B_i$ maps it to a three-dimensional center displacement.
