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

### From observation evidence to a 3D center update

The evidence graph connects each source observation to the Gaussians for which it provides a rendering response. For each edge, a shared router reads the 15-dimensional descriptor and assigns one weight to each of the three response types. The descriptor includes agreement with other responses incident on the same Gaussian, so the router can weigh an observation in the context of its neighbors.

The updated center is the original center plus one bounded correction in 3D. Here is the update in compact form.

$\mu_i^{\mathrm{new}} = \mu_i - B_i \tanh\left(\sum_{k=0}^{2} \lambda_k \frac{1}{V} \sum_{s\in\mathcal{N}(i)} a_{isk}\tilde{r}_{isk}\right)$

For each response type $k$ (RGB, Grad-x, or Grad-y), the weight $a_{isk}$ scales the normalized two-component response $\tilde{\mathbf{r}}_{isk}$ from observation $s$ to Gaussian $i$. TRACE sums these weighted responses over the observation neighbors $\mathcal{N}(i)$ and divides by the total source count $V$. The learned step $\lambda_k$ controls how much each response type contributes to the combined local correction. TRACE takes the negative of the componentwise $\tanh$ to obtain a bounded local correction, then uses the local basis $B_i$ to map it to a single 3D center displacement.
