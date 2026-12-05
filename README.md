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

### How the evidence graph guides the correction

Each edge links one source observation to a Gaussian and carries that observation's three rendering responses. For each response type, TRACE compares the edge response with the responses from the same Gaussian's other observations. It records this directional agreement as $c_{isk}=\operatorname{cos}(\tilde{\mathbf r}_{isk},\sum_{s'\in\mathcal N(i)}\tilde{\mathbf r}_{is'k})$.

The router reads this agreement along with the edge's response, source identity, time offset, and motion state. It then predicts a separate weight for each response type on that edge: $a_{isk}=2\,\operatorname{sigmoid}(\phi_k(\mathbf x_{is}))$. This lets each observation–Gaussian edge be weighted in the context of the other evidence for that Gaussian.

For the center update, TRACE combines these weighted responses across the Gaussian's source observations, applies the learned step for each response type, and limits the local correction with tanh. The local basis maps the resulting two-dimensional correction to a three-dimensional displacement of the Gaussian center.

In short, the graph preserves which observation supplied each piece of evidence and lets the router assess that evidence against its neighborhood before updating the Gaussian.
