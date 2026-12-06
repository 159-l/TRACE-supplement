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

On the observation–Gaussian bipartite graph, each edge *s* → *i* carries three normalized 2D rendering responses, one for each type *k* in {RGB, Grad-x, Grad-y}. Let N(*i*) be the set of source observations connected to Gaussian *i*.

**Condition the edge on its receiving neighborhood.** For each type, TRACE builds a reference direction from the responses incident on Gaussian *i* and measures each edge's alignment with that reference.

**g**<sub>ik</sub> = Σ<sub>t ∈ N(i)</sub> **r**<sub>itk</sub>

c<sub>isk</sub> = (**r**<sub>isk</sub> · **g**<sub>ik</sub>) / (‖**r**<sub>isk</sub>‖ · ‖**g**<sub>ik</sub>‖ + 10<sup>−8</sup>)

Here **r**<sub>isk</sub> is the normalized response on edge *s* → *i*. The reference includes the current observation. Holding its response fixed, a change in the other observations of Gaussian *i* can change its agreement score.

**Separate the learned weight from the routed evidence.** The edge descriptor **x**<sub>is</sub> combines the three agreement scores with the edge's own responses, magnitudes, and source and motion attributes. The shared MLP produces three weights. For type *k*, the message is

a<sub>isk</sub> = 2 · sigmoid([MLP(**x**<sub>is</sub>)]<sub>k</sub>)

**m**<sub>s→i,k</sub> = a<sub>isk</sub> · **r**<sub>isk</sub>

This factorization lets TRACE learn how strongly each observation contributes while preserving the direction of its 2D response. The receiving Gaussian's neighborhood therefore informs individual edge weights before aggregation. TRACE then combines the incoming messages by type and maps the bounded local correction to a 3D center displacement.

The distinction between edge messages and receiver-side aggregation follows the notation of [Gilmer et al. (ICML 2017)](https://proceedings.mlr.press/v70/gilmer17a.html). For an example of using shared multi-view context to inform source-specific weights in rendering, see [Wang et al. (CVPR 2021)](https://openaccess.thecvf.com/content/CVPR2021/html/Wang_IBRNet_Learning_Multi-View_Image-Based_Rendering_CVPR_2021_paper.html).
