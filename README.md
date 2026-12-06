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

Treat observation *s* → Gaussian *i* as a directed edge. For each response type *k* (RGB, Grad-x, or Grad-y), the edge carries a normalized two-dimensional response **r**<sub>isk</sub>. Let N(*i*) denote the observations connected to Gaussian *i*.

**Neighborhood context.** Define **g**<sub>ik</sub> = Σ<sub>t ∈ N(i)</sub> **r**<sub>itk</sub>, the same-type response summed over the receiving Gaussian's neighborhood. The directional agreement on each edge is

**c**<sub>isk</sub> = (**r**<sub>isk</sub> · **g**<sub>ik</sub>) / (‖**r**<sub>isk</sub>‖ · ‖**g**<sub>ik</sub>‖ + 10<sup>−8</sup>).

The sum includes the current observation. Even with its own response held fixed, an edge's agreement score can change when the evidence from other observations of the same Gaussian changes.

**Learned edge message.** The 15-dimensional descriptor **x**<sub>is</sub> includes the three agreement scores. A shared router predicts three weights, one per response type. The message for type *k* is

**m**<sub>isk</sub> = [2 · sigmoid(MLP<sub>k</sub>(**x**<sub>is</sub>))] · **r**<sub>isk</sub>.

Here MLP<sub>k</sub> denotes the *k*-th output of the shared router. Thus, the receiving Gaussian's neighborhood informs how each source response is weighted before the messages are combined. TRACE aggregates the weighted responses by type and maps the bounded local correction to a 3D center displacement.
