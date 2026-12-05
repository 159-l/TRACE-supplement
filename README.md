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

Each edge links one source observation to a Gaussian and carries three rendering responses: color, horizontal image differences, and vertical image differences. For each response type, TRACE compares the current observation's response with the responses from the other observations connected to the same Gaussian.

The shared router uses this directional agreement together with the response itself, source identity, time offset, and motion state. It predicts one weight for each response type on each observation-to-Gaussian edge. This allows the router to judge each observation in the context of the other evidence available for that Gaussian.

TRACE then combines the weighted responses from the source observations, balances the three response types, and limits the size of the local correction. A local coordinate basis maps this two-dimensional correction to a three-dimensional displacement of the Gaussian center.

![Graph-routed Gaussian update equation](evidence-graph-update.svg)

The formula shows the graph-specific operation. Each source edge receives a learned weight based on its own evidence and its agreement with other observations connected to the same Gaussian. These routed responses then produce one bounded 3D center correction.
