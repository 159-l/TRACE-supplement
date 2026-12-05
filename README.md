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

Each edge links a source observation to a Gaussian and carries three rendering responses: color, horizontal image differences, and vertical image differences. The graph also identifies the other observations connected to that same Gaussian, providing context for judging each response.

The graph's neighborhood signal is written as plain-text formulae:

- **Cross-observation agreement:** \`cᵢₛₖ = cos(r̃ᵢₛₖ, Σₛ′∈N(i) r̃ᵢₛ′ₖ)\`. This measures whether observation *s* supports the same response direction as the other observations connected to Gaussian *i*.
- **Edge-specific routing weight:** \`aᵢₛₖ = 2 sigmoid(MLPₖ(xᵢₛ))\`. The 15-dimensional descriptor *xᵢₛ* includes this agreement, the response itself, and source and motion attributes. The router therefore assigns weights using each edge's evidence in its Gaussian's observation neighborhood.

These relations express the graph's contribution: preserving each source-to-Gaussian link and using neighborhood agreement to guide response routing.

After routing, TRACE combines the weighted responses, limits the local correction, and maps it through the local basis to a three-dimensional Gaussian center displacement.
