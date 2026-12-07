# TRACE Supplement

## Visual comparisons

The three columns show the reference photograph, frozen StreetForward, and our static-opacity observation-response graph variant. Red boxes mark the same region in all three panels. The lower row enlarges those exact regions using identical nearest-neighbor scaling. All images come from the Waymo validation run `full_data_epoch1_01 / step_1596`. This variant updates static Gaussian opacity. The method sections below describe the paper's center-displacement model.

### Pavement cracks and lane lines · Waymo val_0090, query 10

![Matched close-ups of pavement cracks and lane lines in Waymo val_0090](road-val0090-q10-roi.png)

StreetForward adds broad dark streaks that obscure the pavement. The graph variant suppresses the streaks, making the fine cracks and double yellow line easier to distinguish. Full-frame PSNR rises from **25.54 to 27.68 dB**.

### Crosswalk and turn arrows · Waymo val_0127, query 10

![Matched close-ups of the crosswalk and lane arrows in Waymo val_0127](road-val0127-q10-roi.png)

The dark, smeared bands over the intersection are reduced, making the crosswalk stripes and lane arrows easier to read. Full-frame PSNR rises from **26.30 to 28.35 dB**.

### Road surface and cast shadows · Waymo val_0111, query 10

![Matched close-ups of road texture and cast shadows in Waymo val_0111](road-val0111-q10-roi.png)

The graph variant reduces the wide dark blotches on the road while retaining the diagonal shadows visible in the reference. Full-frame PSNR rises from **26.62 to 29.01 dB**.

## The 15-dimensional observation–Gaussian edge descriptor

**Start with three responses.** TRACE compares each source image with its rendering using color, horizontal image differences, and vertical image differences. For each Gaussian, it computes how each of these three errors responds to a small move along the Gaussian's two local axes. A source observation forms an edge with that Gaussian if it produces a nonzero response.

**Put the responses on a common scale.** TRACE computes one RMS scale for each Gaussian from all its source observations and all three response types. The RMS is the square root of the mean squared 2D response length across sources and types. TRACE divides each response by this scale plus a stabilizer, then clips each component to [−8, 8]. The implementation uses 1% of the median positive RMS within the scene and static/dynamic group, with numerical safeguards.

| Positions | What TRACE records |
| --- | --- |
| 1–6 | The two signed components of each normalized response, ordered RGB, Grad-x, then Grad-y. |
| 7–9 | The strength of each response, encoded as the logarithm of one plus its length. |
| 10–12 | How closely each response points in the same direction as the sum of responses of that type for the same Gaussian. This sum includes the current observation. |
| 13 | Source-of-origin flag. It is 1 when the observation matches the Gaussian's source ID and 0 otherwise. |
| 14 | Signed time offset from the Gaussian's source-of-origin timestamp, divided by the first-to-last source time span with a minimum denominator of 10<sup>−6</sup>. |
| 15 | 0 for the static group and 1 for the dynamic group. |

The six signed components, three log lengths, three agreement scores, and three attributes are concatenated in the order above. The same 15 → 24 → 3 MLP with SiLU is applied to every edge.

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

## Relation to gradient-guided reconstruction

Rendering gradients can serve either as a signal for optimizing a scene directly or as input to a network that predicts a correction. The distinction relevant to TRACE is how each method represents that signal, what it updates, and how often it updates it.

| Prior work | How it uses rendering gradients |
| --- | --- |
| [3D Gaussian Splatting, SIGGRAPH 2023](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) | Fits Gaussian parameters to the input views through scene-specific differentiable rendering and interleaves that optimization with density control. |
| [Street Gaussians, ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/9243_ECCV_2024_paper.php) | Optimizes a dynamic street scene from its observations, including foreground object Gaussians and their tracked poses. |
| [Point-NeRF, CVPR 2022, Section 4.3](https://openaccess.thecvf.com/content/CVPR2022/papers/Xu_Point-NeRF_Point-Based_Neural_Radiance_Fields_CVPR_2022_paper.pdf) | Initializes a neural point field by feedforward inference and then fine-tunes the scene representation using a differentiable rendering loss. |
| [G3R, ECCV 2024, Sections 3.3–3.4](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/00992.pdf) | Backpropagates source-view rendering errors to the current 3D neural Gaussian representation. A learned reconstruction network takes that gradient feedback and predicts a new update at each iteration. |
| [QuickSplat, ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Liu_QuickSplat_Fast_3D_Surface_Reconstruction_via_Learned_Gaussian_Initialization_ICCV_2025_paper.pdf) | Accumulates rendering-loss gradients across views with respect to latent voxel features. A learned optimizer uses them for iterative voxel updates, and a learned densifier predicts where to add Gaussians. |

**TRACE uses rendering gradients as source-specific evidence for a center correction.** After feedforward decoding, it keeps each source observation's RGB, horizontal, and vertical residual responses attached to the corresponding Gaussian. Within a Gaussian's neighborhood, each response is compared with the same-type response sum from its source observations. The shared router uses this agreement and the other edge features to weight each source and response type before aggregation. TRACE then applies one bounded center displacement while keeping the pretrained backbone frozen. The graph thus gives the correction module access to the source and type of each gradient response when deciding how strongly it should contribute.

## From local displacement to a 3D Gaussian center

The RGB and image difference residuals are computed in the source images. The renderer is differentiated with respect to two local displacement coordinates per Gaussian. Each derivative therefore gives a two-component response in the same local basis for that Gaussian, including when responses come from different sources.

In the implementation, the Gaussian's source-of-origin camera defines a fixed 3 × 2 basis B<sub>i</sub>. Its columns are the 3D offsets corresponding to horizontal and vertical unit pixel shifts at the Gaussian's current depth. They are obtained by scaling the first two columns of the inverse intrinsics by that depth and rotating them from camera coordinates into scene coordinates.

After routing, TRACE sums the messages for each type and divides by the total number of sources. Learned type steps combine the three 2D vectors. Applying negative tanh componentwise gives a bounded local displacement **δ**<sub>i</sub>. The 3D center update is

**μ**<sub>i,new</sub> = **μ**<sub>i</sub> + B<sub>i</sub> **δ**<sub>i</sub>.

## Requirements for another backbone

The center correction was evaluated with StreetForward on Waymo. To apply the module to another Gaussian backbone, the renderer must support differentiation with respect to its Gaussian centers. The adapter also needs calibrated source cameras and a source-of-origin assignment for each Gaussian to define the local basis, plus source timestamps and a static/dynamic label to construct the same edge descriptor. These are interface requirements. Cross-backbone performance remains to be evaluated.
