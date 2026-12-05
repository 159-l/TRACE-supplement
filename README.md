# TRACE: Observation Evidence Graphs for Feedforward 4D Gaussian Reconstruction

## Visual comparisons

### Vehicle contour alignment on a held-out frame

![Reference, StreetForward and TRACE vehicle crops with matched error maps](vehicle-error.png)

Compare the light-colored car at the center of the crop. Both reconstructions leave the windshield and the vehicle behind it visibly blurred. The error maps show where TRACE brings pixel values closer to the reference, particularly around the roof and windshield outline. This example supports a local reduction in reconstruction error. It does not establish a visible gain in sharpness.

The top row shows the same 80 × 64 pixels from scene 100, query frame 1, enlarged threefold using nearest-neighbor interpolation. Each lower panel gives the mean absolute RGB difference from the reference at each pixel, using the same grayscale range (0 to 0.15 for RGB values in [0, 1]). Brighter pixels indicate larger errors. The means below the maps are calculated before display clipping.

**Selection and context.** The crop starts at (272, 160) in a 504 × 336 frame. It was selected on an eight-pixel grid for the largest local reduction in RGB mean squared error in the exported comparison. Crop PSNR on the 8-bit exports rises from 24.95 to 27.75 dB, and full-frame PSNR rises from 28.19 to 29.09 dB. The error maps use the original floating-point predictions. [Full frame and ablation panels](figures/scene100-q1.png). [Second full-frame example](figures/scene101-q9.png).

## From source residuals to center corrections

A frozen StreetForward backbone predicts the initial Gaussians, cameras, and motion. TRACE renders each source frame from its own camera and compares the rendering with the observed image. It computes a squared RGB residual and horizontal and vertical finite-difference errors, each directional term weighted by 0.05. Differentiating these three losses with respect to a Gaussian's two local displacement coordinates gives three signed 2D responses per observation.

[G3R](https://arxiv.org/abs/2409.19405) uses rendering gradients to iteratively update a scene representation. [QuickSplat](https://openaccess.thecvf.com/content/ICCV2025/papers/Liu_QuickSplat_Fast_3D_Surface_Reconstruction_via_Learned_Gaussian_Initialization_ICCV_2025_paper.pdf) accumulates multi-view gradients and learns updates to voxel features. TRACE retains observation identity and response type before aggregation and applies one center correction to the decoded scene.

## The 15-dimensional edge descriptor

For each Gaussian, responses are divided by their joint RMS across source observations and response types, with a stabilizer added to the denominator. The experiment uses 1% of the median positive RMS in each scene and static/dynamic group, with numerical safeguards. Components are clipped to [-8, 8].

| Dimensions | Encoding | Information supplied to the router |
|---|---|---|
| 1–6 | Two normalized components each for RGB, horizontal, and vertical responses | Signed local direction |
| 7–9 | log(1 + Euclidean norm) for each response | Response strength |
| 10–12 | Cosine similarity to the sum of same-type responses across observations, including the current one; denominator offset 1e-8 | Cross-source agreement |
| 13 | 1 if the observation is the Gaussian's source of origin, otherwise 0 | Source identity relative to the Gaussian |
| 14 | Time offset from the source of origin divided by the first-to-last source time span, floored at 1e-6 | Relative timing |
| 15 | 0 for the static group, 1 for the dynamic group | Motion state |

## Routing and backbone requirements

A shared two-layer MLP maps the descriptor to three weights through twice the sigmoid function. For each type, TRACE weights the signed responses and sums them across observations, dividing by the total source count. It combines the three vectors using learned type steps and applies negative componentwise tanh to obtain a bounded local correction. A fixed 3 × 2 basis maps that correction to a 3D center displacement. The backbone supplies motion over time. Adapting TRACE requires differentiable rendering with respect to local center displacement, a compatible local basis, and source and state attributes. The reported study evaluates StreetForward on Waymo.

Implementation references in the experiment code are response_graph.py (feature construction and routing) and run_response_graph.py (response derivatives, normalization, query rendering, and panel export). The visual examples come from the response_graph_rc2_20260918 evaluation.
