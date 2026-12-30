# What the experiment measures

Can a program turn short, disconnected lines into more usable constraints on a papyrus sheet, while limiting accidental jumps? Two tests isolate different parts of that question. **Continuation** starts on an annotated line and predicts a hidden suffix. **Repair** starts with real fragments detected without manual seeds, proposes connections, and measures what survives export. Repair is the intended application. No text recognition, surface optimizer or complete scroll was scored.

## Data split and timing

| CSV group | Data | Blocks or traces | Use |
|---|---|---:|---|
| `full1` | Scroll 1 | 8 blocks | All model training and development |
| `blind` | Scroll 5, original archive | 6 blocks | Initial holdout for single-end continuation |
| `scroll3` | Scroll 3, Dataset004 | 8 blocks | Second held-out scroll and main repair comparison |
| `more5` | Scroll 5, additional Dataset004 locations | 9 blocks | Further coverage of the same scroll |
| `PHerc0139` and `PHerc1451` | Public spiral fibers and their bound L2 CT | 22 and 24 traces | Transfer check for continuation only |

The original five Scroll 1 blocks were split 3/2 during development. With three extra locations the split was 5/3. The final model used all eight. The original Scroll 5 test was kept separate when Dataset004 was added. The tile identifier encodes scan, Z Y X origin and side length. The downloaded files and [model training inputs](../results/training.json) are public through the [source list](../DATA.md).

This was a locally blinded, retrospective experiment on public data. The model, choices of thresholds, score code and comparisons were fixed before inspecting held-out cases and outcomes. A label preparation step supplied only IDs and the 33 seed points to the continuation predictor. Repair used CT and automatic fragments. The follower checkpoint was the last of 80,000 steps, fixed before held-out inference. The [prediction manifest](../results/sealed.json) records hashes of the seeds, code and all prediction files before scoring. Its SHA-256 was recorded locally at 03:26:55 UTC on 30 December 2026. The experiment had no external monitor or private competition test server.

The main model never trained on Scroll 3 or 5. **External tools have different exposure.** AFV may have seen some of these annotations. The proposed PR 3170 model explicitly used Scrolls 1 and 5. Scroll 3 is its author's evaluation set as well. No independent training-data guarantee is made for the public single-fiber tracer. Results apply to these blocks. The two Scroll 5 sets share a scroll, and windows and fibers within a block are correlated.

## Method

### Local CT follower

The follower uses the recent centerline to estimate the tangent by least squares over 16 steps. It samples 24 transverse planes, spaced two voxels apart from −16 through +30 along that tangent. Each plane is 32 × 32. Four projected history locations and four position channels complete the input. Absolute scan coordinates, annotation IDs, masks and distal endpoints are absent from the network input.

A small residual encoder-decoder predicts transverse position distributions at 4, 8, …, 32 voxels ahead. Training uses perturbed directions, shifted centers, noise, mirror and rotation augmentation and both tracing directions. A soft-target cross entropy and a position penalty supervise each valid horizon. A tile is selected in proportion to its number of eligible windows raised to 0.84. The training set has 547,255 overlapping windows, not that many independent fibers.

At inference two orientations are combined. Every 8 steps the expected displacement at the 8-step horizon is multiplied by 1.15, the lateral slope is limited to 0.85 and a new unit-speed direction is computed. Spread includes disagreement between views. The uncertainty statistic for a free tip is the 80th percentile of the 16-step transverse variance plus a quarter of the corresponding 28-step statistic. Thresholds are 8.5 for 64 steps and 7.0 for 128. They were fixed on Scroll 1. Neither uncertainty nor the link cost below is a probability.

### Crossing a break

A measured arm ends at the previous gap. A tip needs at least 12 voxels of support. If fewer than 32 are available, only the far end of the history is padded along its tangent. A spatial index proposes mutually facing tips on different fragments with compatible H/V class, separated by 1.75–96 voxels. See [candidate rules](../fiberpath/candidates.py).

1. **Follow both ways.** Predict once per tip, far enough for the longest candidate and another 12 steps. Estimate a slightly curvature-adjusted span from the chord and tangent agreement. Compare the two opposing paths at 17 positions.
2. **Ask each prediction to explain observed material.** Sample the opposite fragment at 0, 2, …, 12 voxels from its tip. Each prediction has to continue onto that measured arm. The cost uses mean path disagreement, the worse tip miss, late and worst-arm errors, geometry, peak spread and a length penalty. [Exact features](../fiberpath/meet.py) · [Cost and topology](../fiberpath/join.py).
3. **Take a unique mutual choice.** Require a margin over alternatives at both ends. Reject high costs, high variance, invalid headings, out-of-block paths, occupied paths of compatible families, inconsistent components and cycles. Blend the two predictions with a cubic Hermite curve while keeping the measured endpoints fixed.
4. **Inspect or export.** The CLI audit includes the reason for rejection and a selection workflow. The benchmark measures automatic output without manual selection.

| Policy | Maximum cost | Required margin | Maximum peak variance |
|---|---:|---:|---:|
| Precise | 2.5 | 1.1 | 12 |
| Balanced, primary | 3.8 | 0.9 | 18 |
| Explore | 5.4 | 0.5 | 35 |

## Repair comparison

All methods start with the same per-block AFV inference and splines. AFV used 128³ patches, the upstream window placement with half-patch steps, no mirroring, BF16 on CUDA, 60% threshold and the upstream catalog. No fit outside the current block is available. Every output undergoes the same final cleanup with a 45° turn rule, length 100, distance 16 from exterior black and simplification with gap pins preserved.

- `chains` keeps the initial stitched chains without enabling extension. Some bridges are already present.
- `base` uses the pinned upstream AFV extension with threshold 0.90, minimum support 39.5 and radius 40.
- `pr3170` uses [the proposed replacement](https://github.com/ScrollPrize/villa/pull/3170) on the same stack. Its weight file, threshold 0.99 and minimum support 8 replace the respective defaults. Search radius stays 40. Both controls use the checkpoint's default 8.64 µm setting for gap features. This setting is independent of the physical calibration of any particular CT.
- `tangent` ranks pairs geometrically and builds a cubic bridge without using network outputs for acceptance or shape. Features were computed together for all policies, so this is a decision ablation, not a runtime baseline.
- `bilateral` is the earlier two-way rule. It retains a late crossing check with different penalties and no effective variance ceiling. [All policies](../fiberpath/profiles.py) were set before scoring.

The reference implementation uses pinned Python sources from villa with a small SciPy adapter for sampling, connected components and morphology. This is a controlled re-run within this project. The figures differ from the PR's own report because extraction, operating conditions and scoring differ. They must not be substituted for the upstream author's numbers.

### What counts as a bridge?

Each surviving gap in a final curve counts once. Both flanks are independently matched against the nearest resampled manual centerlines. From each gap tip take up to 12 steps of observed material, stopping at the previous gap. Require at least seven samples. At least 75% must be within 4 voxels of the same reference ID with longitudinal progress at least half the sampled span.

- **Unresolved** means one or both flanks cannot be assigned. Sparse labels, errors, ambiguous matches and very short support can all cause this.
- **Different IDs** means the flanks map to different annotation identities. It is a warning for a possible false connection. Two labels could also represent parts of the same real fiber.
- **Supported** requires a shared identity, opposing flank directions, positive progress along that reference, both endpoints within 8 voxels, and the larger of the two directional 95th-percentile nearest-point distances (HD95) at most 4.
- **Same ID, failed** contains every remaining same-identity case. This includes orientation, ordering and shape failures.

The metric measures supported **output** and is sensitive to the number of proposals. The number of all possible true breaks is unknown. To check how this affects actual connectivity we also measure continuous windows below. [All score rows](../results/scores.zip) · [Scorer](../fiberpath/link_truth.py).

### Results by held-out group

| Group | Method | All | Supported | Different | Same, failed | Unknown |
|---|---|---:|---:|---:|---:|---:|
| Scroll 3 | AFV original | 2,048 | 1,614 | 33 | 50 | 351 |
| | AFV + PR 3170 | 3,453 | 2,540 | 90 | 126 | 697 |
| | Balanced | 4,548 | 3,427 | 51 | 134 | 936 |
| Scroll 5 original | AFV original | 999 | 629 | 12 | 43 | 315 |
| | AFV + PR 3170 | 1,392 | 839 | 16 | 58 | 479 |
| | Balanced | 1,912 | 1,162 | 13 | 85 | 652 |
| Scroll 5 additional | AFV original | 545 | 409 | 6 | 20 | 110 |
| | AFV + PR 3170 | 861 | 617 | 15 | 39 | 190 |
| | Balanced | 1,153 | 841 | 11 | 43 | 258 |

On Scroll 3 the share of different IDs among matched cases was 51/3,612 (1.41%) for balanced and 90/2,756 (3.27%) for PR 3170. **Neither fraction estimates the error rate across all bridges.** The unsupported same-ID and unknown counts are material. Geometry alone produced 3,429 supported joins, two more than balanced, but 115 different-ID joins and 1,029 unknowns. The gain from CT verification is most visible in fewer identity disagreements and better long-window coverage. The broad bilateral rule produced 4,365 supported bridges with 109 different IDs and 1,393 unknowns.

### Boundary and search-range effects

The two extension systems have different search radii and boundary rules. Of the 887 extra supported bridges on Scroll 3, 632 were near the block boundary. The advantage shrinks on the interior. This distinction matters for eventual use on large volumes.

| Scroll 3 restriction | Balanced supported | PR 3170 supported |
|---|---:|---:|
| Both endpoints ≥40 voxels from every face | 2,451 | 2,196 |
| Chord ≥20 voxels | 365 | 180 |
| Chord ≥40 voxels | 146 | 0 |
| Interior and chord ≥20 | 265 | 160 |
| Excluding gaps with identical tips already in the input | 3,149 | 2,277 |
| Match radius 3 instead of 4 | 3,080 | 2,277 |
| Match radius 5 instead of 4 | 3,519 | 2,599 |

The zero at 40 follows from the reference search radius. Of the 275 balanced bridges at least 40 voxels long, 146 passed, 44 failed the same-ID checks and 85 were unresolved. No different-ID assignments were observed in that subset. This leaves considerable uncertainty. On the additional Scroll 5 set the interior difference was −1, so an interior improvement did not replicate everywhere. See [all strata](../results/bridges.csv).

**Post hoc common-range check.** Restrict both final outputs to gaps ≤40 with both ends ≥40 from the boundary. The counts on Scroll 3 were 2,338 supported, 41 different, 59 same-ID failures and 520 unknown of 2,958 for balanced. PR 3170 had 2,196, 77, 103 and 581 of 2,957 respectively. This filters the outputs of each method. It does not give the two matchers identical candidate lists. [Per-block counts](../results/common_range.csv).

## Does a single chain span a longer interval?

Starting every 32 steps, place fixed 128- and 256-step windows on each reference. One exported curve must come within 8 of both endpoints. Use the closest samples on that curve and require the intervening arc to cover 80–120% of the target span and HD95 ≤4 in both directions. Count the target window once even if multiple curves qualify. The result measures local continuity, independent of whether a method wrote gap markers.

| Group | Window | Total | Original AFV | PR 3170 | Balanced | Difference vs PR, percentage points |
|---|---:|---:|---:|---:|---:|---:|
| Scroll 3 | 128 | 45,813 | 10,004 | 10,822 | 11,976 | +2.52 |
| | 256 | 30,101 | 3,512 | 3,885 | 4,429 | +1.81 |
| Scroll 5 original | 128 | 17,450 | 4,519 | 4,692 | 5,072 | +2.18 |
| | 256 | 11,178 | 1,769 | 1,877 | 2,057 | +1.61 |
| Scroll 5 additional | 128 | 11,317 | 2,402 | 2,601 | 2,845 | +2.16 |
| | 256 | 5,730 | 698 | 814 | 861 | +0.82 |

**Post hoc whole-chain check.** Using the reference labels, discard an entire curve if even one of its gaps is unresolved or fails any test. Retain curves with no gaps. The 256-step counts then become 3,885 vs 3,443 on Scroll 3, 1,613 vs 1,512 on original Scroll 5 and 706 vs 670 on additional Scroll 5 (balanced vs PR 3170). This audit uses withheld labels. It cannot select good lines in a new scan. [Full diagnostic](../results/strict_windows.csv).

### Variability

We resampled blocks within each group with replacement 10,000 times, drawing the same blocks for both methods (seed 20261230). Counts use sums and rates use pooled numerators and denominators in each draw. The 2.5th and 97.5th percentiles describe within-group sensitivity. The eight Scroll 3 blocks include two with a small overlapping edge (512 × 12 × 12). Treating those as one unit gives seven units and an interval of +631 to +1,091 for the supported-bridge difference, versus +646 to +1,101 with all eight. The 256-step coverage difference was +1.81 points, interval +0.92 to +2.63. These blocks do not support guarantees about other scrolls. [Paired results](../results/paired_intervals.csv).

## Single-end continuation

WebKnossos trees were reduced to the longest geodesic trunk. The longest connected visit to the block was clipped and resampled at unit arc length. A digest of the tile and fiber ID selects orientation. The model sees only the initial 32 steps (33 points) and CT. A pass requires a complete path, HD95 ≤4 and final endpoint error ≤8. The primary horizon was 64. The raw geometry score allows a predicted point to leave the array. The CLI withholds such curves. The [table](../results/continuation.csv) gives crop exits, deployable passes and sensitivity at 3 and 5.

| Group | Steps | Eligible | Straight | Template | FiberPath | Median HD95 |
|---|---:|---:|---:|---:|---:|---:|
| Scroll 5 original | 64 | 1,718 | 47 | 453 | 1,225 | 3.02 |
| | 128 | 1,600 | 1 | 132 | 848 | 3.86 |
| Scroll 3 | 64 | 4,564 | 84 | 1,186 | 2,807 | 3.11 |
| | 128 | 4,036 | 1 | 321 | 1,655 | 4.81 |
| Scroll 5 additional | 64 | 1,784 | 70 | 517 | 1,286 | 2.73 |
| | 128 | 1,457 | 3 | 147 | 812 | 3.57 |

A straight line fits the recent tangent. The template tracks a weighted 15² cross section by local normalized correlation. Its 64-step confidence on legacy tiles uses the longer 128-step run. On Scroll 3 at 64 steps the prespecified uncertainty cutoff retained only 800 of 4,564 cases. Of those 800, 752 passed, including one with a crop exit. The template passed 433 on the same seeds and 373 on its own top 800. Selection limits usefulness. For PHerc1451 the cutoff retained none.

### Stronger neural comparator and modern transfer

The SHA-256 order of `tile/id/single` selects up to 32 eligible seeds per block. The villa single-fiber EMA network uses the published heading estimator and tracing logic. Its reader was adapted to trilinear interpolation of in-memory CT, two CT voxels per tracing grid step. H/V family is inferred from the starting tangent. We evaluated both the 0.7 gate and the relaxed 0 gate while keeping other stops. A stop short of the target is a failure. [Completion counts and common-subset comparisons](../results/neural_subset.csv) are important because default gating is selective.

| Input | Steps | Trials | FiberPath | Public default | Public relaxed |
|---|---:|---:|---:|---:|---:|
| Scroll 5 original | 64 | 192 | 125 | 83 | 95 |
| | 128 | 179 | 80 | 54 | 64 |
| Scroll 3 | 64 | 256 | 168 | 158 | 190 |
| | 128 | 228 | 95 | 109 | 149 |
| Scroll 5 additional | 64 | 288 | 196 | 141 | 178 |
| | 128 | 230 | 120 | 81 | 108 |
| PHerc0139 | 64 | 22 | 18 | 20 | 20 |
| PHerc1451 | 64 | 24 | 13 | 18 | 20 |

For example, on the 178 Scroll 3 seeds the public default model completed at 64 steps, that model passed 158 and FiberPath passed 132. FiberPath has no blanket single-end advantage.

For the recent scans we reserved public entries 2–25 from each source listing. The first entry had been used for format inspection. Two of the 48 reserved records were excluded before inference. We used L2 at 9.596 µm per voxel with a fixed 225³ crop around the last visible seed sample, dividing registered L0 coordinates by four. File-name hashes determined the direction and start. Controls bracket the semi-automatic traces. They are useful agreement targets with their own errors and biases. No modern case entered model training or threshold selection.

## Reproduction material

See [commands](REPRODUCE.md), [sources](../DATA.md), [case-level scores](../results/scores.zip) and [complete configuration](../fiberpath/profiles.py). The demo crop and comparative illustrations were selected after scoring to explain specific successes and failures. The demo clips and selects 16 input segments nearest two tips, so the candidate graph differs from the full-block experiment. All quantitative tables above use the original full blocks.
