# FiberPath

**Repair broken papyrus fibers in 3D CT, check both tracing directions, and send only the connections you trust to VC3D.**

A line ending near another line can mean a break in one fiber or a jump to the next sheet. FiberPath follows the CT from both ends, crosses the proposed gap and tests whether each prediction keeps following the observed fragment on the far side. It also checks for competing partners, obstructions and cycles. An offline viewer lets you inspect the two predictions separately.

On **all eight held-out Scroll 3 blocks**, FiberPath recovered more annotation-supported bridges and made fewer different-ID connections than our matched run of [AFV with PR 3170](https://github.com/ScrollPrize/villa/pull/3170). The number of unresolved bridges also increased. This is a fiber connectivity result on real CT from EduceLab-Scrolls and the Vesuvius Challenge. Text recovery and whole-scroll unwrapping remain untested.

[Try the tool](#try-the-tool) · [Use your own CT](docs/USAGE.md) · [Methods and limitations](docs/EXPERIMENTS.md) · [Reproduce](docs/REPRODUCE.md) · [Data and licenses](DATA.md)

![The same four real CT sections with reference annotations, AFV, PR 3170 and FiberPath outputs](figures/repairs.png)

*After final cleanup. A missing short fragment may have been dropped by the common minimum-length rule. Each column uses the same CT plane and the same display filter. These examples were chosen after scoring. See the [missed and incorrect connections](figures/limits.png) and [exact cases](figures/cases.csv).*

## Try the tool

From a checkout of this repository in a Python 3.11 or 3.12 environment, run the following commands. The 5.2 MB model and 160³ Scroll 3 crop are included. No account, GPU, server or separate dataset download is needed for the demo.

```bash
python -m pip install -r requirements.txt
python -m fiberpath demo --device cpu -o demo
```

Open **`demo/review.html`** in a browser. The demonstration starts with 16 real AFV fragments. On the tested CPU and GPU runs, 4 connections survived out of 20 candidate pairs. Link 1 crosses an 82.8-voxel break. Press **D** to compare the predictions before blending, **O** to hide paths and the arrow keys to browse. Use **A** to approve or **X** to omit. Save your selection and move the downloaded JSON to the working directory.

```bash
python -m fiberpath approve demo fiberpath-selection.json -o checked
```

Only approved new bridges appear in `checked/proposals/`. With the official [villa object tools](https://github.com/ScrollPrize/villa/tree/521da2e0150349d3cbff46c549b5cec9ed479a37/vc_object_store) installed, `python -m fiberpath store checked -o checked.vcobj` builds a new, isolated object store. The demo has its own illustrative volume identifier. Keep it separate from production annotations.

![Local review showing two independent CT predictions across the demo gap](figures/review.png)

### Use it in a tracing workflow

| Starting material | Command | Output |
|---|---|---|
| A CT zone with detected fragments or unbranched VC3D lines | `repair` | Joined lines, a candidate audit and an offline review queue |
| CT alone, with the optional AFV dependencies | `detect` | Initial fragments, reviewable joins and cleaned automatic fiber objects |
| One or more measured lines | `extend` | A 64- or 128-step continuation, with uncertainty and crop checks |
| A review selection | `approve` | New chains built only from the selected links and their input fragments |
| Selected geometry | `store` | A separate native `.vcobj` database via `vc_object_ingest` |

The tool reads local OME-Zarr, 3D TIFF and NumPy arrays, exchanges geometry in VC3D v4 JSON and leaves original files untouched. Read the [coordinate and integration guide](docs/USAGE.md) before using it with a real volume.

### Inspect a complete benchmark block

The [archived curves](results/curves.zip) contain all **7,872 cleaned lines from 23 CT blocks** under the balanced policy. You can inspect the actual predictions behind the tables without running the detector or downloading the full dataset.

```bash
python tools/export.py --list
python tools/export.py --tile s3_00994_00494_01994_512 -o block
python -m fiberpath store block -o block.vcobj
```

The first two commands work with the basic Python dependencies. The last uses the official importer. The example block exports 583 lines. Match trace 564 and gap 1 in `block/chains.csv` to the first image row. These unreviewed lines use the original dataset frame. In [integration checks](docs/USAGE.md#test-the-integration), villa's spiral-fitting input stage loaded all 7,872 curves and 720,393 points with exact agreement at float32 precision.

## What improved?

The primary repair comparison uses eight 512³ blocks of Scroll 3. The detector, input fragments, CT, final cleanup and scoring are shared. Each row accounts for **every bridge in the final output**, including surviving joins from the input chains. Supported means that both flanks match the same reference fiber in the right order **and** the bridge passes the 3D shape and endpoint tests. Unassigned cases never count as successes.

| Method | Exported | Supported | Different IDs | Same ID, failed | Unresolved |
|---|---:|---:|---:|---:|---:|
| AFV without extension | 277 | 223 | 10 | 3 | 41 |
| AFV + original extension | 2,048 | 1,614 | 33 | 50 | 351 |
| AFV + PR 3170 | 3,453 | 2,540 | 90 | 126 | 697 |
| Geometry-only pairing | 4,648 | 3,429 | 115 | 75 | 1,029 |
| FiberPath precise | 3,151 | 2,545 | 25 | 48 | 533 |
| **FiberPath balanced** | **4,548** | **3,427** | **51** | **134** | **936** |
| FiberPath explore | 5,891 | 4,169 | 93 | 216 | 1,413 |

Against the proposed AFV update, balanced recovered **887 additional supported bridges (+34.9%)** and produced 39 fewer different-ID joins. The 95% paired block bootstrap intervals for those differences were +646 to +1,101 and −45 to −33. The 239 additional unresolved cases warrant caution. The precise setting achieved similar supported yield to PR 3170 with 25 different-ID joins and 533 unresolved. Original AFV made fewer total different-ID joins than balanced while recovering substantially fewer supported bridges.

![Bridge counts and different-ID joins paired across every Scroll 3 block](figures/blocks.png)

**Does a longer stretch stay on one annotated fiber?** A single output curve recovered 4,429 of 30,101 overlapping 256-voxel intervals on Scroll 3, versus 3,885 for PR 3170 and 3,512 for original AFV. Coverage is still only 14.7%. Long connections often fail. The [two Scroll 5 sets](docs/EXPERIMENTS.md) also improved on this test. The external detectors and comparators may have seen some of those data.

![A comparison of 256-voxel interval coverage across three held-out groups](figures/coverage.png)

### Where it fails

Neighboring fibers can look nearly identical. A pair of mutually consistent predictions can still cross a sheet. Longer gaps can have the right endpoints yet take the wrong route. The last row below shows a connection recovered by PR 3170 that FiberPath missed. **Review proposed geometry before using it as a constraint.**

![Different identities, a shape failure, missing labels and a connection that the reference method recovered](figures/limits.png)

The follower was trained from scratch on eight Scroll 1 blocks. In the separate single-end task it beat a straight line and a local template, but the public neural tracer with its confidence gate relaxed was better on Scroll 3 and both recent scan samples. Use the [single-fiber comparison](results/neural_subset.csv) when choosing a method. The strongest evidence here is for **repair between two observed fragments**.

## Check the numbers

```bash
python tools/recount.py
```

This needs only Python 3.11+ and the files in this repository. It checks the frozen source files, weights and [case-level tables](results/scores.zip), then recomputes the main totals from saved scores. [Full inference and training instructions](docs/REPRODUCE.md) explain how to restart from public CT and annotations.

- [Results by block](results/bridges_by_tile.csv) · [Matching-radius sensitivity](results/bridges.csv) · [Continuity](results/coverage.csv) · [Paired intervals](results/paired_intervals.csv)
- [Protocol, controls and assumptions](docs/EXPERIMENTS.md) · [Prediction manifest](results/sealed.json) · [Training configuration](results/training.json) · [Training log](results/loss.jsonl)
- [EduceLab-Scrolls, Vesuvius Challenge and upstream credits](DATA.md)

Original code and documentation are [MIT licensed](LICENSE). Model weights, CT-derived images and example data are [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). This independent contribution used substantial AI assistance for development, execution, analysis and writing.
