# Using FiberPath with VC3D

Start from a CT block and a handful of broken fiber lines. Each proposal can be inspected against the underlying CT before it enters another store. Keep the original volume and annotations in place. All commands below create new paths and refuse to overwrite existing ones.

## First run

Use a fresh Python 3.11 or 3.12 environment in the repository root. Install [PyTorch](https://pytorch.org/get-started/locally/) for the intended CPU or CUDA device first if your platform needs a particular wheel.

```bash
python -m pip install -r requirements.txt
python -m fiberpath demo --device cpu -o demo
```

Open `demo/review.html` locally. After installation, the demo, `repair`, `extend` and `approve` need no network. No server is involved. The HTML contains the review patches, so treat it as a copy of the source image data.

1. Start with the overlay off (**O**). Follow a bright or dark ridge through the gap in the two perpendicular sections. Move through nearby depths. A feature disappearing behind another fiber is a reason to inspect the second view.
2. Switch the overlay on. Press **D** to compare the left and right continuations before blending. Each should reach into the measured fragment on the far side. Look for motion onto a neighboring layer, an improbable turn, or loss of support near a boundary. Colored paths are projections into a fixed frame. In each of the five transverse sections the center follows the proposed line.
3. Choose **Approve** (**A**) only when satisfied. Use **Omit** (**X**) or leave the rest unmarked. Use the arrow keys to change proposals. **Save selection** writes `fiberpath-selection.json` to your downloads folder. Copy it into the repository root for the next command.

```bash
python -m fiberpath approve demo fiberpath-selection.json -o checked
```

The selection is tied to the exact plan by a SHA-256 digest. A selection from a different run can fail even on the same inputs, since GPU and CPU coordinates can differ slightly. Approval reconstructs the chains from the original fragments plus **only the chosen new links**. Pre-existing gaps in an input chain stay in that chain. No annotation in the original store changes.

## Bring a scan and two or more fragments

The following names and coordinates illustrate a crop. Use the volume ID and coordinates from your own data. The native identifier should match the CT reconstruction, including the correct scan when multiple versions exist.

```bash
python -m pip install -r requirements-research.txt
python -m fiberpath repair scan.zarr fragments/ --level 2 --offset 1100 850 2400 --size 384 384 384 --volume-id 20260102150214 --profile precise --review 100 -o candidates
```

| Input | Convention |
|---|---|
| Array or stack | Grayscale uint8 Z,Y,X. Use an isotropic grid near the training scale (roughly 8–10 µm). For other types supply an explicit linear intensity window, e.g. `--window 1000 5000` for a suitable uint16 scan. |
| Zarr | Local 3-D Zarr v2 array or OME-Zarr group. Use the group root with `--level`. The scale comes from multiscale metadata when available, otherwise 2 raised to the level. Pass `--scale` for a different isotropic factor. Use registered, untranslated grids. |
| Crop | All CLI triples use X Y Z. `--offset` and `--size` are in **selected level** voxels. `--origin` is the L0 location of file voxel (0,0,0) before applying the offset. A local point p exports to `origin + scale * (offset + p)`. |
| Fragments | One VC3D fiber JSON object per file, in native L0 XYZ. Use a single file or a folder of files. If two or more controls are supplied, only the line between the first and last controls is used. Only unbranched lines are accepted for repair. The tool reads geometry and H/V class. |
| AFV input | A FiberPath `fragments.npz` archive stores **local crop XYZ** with lengths, family and existing gap indices. Supply the identical CT crop, level and binding on reuse. |
| Output | Fresh `vc3d_fiber` v4 objects with a deterministic UUID, geometry, control pins, tags and optional H/V classification. These objects omit editing history, labels, authorship and branch relationships. |

Choose a crop containing the **entire** fragment set. Leave margin for image context around the tips. A border warning or an empty result often indicates an origin, scale or axis error. A large compressed TIFF may require decoding the full stack before cropping. Zarr and memory-mapped NumPy support bounded reads. Use 256³ or 512³ zones for initial experiments.

### Inspect the result

- `candidates.csv` lists one row per candidate surviving the initial geometric filter. Fragments are numbered from 1 in sorted file order. Side 0 is the first point, side 1 the last. Blank margins can mean there was no runner-up. Lower cost is preferable. Costs and uncertainty are ranking scores, not calibrated probabilities.
- `chains.csv` connects exported UUIDs to input fragments, traversal order (F or R), link IDs and zero-based inclusive gap endpoints. By default only newly merged chains are written. `--include-unchanged` also writes untouched geometry.
- `proposals/` contains suggested geometry. `summary.json` and `plan.json` identify its provenance. `review.html` appears when there are suggestions and `--review` is positive. The default limit is 24, longest gaps first. Increase it to see every suggestion. An unshown link cannot be approved through the viewer.
- Start with `precise` for fewer proposals, `balanced` for the main benchmark configuration, or `explore` to inspect more candidates. Require human review before treating any bridge as an unwrapping constraint.

## Continue one end

```bash
python -m fiberpath extend block.npy short-line.json --origin 1000 2000 3000 --scale 1 --steps 64 --include-uncertain -o continued
```

The last 32 voxels of measured line lead to a 64- or 128-step prediction. Use `--reverse` for the opposite end. Predictions leaving the block are withheld. The audit in `extensions.csv` distinguishes short, out-of-bounds and uncertain cases. `--include-uncertain` saves uncertain paths separately in `review_only/`. The continuation gallery is for inspection only. Selection and reassembly are specific to repair.

## Start with CT alone

The optional [AFV detector](https://huggingface.co/Qualzz20/afv_fiber_9um) and [villa](https://github.com/ScrollPrize/villa) spline extraction require the research dependencies, `curl` and a one-time download. This setup also fetches the small reference gap models for benchmarking. Inspect [the pinned sources](../fiberpath/reference_manifest.json) first.

```bash
python -m fiberpath.reference setup
python -m fiberpath detect block.tif --origin 1000 2000 3000 --volume-id 20260102150214 --device cuda --review 150 -o auto
```

Use a zone with 128 to 512 voxels on every axis. `auto/fragments.npz` contains the initial chains. `auto/unfiltered/` holds the pre-cleanup repair, its link decisions and the selection workflow. `auto/proposals/` includes the automatic post-cleanup geometry, including surviving unmodified fibers. Cleanup uses a 45° split, minimum length 100 and an exterior-black distance of 16. `--min-length` changes the cutoff. To accept just a few links, use `approve auto/unfiltered selection.json -o chosen`. That output preserves the selected raw geometry without automatic cleanup. The benchmark uses the cleaned automatic result.

## Create a native object store

Build `vc_object_ingest` from [the tested villa revision](https://github.com/ScrollPrize/villa/tree/521da2e0150349d3cbff46c549b5cec9ed479a37). Place the executable on PATH or provide `--ingest`. Use a real matching volume ID and the correct L0 origin. The bundled example has a local demonstration binding and must stay separate from real annotation stores.

```bash
python -m fiberpath store checked -o checked.vcobj
```

This copies `checked/proposals/*.json` into a temporary input folder and calls the official importer. It creates a separate store with scale factor 1 and author tag `FiberPath`. The destination must be new on a filesystem supporting hard links. Load the result separately and check registration with the intended CT before using any line. Never import overlapping suggestions and their source fragments as independent constraints.

### Use a different reference volume

A store declares the number of **stored coordinates per reference voxel**. By default the reference is the source L0 volume and the factor is 1. If and only if the target is a registered coarser reconstruction with the identical origin and axes, specify its volume ID and the number of L0 voxels per reference voxel. For a fourfold downsampled target, for example, use the following.

```bash
python -m fiberpath store checked --reference fit-volume-id 4 -o checked-fit.vcobj
```

The stored points remain in L0 units. Only the coordinate declaration and object IDs change. Do not combine this factor with an additional fit-level downsampling unless both scale changes really apply. For a fit that simply uses level 2 of the same volume, keep the original binding and set the fit level in villa. A shift, rotation or nonlinear change of reconstruction requires registration before import.

### Inspect the supplied automatic outputs

`tools/export.py` verifies each selected block against the pre-scoring prediction manifest. Use `--list` to see the tile keys, `--tile KEY -o block` for one, or `--all -o blocks` for one directory per block. Traces in this archive are zero-indexed to match the scoring tables. The returned `chains.csv` lists raw inclusive gap index pairs, and the JSON files preserve the gap endpoints as control pins. The data come from the cleaned automated outputs. There is no manual approval step in these archived predictions.

The NPZ files use local XYZ arrays. Export adds the XYZ origin encoded in the tile name and assigns `s3-dataset-only` or `s5-dataset-only` as an isolated reference. These names do not imply registration to any newer scans. Do not use archived predictions as ground truth. Do not merge overlapping test blocks indiscriminately.

## Test the integration

With both official C++ executables on PATH the check below creates a temporary store, imports all proposed fibers, exports each UUID to a fresh JSON file and compares its point lists and controls.

```bash
python tools/check_native.py demo
python tools/check_native.py demo --reference separate-fit 4
```

Both runs preserved all 1,054 line points from the four demo curves exactly, as did a separate one-link selection with 279 line points. To check real downstream loading, use an environment with villa's `vc_object_store` Python module and spiral-fitting dependencies. The second argument below is the trusted `spiral-fitting` source directory at the tested revision.

```bash
python tools/check_spiral.py demo /path/to/villa/spiral-fitting
```

This opens each new store read-only and calls the upstream `object_store_inputs.read_snapshot` and `materialize_fibers` with empty patch inputs. The demo returned 1,054 points in all three coordinate tests. With a minimum point spacing of four fit voxels, it kept 126 points at L0 and 34 at both fourfold settings. Maximum coordinate error was below 0.00014 fit voxel. This tests the input stage only. It does not demonstrate a better optimized spiral, patch attachments or text recovery.

We also loaded the entire balanced archive through the same input stage, one isolated store per block at L0. To repeat, run the first command in the FiberPath environment and the second in the villa environment.

```bash
python tools/export.py --all -o blocks
python tools/check_spiral.py blocks /path/to/villa/spiral-fitting --all-blocks
```

| L0 inputs | Blocks | Curves | All points | Points at spacing 4 |
|---|---:|---:|---:|---:|
| Scroll 3 | 8 | 4,711 | 434,021 | 181,100 |
| Scroll 5 | 15 | 3,161 | 286,372 | 133,915 |
| Combined | 23 | 7,872 | 720,393 | 315,015 |

No curve was lost. All XYZ coordinates equaled the original coordinates rounded to the upstream fit frame's float32 precision. The corresponding ZYX arrays matched the axis reversal exactly. Compared with the original double-precision coordinates, the largest Euclidean difference was 0.001024 voxel near Z = 17,000. The test checks coordinate transport and sampling, not whether the underlying proposals are correct.

The checks used the upstream C++ tools and nanobind module built on Linux from [villa 521da2e](https://github.com/ScrollPrize/villa/tree/521da2e0150349d3cbff46c549b5cec9ed479a37). The optional native bindings and the Python environment for villa are separate from the basic FiberPath requirements.

For [the experiments](EXPERIMENTS.md), inference is split from scoring. Normal use never needs the withheld annotations.
