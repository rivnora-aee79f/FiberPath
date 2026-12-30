# Reproduce the study

To run a small example first, follow the [usage guide](USAGE.md). For the experiments, work from a **fresh checkout** in an environment separate from any installed villa source tree. Use Python 3.12, a modern curl executable, PyTorch with CUDA and BF16 support, and the [research dependencies](../requirements-research.txt). The main run used a single 8 GiB NVIDIA laptop GPU and 32 GiB of system memory. Keep enough free disk space for intermediate volumes and trial files (allow at least 40 GiB). Long downloads or interruptions can be retried. Check [data and software terms](../DATA.md) first.

## Set up the comparison data

```bash
python -m pip install -r requirements-research.txt
python -m pytest -q tests
python -m fiberpath.retrieve archive s1 s3 s5
python -m fiberpath.reference setup
python -m fiberpath.single setup
python -m fiberpath.transfer
```

The first download group retrieves the public skeleton archive plus additional CT/NML pairs. The next two commands download the pinned reference sources and model weights. The last command collects only local L2 crops from the newer reconstructions. It should report **46 of 48**. `PHerc0139_08` was too short and `PHerc0139_25` lacked the required L0 binding. If an upstream file becomes unavailable, record missing inputs and compare the resulting subset explicitly. Never substitute another sample.

## Run from the released weights

```bash
python -m fiberpath.reference_batch blind scroll3 more5
python -m fiberpath.experiment materialize
python -m fiberpath.experiment simple
python -m fiberpath.experiment follow
python -m fiberpath.experiment links
NVIDIA_TF32_OVERRIDE=0 python -m fiberpath.single predict
python -m fiberpath.experiment seal --extra
python -m fiberpath.experiment score
python -m fiberpath.single score
python -m fiberpath.report
```

Commands above use a POSIX shell. In PowerShell run `$env:NVIDIA_TF32_OVERRIDE='0'` for the single-tracer comparator only and restore the previous value afterwards. The reader uses an affine grid. Disabling TF32 reduced the maximum sampled intensity discrepancy against the CPU implementation from 4.449 to about 0.002 on synthetic uint8 data. Limit OpenMP, MKL and Numba to four threads and OpenBLAS to one for a machine like the one used here. The three inference stages can use `--resume` after an interruption with the same configuration. `single predict` resumes complete tiles automatically. Use a new `--name` throughout the trial stages for another run.

`local/trials/december/` holds the outputs. `inputs.json` records the seed files. `predictions/` and `comparator/` hold label-free predictions. `sealed.json` binds them to inputs, source digests and model hashes. Scoring verifies this file and writes per-tile cases in `scores/`. `tables/` holds the compact reports. Keep outputs and local caches in their original folders. Use a new checkout if changing upstream methods or data. Transfer metadata, training logs and timing fields can differ across platforms. Fresh runs have their own seal. Compare per-tile outcomes, not the hash of the entire run. Minor numerical differences near decision boundaries are expected.

To run only on the 23 legacy blocks, omit `fiberpath.transfer` and add `--groups blind scroll3 more5` to each `fiberpath.experiment` command. The single-tracer and reporting commands read the saved group list. The demo needs none of these downloads.

## Rebuild the extra analyses, figures and tutorial

Run these from the root after scoring the default `december` trial. They use the local CT, detector outputs and trial files.

```bash
python tools/strict.py
python tools/make_figures.py --out new-figures
python tools/overview.py --out new-figures
python -m fiberpath.example new-example
```

The first step rebuilds the two post hoc checks in the trial's tables folder. The next two write four figures and the CT case list. These illustrative cases use the saved trace and gap indices from our inference run. If a new GPU run changes the ordering, check the identifiers and locations before comparing panels. The final command recreates the 16-fragment example from the source CT and initial AFV chains. The interface screenshot in the README was taken by opening the demo review locally and pressing D.

## Train from the published annotations

Only the original archive and added Scroll 1 tiles are required for training. No detector or other model initializes the network.

```bash
python -m fiberpath.retrieve archive s1
python -m fiberpath.train --name rerun --fit full1 --device cuda --seed 34077 --steps 80000 --width 48 --batch 56 --lr 0.00115 --sample-power 0.84 --checkpoint 20000 --pause 0.12
```

The 547,255 overlapping training windows come from eight Scroll 1 tiles. The released checkpoint is the final iteration. A retrained network can be evaluated by supplying `--model local/fits/rerun/net80000.safetensors` to **both** `follow` and `links` in a new run. The model reader uses safetensors. The packaged checkpoint SHA-256 is `6cc6ec4ce1249a3d04325600b367e73c9a01b7f63f80185353c35c53b5e4e3ae`. Training is stochastic and a seed does not guarantee byte-identical CUDA results.

## Environment used for the numerical study

Python 3.12.14, PyTorch 2.9.1+cu128, NumPy 2.3.5, SciPy 1.18.1, safetensors 0.8.0, tifffile 2026.12.12, imagecodecs 2026.11.11, Pillow 13.0.0, scikit-image 0.26.0, dynamic-network-architectures 0.4.5, pandas 3.0.1, Numba 0.68.1, Zarr 2.18.7, numcodecs 0.15.1.

The commands download public files with HTTPS and check fixed digests for the main archives, additional CT and NML pairs, comparator models and comparator code. The separate modern transfer check verifies bindings, sizes and grid metadata and records local digests for the resulting crops. No upload, real-name account or paid service is needed.
