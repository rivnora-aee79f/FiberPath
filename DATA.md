# Data, attribution and license scope

[MIT](LICENSE) covers the original FiberPath program and its written documentation. The bundled CT crop, fragment geometry, CT-based figures and the released model weights are provided for noncommercial use under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See the [data provider's license and citation instructions](https://scrollprize.org/data). Original scans, annotations and third-party weights remain subject to their providers' respective terms. No endorsement by a data provider or by the Vesuvius Challenge is implied.

## Sources

Data used in this project were obtained from the **EduceLab-Scrolls** dataset and Vesuvius Challenge releases. Legacy Scrolls 1 and 3 are from EduceLab/The University of Kentucky. Scroll 5, PHerc0139 and PHerc1451 are credited to the Vesuvius Challenge. All underlying CT and annotation sources are public.

- Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., & Seales, W. B. (2023). *EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT*. [doi:10.48550/arXiv.2304.02084](https://doi.org/10.48550/arXiv.2304.02084).
- Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. *Vesuvius Challenge – CT Scans of Herculaneum Papyri*. [Vesuvius Challenge](https://scrollprize.org/data).
- [Curated datasets](https://scrollprize.org/data_datasets) and [public fiber skeletons](https://dl.ash2txt.org/datasets/fiber-skeletons/) provided by the project and its annotators. The input archive contains the original annotated blocks. Only distinct locations from Dataset004 are added. See [file names](fiberpath/extra_sources.json), [digests](fiberpath/extra_sha256.json) and [archive digest](fiberpath/data.py).
- [Published spiral fibers](https://huggingface.co/buckets/scrollprize/datasets) and their registered [open CT scans](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/), [file list](fiberpath/transfer_sources.json). These are used solely for the separate transfer check. No annotation authorship fields are included.

We clipped and resampled centerlines, extracted a small uint8 CT example, derived fragment geometry, added visual overlays and trained a new local follower on Scroll 1. The example and images are derivative illustrations. Their overlays are predictions and reference annotations separately identified in the captions. The archived curves in `results/curves.zip` are automatic AFV detections joined with FiberPath and cleaned using the villa code. They and the distributed data tables are also offered under CC BY-NC 4.0. No text transcriptions are included.

## Other software and checkpoints

The optional experiments download upstream packages and weights to local working folders. The source and model digests are recorded in [reference_manifest.json](fiberpath/reference_manifest.json) and [single.json](fiberpath/single.json). Inspect the upstream terms before use or redistribution.

- [ScrollPrize/villa](https://github.com/ScrollPrize/villa/tree/521da2e0150349d3cbff46c549b5cec9ed479a37), including AFV, its gap model, neural tracing and the VC3D object tools. Copyright © 2024 Vesuvius Challenge. [MIT notice](docs/VILLA-LICENSE.txt).
- [Qualzz20/afv_fiber_9um](https://huggingface.co/Qualzz20/afv_fiber_9um) for initial fragments, [silvermanr3578's proposed AFV extension update](https://github.com/ScrollPrize/villa/pull/3170) for a separate reference, and [scrollprize/fiber_single_small](https://huggingface.co/scrollprize/fiber_single_small) with its heading model for a single-fiber comparison.
- Original components released here are the CT follower and its weights, two-sided joining logic, VC3D exchange and local review workflow, evaluation code and reproduction materials. Third-party detector and comparator weights are not redistributed in this repository.

The project used substantial AI assistance for implementation, experiment execution, analysis and documentation. All figures use numerical results or real CT samples. No human annotation campaign or external reviewer assessment is claimed.
