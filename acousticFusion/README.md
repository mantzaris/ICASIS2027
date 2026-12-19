# Port of Valencia acoustic fusion study

This project tests the incremental value of vessel traffic summaries when only one, two or four earlier hydrophone recordings are available. The numerical target is the joint digital level in the nominal 63 and 125 Hz bands at the time of a withheld three-second recording. The held-out set comprises 741 targets in 160 disjoint ten-minute blocks on five dates. Scores weight dates equally, then blocks within dates and targets within blocks. The outcome is a digital recording level in dB re full scale.

**Continuing the study on another GPU?** All three feature/label splits, all 28 resumable optimizer checkpoints and their validation-best weights are in Git. A named experiment can fine-tune them, evaluate a new architecture and generate figures without acquiring WAVs or installing TeX. [Experiment quick start and protocol](EXPERIMENTS.md) · [Tensor inventory and checksums](results/studies/865a9d51bcc0a7ad0f33/pretrained/README.md) · [GPU and WAV setup](COLLABORATOR.md)

## Findings on validation and held-out dates

Gain is acoustic-only weighted interval score (WIS) minus fused WIS. With one, two and four earlier clips, gains from adding AIS were +0.047, +0.076 and +0.053 dB over two validation dates. On five held-out dates they reversed to −0.395, −0.312 and −0.214 dB. The acoustic-only flow had the lowest WIS at every held-out budget. Adding AIS increased the primary one-clip WIS from 3.866 to 4.260 dB, a 10.2% worsening. With two clips the scores were 3.516 and 3.828 dB, and with four they were 3.207 and 3.421 dB. One-clip fusion helped on one of five dates. Every leave-one-date and leave-one-consecutive-run comparison favored acoustics alone. [Six-page paper](manuscript/main.pdf) · [Eight-arm results table](results/studies/865a9d51bcc0a7ad0f33/table.csv) · [Paired daily gains](results/studies/865a9d51bcc0a7ad0f33/gains.json)

At one clip, the fused model's nominal 80% intervals covered 59.5% of 63 Hz outcomes and 48.8% of 125 Hz outcomes. The acoustic-only intervals covered 74.4% and 68.1%. At 125 Hz, adding AIS narrowed mean width from 20.12 to 14.53 dB. Persistence scored 3.933 dB with 82.0% and 81.4% coverage. The fused direct-quantile and Student models also outscored the full fused flow. The diffusion fit produced average intervals wider than 2,000 dB in each band. The case study concerns recorded, AIS-positive scenes at one receiver and uses digital full-scale levels. [Calibration and widths](results/studies/865a9d51bcc0a7ad0f33/calibration.csv) · [Joint-event counts by date](results/studies/865a9d51bcc0a7ad0f33/events.json)

Replacing the real traffic panel with a mistimed panel increased the fused model's WIS by 0.260 dB on 733 matched targets. Withholding AIS reduced it by 0.152 dB on 361 outage targets. The primary one-clip gain was −0.395 dB for 741 targets. It was −0.270 dB for 393 targets whose waveform avoided the digital endpoints and +0.015 dB for 213 targets where both recordings avoided them. The last group covers 76 blocks on all five dates. Restricting the sample changes which recordings and blocks contribute. This subset analysis was specified after waveform QC and before test scoring. [Paired controls](results/studies/865a9d51bcc0a7ad0f33/paired-controls.csv) · [Waveform sensitivity](results/studies/865a9d51bcc0a7ad0f33/quality-sensitivity.csv)

The final score, table and manuscript were regenerated. An isolated main archive reproduced the paper, its main results tables and all four figures in PDF, SVG and PNG. [Clean rebuild](results/studies/865a9d51bcc0a7ad0f33/portable-rebuild.json) · [GPU timing and peak memory](results/studies/865a9d51bcc0a7ad0f33/execution.json) · [Progress notes](PROGRESS.md)

## Build the manuscript from its LaTeX sources

Edit the paper in manuscript/main.tex and its bibliography in manuscript/references.bib. The complete source set consists of these two files, the conference's spie.cls and spiebib.bst, and three PDFs under figures/ named support-after-qc.pdf, example-after-qc.pdf and main-result.pdf. Keep the same relative paths when copying the seven files to another directory. With pdfLaTeX, BibTeX and latexmk installed, run the following from the project root.

~~~bash
cd manuscript
latexmk -pdf -halt-on-error main.tex
~~~

This builds main.pdf directly from the seven files. All prose, equations, captions and table definitions are in main.tex. The optional study renderer refreshes only the measured macros and table rows between the marked comments. The paper uses the official SPIE proceedings class and bibliography style with the single-column text area centered on A4. [ICASIS submission instructions](https://icasis.org/Sub.html) · [Official A4 specifications](https://icasis.org/file/ProcSPIETemplate_A4.pdf)

## Original workstation run

Use the original project directory and the Thunderbolt-connected NVIDIA RTX 5000 Ada Generation. The CUDA launcher selects the physical GPU by UUID, even when the laptop GPU has the first visible device ordinal. The workstation has a Python environment with PyTorch 2.10.0+cu128, NumPy and Matplotlib at the path below. The paper uses latexmk, BibTeX, Poppler and the included official SPIE class. The source is confined to acousticFusion on main.

~~~bash
cd /home/meow/Documents/repos/ICASIS2027/acousticFusion
/home/meow/venvs/venv/bin/python scripts/study.py all
~~~

This one command runs a real CUDA probe, analytic equation checks, the manifest audit, selective acquisition, waveform checks, cohort freeze, feature extraction, training, validation selection, prediction, scoring, reconciliation, figure rendering and the clean manuscript build. Repeating it uses checksum-verified artifacts. The hardware probe needs the RTX 5000 Ada listed by nvidia-smi and accessible to PyTorch. To run the checks independently:

~~~bash
/home/meow/venvs/venv/bin/python plan/on_ada.py --check --receipt runs/preflight/ada.json
/home/meow/venvs/venv/bin/python plan/on_ada.py scripts/study.py checks
python3 scripts/study.py status --detail
~~~

## Data

The three small public benchmark ZIPs and general metadata are under data. The UID list comes from the verified PORTIA v2 manifests. The acquisition command fetches only the selected 6,568 members. It uses the bundled member index from the public split ZIP64 directory, validates exact HTTP ranges and checks each member's byte length and CRC. It closes the inventory only after all candidate IDs are accounted for. Cached files must match their SHA-256 receipts. The verified WAVs occupy 10,088,736,992 bytes locally. Every file has four 32-bit PCM channels, a 32 kHz sample rate and 96,000 frames. Network access to Zenodo is required for the remote range reader.

~~~bash
python3 scripts/study.py acquire
~~~

The remote reader batches disjoint byte ranges from the same archive part, validates each Content-Range, and honours a shared request limit and server backoff.

An existing local directory containing all seven published split parts can be passed using --parts-dir. A flat directory of original WAVs can be passed using --audio-dir. Local WAVs are validated against the same archive index. With an already-populated WAV cache from another checkout, pass that checkout's data/audio directory. Public parts are named PORTIA_audio.z01 through PORTIA_audio.z06 and PORTIA_audio.zip. The compressed set is about 74.7 GB. Selective local extraction reads only the requested members. [PORTIA v2](https://zenodo.org/records/21409381)

~~~bash
/home/meow/venvs/venv/bin/python scripts/study.py all --parts-dir /path/to/PORTIA/parts
~~~

## Reproduce the metadata audit

~~~bash
python3 scripts/study.py audit
python3 scripts/check_io.py
/home/meow/venvs/venv/bin/python scripts/study.py metadata-figures
~~~

The audit must reproduce plan/cross_task_blocks.jsonl and plan/portia_cross_task_audit.json byte for byte. results/audit/dates.csv contains each day's candidate support and matched control counts. results/audit/example.csv identifies every clip in the displayed ten-minute block. The once-per-block outage assignment and target-specific wrong-time rotation are recomputed when the post-QC cohort changes. The original conference template archive, published sample, checksums and compiled example are in manuscript/vendor. The sample PDF is named A4 by the publisher but measures US Letter. The paper selects the archive's documented a4paper option and verifies the actual A4 media box.

## Reproduce the measured table and paper

From the acousticFusion directory of a clone, the following commands read the committed lossless forecasts and the separate outcome file, then regenerate the publication figures and six-page manuscript. Use the workstation Python environment described above.

~~~bash
/home/meow/venvs/venv/bin/python plan/on_ada.py scripts/study.py reconcile
/home/meow/venvs/venv/bin/python scripts/study.py render
/home/meow/venvs/venv/bin/python scripts/study.py paper
/home/meow/venvs/venv/bin/python scripts/verify_export.py
~~~

The last command starts with a clean Git archive of main, clears the inline numerical data, and regenerates the figures and PDF from the committed study outputs. It compares the regenerated files with the published versions. It also builds the seven manuscript source files in an empty directory and checks that they produce the same PDF. The full workstation command above reacquires data and fits the models. Add the optional flag `--publish` to that command to commit and push compact milestones to the configured ICASIS2027 main branch.

## Empirical outputs and scope

* runs/acquisition and data/audio hold local source receipts and waveforms. runs/signal-qc holds channel-zero integrity results, canonical signed PCM hashes and per-date flags. A sample at either digital rail flags that clip. A silent clip has all zero channel-zero samples. An RMS level below the daily median by six scaled median absolute deviations flags a low observation, using a 0.5 dB minimum MAD. A daily median displaced from the median daily value by at least 6 dB flags a possible recording-chain or environmental change. These descriptive flags alone do not exclude valid extremes.
* results/cohort/frozen.json identifies usable context and target slots, attrition reasons, nested masks, missing-feed blocks, wrong-time donors and the preselected demonstration target. Dates, blocks, donors and all model settings precede evaluation of held-out levels. All source-specific numerical inputs are explicitly allocated on the selected GPU.
* runs/study contains code- and cohort-keyed fit checkpoints, profiling traces and local tensor prediction shards. The portable per-target files are under results/studies. Training separates context and outcome stores. Prediction reads the held-out context store. Scoring opens the outcome store and checks denominators, source suppression and invariance to a held-out outcome permutation. The three optimization seeds contribute three scores per target for the fitted models. The persistence arm has a single fixed training residual distribution per budget.
* results/studies contains the small publication tables, daily scores, coverage and widths, joint-event diagnostics, matched control differences, hardware records and the independent aggregation check. The summary of gains includes the daily values, leave-one-date-out and leave-one-consecutive-run-out means. The scoring stage reconstructs measured figures from the locked models and saved predictions. The reconciliation stage independently reads the exported per-target forecasts and rejoins labels before rebuilding the table. The final pipeline repeats scoring, reconciliation, rendering and the LaTeX build.
* manuscript/main.tex and manuscript/main.pdf are the paper. The inline measured values, table rows and figures draw their numbers from the saved forecasts and score tables. The study build checks the official class and bibliography style, all six A4 pages, font embedding, references and typesetting overflows.
* The published pretrained directory includes best and final training states, split tensors and preprocessing. New experiment outputs, waveforms, sampled tensors, traces and build scratch are ignored. Commit the small results and manuscript on main after checking the status and sizes of staged files. Source and results have the same acousticFusion prefix. Key execution decisions and outstanding dependencies are in PROGRESS.md.
