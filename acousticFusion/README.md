# Port of Valencia acoustic fusion study

This project tests the incremental value of vessel traffic summaries when only one, two or four earlier hydrophone recordings are available. The numerical target is the joint digital level in the nominal 63 and 125 Hz bands at the time of a withheld three-second recording. The current six-page paper reports the completed manifest study. The status command indicates whether an empirical run has produced measured predictions.

To restore the checkpoint into the requested checkout, run the whole study on the physical GPU, and push compact milestones to GitHub on main, use this command from a network-enabled workstation terminal. The script can also be launched from the original checkout after import.

~~~bash
bash /home/meow/Documents/Codex/2026-12-10/new-chat-2/ICASIS2027/acousticFusion/scripts/resume_on_workstation.sh
~~~

## Workstation run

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

The three small public benchmark ZIPs and general metadata are under data. The UID list comes from the verified PORTIA v2 manifests. The optional download command fetches only the selected 6,568 members. It reads the public split ZIP64 directory, validates exact HTTP ranges and checks each member's byte length and CRC. It closes the inventory only after all candidate IDs are accounted for. Cached files must match their SHA-256 receipts. The expected local WAV footprint is about 10.1 GB if all selected files are four-channel PCM32. Network access to Zenodo is required for the remote range reader.

~~~bash
python3 scripts/study.py acquire
~~~

An existing local directory containing all seven published split parts can be passed using --parts-dir. A flat directory of original WAVs can be passed using --audio-dir. Local WAVs are validated against the same archive index. With an already-populated WAV cache from another checkout, pass that checkout's data/audio directory. Public parts are named PORTIA_audio.z01 through PORTIA_audio.z06 and PORTIA_audio.zip. The compressed set is about 74.7 GB. Selective local extraction reads only the requested members. [PORTIA v2](https://zenodo.org/records/21409381)

~~~bash
/home/meow/venvs/venv/bin/python scripts/study.py all --parts-dir /path/to/PORTIA/parts
~~~

## Reproduce the completed feasibility analysis

~~~bash
python3 scripts/study.py audit
python3 scripts/check_io.py
/home/meow/venvs/venv/bin/python scripts/study.py metadata-figures
python3 scripts/study.py paper
~~~

The audit must reproduce plan/cross_task_blocks.jsonl and plan/portia_cross_task_audit.json byte for byte. results/audit/dates.csv contains each day's candidate support and matched control counts. results/audit/example.csv identifies every clip in the displayed ten-minute block. The once-per-block outage assignment and target-specific wrong-time rotation are recomputed when the post-QC cohort changes. The original conference template archive, published sample, checksums and compiled example are in manuscript/vendor. The sample PDF is named A4 by the publisher but measures US Letter. The paper selects the archive's documented a4paper option and verifies the actual A4 media box.

## Empirical outputs and scope

* runs/acquisition and data/audio hold local source receipts and waveforms. runs/signal-qc holds channel-zero integrity results, canonical signed PCM hashes and per-date flags. A sample at either digital rail flags that clip. A silent clip has all zero channel-zero samples. An RMS level below the daily median by six scaled median absolute deviations flags a low observation, using a 0.5 dB minimum MAD. A daily median displaced from the median daily value by at least 6 dB flags a possible recording-chain or environmental change. These descriptive flags alone do not exclude valid extremes.
* results/cohort/frozen.json identifies usable context and target slots, attrition reasons, nested masks, missing-feed blocks, wrong-time donors and the preselected demonstration target. Dates, blocks, donors and all model settings precede evaluation of held-out levels. All source-specific numerical inputs are explicitly allocated on the selected GPU.
* runs/study contains code- and cohort-keyed fit checkpoints, profiling traces, test predictions and compressed per-target exports. Training separates context and outcome stores. Prediction reads the held-out context store. Scoring opens the outcome store and checks denominators, source suppression and invariance to a held-out outcome permutation. The three optimization seeds contribute three scores per target for the fitted models. The persistence arm has a single fixed training residual distribution per budget.
* results/studies contains the small publication tables, daily scores, coverage and widths, joint-event diagnostics, matched control differences, hardware records and the independent aggregation check. The summary of gains includes the daily values, leave-one-date-out and leave-one-consecutive-run-out means. The scoring stage reconstructs measured figures from the locked models and saved predictions. The reconciliation stage independently reads the exported per-target forecasts and rejoins labels before rebuilding the table. The final pipeline repeats scoring, reconciliation, rendering and the LaTeX build.
* manuscript/main.tex and manuscript/main.pdf are the paper. The feasibility version explicitly labels all reported numbers as pre-waveform support. A successful empirical run writes the measured table, figures and interpretation into the same LaTeX source. Recheck pagination and language after the actual run.
* The repository ignores native WAVs, model checkpoints, sampled tensors, traces and build scratch. Commit the small results and manuscript on main after checking the status and sizes of staged files. Source and results have the same acousticFusion prefix. Key execution decisions and outstanding dependencies are in PROGRESS.md.

## Recover the checkpoint in the original checkout

If this project was built in a separate writable session, run its scripts/import_checkpoint.py from a normal local terminal. The importer verifies the remote and branch, fetches only main, checks file content and copies missing files. It stops before changing working files that differ from the incoming version. It preserves unrelated untracked files and uses a fast-forward history check. Use --source for a main-only Git bundle, or omit it to import from the staging checkout that contains the script.

~~~bash
python3 /home/meow/Documents/Codex/2026-12-10/new-chat-2/ICASIS2027/acousticFusion/scripts/import_checkpoint.py --repo /home/meow/Documents/repos/ICASIS2027
git -C /home/meow/Documents/repos/ICASIS2027 push -u origin main
~~~
