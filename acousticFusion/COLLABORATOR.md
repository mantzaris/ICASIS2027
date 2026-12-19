# Continue the Valencia acoustic fusion study

The quickest way to try the models on your RTX is to pull `main`, select your GPU, and run the two forecast commands below. The published weights, training preprocessing and all 741 held-out contexts come with an ordinary Git clone. Download waveforms when you want to change the acoustic features, examine the audio, or rerun training from the raw recordings.

| What you want to do | What you need | Entry point |
| --- | --- | --- |
| Read results or analyze saved predictions | Git and a CSV/XZ reader | [Eight-arm table](results/studies/865a9d51bcc0a7ad0f33/table.csv), [per-target forecasts](results/studies/865a9d51bcc0a7ad0f33/forecasts), [observations](results/studies/865a9d51bcc0a7ad0f33/observations.csv) |
| Generate forecasts with the published fits | CUDA-enabled PyTorch and one supported NVIDIA GPU | `scripts/predict_pretrained.py` through the launcher |
| Inspect waveforms or change the acoustic measurements | Python and about 10.1 GB for the WAVs | `python scripts/study.py acquire` |
| Refit the models and regenerate the paper | WAVs, CUDA, plotting and TeX tools | `python scripts/study.py all` in a separate working copy |
| Edit and build the paper | pdfLaTeX, BibTeX and latexmk | From `manuscript/`, run `latexmk -pdf -halt-on-error main.tex` |

## Set up the checkout and select your RTX

From your existing ICASIS2027 checkout, run `git switch main` and `git pull --ff-only origin main`, then `cd acousticFusion`. For a new checkout, use the following. All subsequent commands start in `acousticFusion/`.

```bash
git clone --branch main https://github.com/mantzaris/ICASIS2027.git
cd ICASIS2027/acousticFusion
```

The tested environment was Linux, Python 3.12.3, PyTorch 2.10.0 with CUDA 12.8, and NVIDIA driver 590.48.01. The study runner uses POSIX file locking. On Windows, use a Linux environment with working NVIDIA GPU access, such as WSL2. Test the driver with `nvidia-smi -L` in the same environment that runs Python. To recreate the Python environment, run:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy==2.2.3 matplotlib==3.10.0
nvidia-smi -L
```

Copy the **full GPU UUID** beside your RTX into the command below. The launcher accepts the original workstation GPU by default. The environment variable selects another physical device for the preflight, child processes and full study runner. A successful probe prints your GPU name, UUID, available device memory, driver and PyTorch build, and verifies a CUDA FFT and matrix gradient. The selected device becomes logical `cuda:0` even if its system index is 1.

```bash
export ACOUSTIC_FUSION_GPU='GPU-REPLACE-WITH-YOUR-FULL-UUID'
python plan/on_ada.py --check --receipt runs/preflight/my-gpu.json
python plan/on_ada.py scripts/study.py checks
```

If the launcher reports the original Ada is missing, set the variable in the current shell. If PyTorch reports no CUDA support or no kernel image for the device, check the installed wheel, driver and GPU architecture before downloading audio. The original full study peaked at 317 MiB of allocated tensors and 422 MiB reserved by PyTorch. These figures exclude driver and CUDA context memory. See the [recorded environment](results/preflight/environment.txt), [measured stage timings and memory](results/studies/865a9d51bcc0a7ad0f33/execution.json), and [PyTorch wheel instructions](https://pytorch.org/get-started/previous-versions/#v2100).

## Run the published models immediately

```bash
python plan/on_ada.py scripts/predict_pretrained.py --arm audio_flow --output runs/audio-one.csv
python plan/on_ada.py scripts/predict_pretrained.py --arm fused_flow --output runs/fused-one.csv
```

Each command writes 741 forecasts. Defaults are one earlier clip, optimization seed 17, sampling mask 17 and aligned traffic. Each row identifies the target, date and block, and gives seven quantiles for each band in dB re full scale plus the probability that both bands exceed their training thresholds. Join by `target` to the separate observations CSV for scoring. The paper averages over seeds and weights dates equally, then blocks within dates and targets within blocks. A simple mean over rows from one checkpoint answers a different question.

For a quick check of the first command, the first target is `20250529_005751.353083707.wav`. In the archived one-clip acoustic-only forecast its 63 Hz median is −51.447 dB re full scale and its joint exceedance probability is 0.05005. Compare the same arm, seed, budget, mask and traffic condition in the [original forecast files](results/studies/865a9d51bcc0a7ad0f33/forecasts).

Choose a model with `--arm` (`audio_flow`, `ais_flow`, `fused_flow`, `unadjusted_flow`, `direct`, `student`, `diffusion`, or `persistence`). The fitted models support seeds 17, 29 and 43. Persistence uses seed 17. Use `--budget 1|2|4` and `--mask 17|29|43|71`. At mask 17, `--condition outage` hides traffic for the assigned blocks, and `--condition wrong_time` uses the matched donor reports. The outage CSV retains all 741 targets, of which 361 are in affected blocks. The wrong-time CSV contains the 733 matched targets. For example:

```bash
python plan/on_ada.py scripts/predict_pretrained.py --arm fused_flow --seed 29 --budget 4 --condition wrong_time --output runs/fused-wrong-time.csv
```

The [pretrained directory](results/studies/865a9d51bcc0a7ad0f33/pretrained) contains 21 selected `fit.pt` files, the training-only preprocessing state, the persistence residual distributions and the held-out input tensors. The 24 tensors total 2,627,588 bytes. The reader verifies the cohort, validation lock, weights and preprocessing hashes, checks the input tensor's SHA-256 receipt, and loads tensors with PyTorch's weights-only loader on your GPU. These are the selected inference weights. A fresh optimization run creates its own optimizer state, epoch history and resume checkpoints. The [validation lock](results/studies/865a9d51bcc0a7ad0f33/validation-lock.json) records the selected settings, seeds, thresholds and training provenance.

For new input windows, use the feature construction in `fusion/measure.py` and the source selection in `fusion/forecast.py`. The saved contexts include four earlier two-band measurements, timestamps, clip orders and vessel reports through the target time. Keep the target sound measurements separate until scoring. To check the original eight-row table directly from the saved forecasts and labels, run `python plan/on_ada.py scripts/study.py reconcile`. The paper's primary one-clip acoustic-only WIS is 3.866 dB and the fused WIS is 4.260 dB. [Saved table](results/studies/865a9d51bcc0a7ad0f33/table.csv)

## Get the original WAVs

The three benchmark manifest ZIPs and a compressed index of the selected public audio members are in `data/`. From `acousticFusion/`, choose one route:

```bash
# Fetch just the selected members from the public release over HTTPS.
python scripts/study.py acquire

# Import an existing flat directory of original, unmodified WAV files.
python scripts/study.py acquire --audio-dir /path/to/PORTIA/wavs

# Extract from all seven original Zenodo split parts on disk.
python scripts/study.py acquire --parts-dir /path/to/PORTIA/parts
```

The first route reads byte ranges from the public archive. The other two work offline for a complete local source. The flat-directory route checks every WAV against the included release index and fetches missing members from Zenodo if needed. The split-part route expects `PORTIA_audio.z01` through `PORTIA_audio.z06` and `PORTIA_audio.zip` together under their original names. The seven parts total about 74.7 GB compressed. If a proxy blocks HTTP range requests or the release is temporarily unavailable, download those seven files manually and use the third command. [PORTIA v2 data release](https://zenodo.org/records/21409381)

The selected audio occupies **10,088,736,992 bytes** under `data/audio/`. Allow additional room for the environment, acquisition receipts and subsequent study outputs. Every selected WAV has 96,000 frames at 32 kHz, four 32-bit PCM channels and a three-second duration. The pipeline uses channel zero. Length and CRC are checked against the release index, and SHA-256 receipts are saved under `runs/acquisition/`. Repeat the same command after an interruption. Existing verified members are reused. For the published selection, check the local summary:

```bash
python -m json.tool results/source-inventory.json
git diff --exit-code HEAD -- results/source-inventory.json
```

Expect 6,568 verified WAVs and inventory SHA-256 `fe15a7bc74b222a7ba08a3b463bef1e77596775daeea9d32ad3998811330e7c6`. [Published inventory](results/source-inventory.json)

## Refit or change the experiment

Use a separate checkout for a new fit on another GPU. The full pipeline writes its active cohort, results pointer, figures and manuscript into that checkout. Use a separate run directory tree per machine by keeping each machine's local checkout and caches together. Keep the released paper and validation lock as the comparison point. For fine-tuning, `fusion.forecast.get_network(pretrained_path, lock, arm, seed)` loads the selected weights into an evaluation-mode module. Switch it to training mode and create a new optimizer for your experiment. Train on the training split and reserve the released held-out inputs and labels for evaluation.

1. Install the Python environment above and set `ACOUSTIC_FUSION_GPU`. For the paper stage also install a TeX distribution with pdfLaTeX, BibTeX, latexmk and the packages used in `manuscript/main.tex`, plus Poppler's `pdfinfo` and `pdffonts`. The conference class, bibliography style and three publication figures come with the repo.
2. Run `python scripts/study.py all`. To use local split parts or WAVs, append the same `--parts-dir` or `--audio-dir` option shown above. Leave automatic publication off for local experiments.
3. To inspect individual stages, run `python scripts/study.py status --detail`. The order is acquisition, GPU `signal-qc`, `freeze`, then GPU `features`, `fit`, `predict`, `score`, and `reconcile`, followed by `render` and `paper`. Run individual GPU stages as `python plan/on_ada.py scripts/study.py STAGE` and other stages as `python scripts/study.py STAGE`.
4. Repeat the original command to resume a run in the same checkout and environment. The study keys caches by analysis source and cohort. Source changes, including the portable GPU launcher, can generate new cache keys. Use the pretrained workflow above to access the published fit directly. For the exact submission-era implementation, the [submission commit](https://github.com/mantzaris/ICASIS2027/tree/39a5fdecb8ce556384e0096b1de45718dacb4bd1/acousticFusion) preserves the original launcher and source.

On the RTX 5000 Ada, all 21 released fits and the persistence baseline reproduced the archived one-clip quantiles and joint probabilities exactly. On a 4 GiB Quadro T2000, the acoustic-only and fused flows each produced 741 one-clip forecasts at seed 17. The joint probabilities matched the archived values and the largest absolute quantile difference was 0.000024 dB. This is an inference check on a second GPU. A new fit or a different hardware/software combination can produce different numerical results.
