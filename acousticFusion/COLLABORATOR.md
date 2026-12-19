# Continue the Valencia acoustic fusion study

Pull `main` for all training, validation and held-out tensors, best-validation weights and the 28 final optimizer checkpoints. Use a named experiment for continued training, new architectures, scoring or figures. This guide also covers selecting your RTX, single-model inference and access to the original recordings. [Experiment walkthrough](EXPERIMENTS.md) · [Tensor inventory and independent loader](results/studies/865a9d51bcc0a7ad0f33/pretrained/README.md)

## Set up the checkout and select your RTX

From your existing ICASIS2027 checkout, run `git switch main` and `git pull --ff-only origin main`, then `cd acousticFusion`. For a new checkout, use the following. All subsequent commands start in `acousticFusion/`.

```bash
git clone --branch main https://github.com/mantzaris/ICASIS2027.git
cd ICASIS2027/acousticFusion
```

The tested environment was Linux, Python 3.12.3, PyTorch 2.10.0 with CUDA 12.8, and NVIDIA driver 590.48.01. The study runner uses POSIX file locking. On Windows, use a Linux environment with working NVIDIA GPU access, such as WSL2. Test the driver with `nvidia-smi -L` in the same environment that runs Python. To recreate the Python environment, run:

```bash
bash scripts/setup_runpod.sh
source .venv/bin/activate
nvidia-smi -L
```

Copy the **full GPU UUID** beside your RTX into the command below. The launcher accepts the original workstation GPU by default. The environment variable selects another physical device for the preflight, child processes and full study runner. A successful probe prints your GPU name, UUID, available device memory, driver and PyTorch build, and verifies a CUDA FFT and matrix gradient. The selected device becomes logical `cuda:0` even if its system index is 1.

```bash
export ACOUSTIC_FUSION_GPU='GPU-REPLACE-WITH-YOUR-FULL-UUID'
export ACOUSTIC_FUSION_EXPERIMENT=/workspace/valencia-experiments/replay-01
python scripts/experiment.py init
python plan/on_ada.py --check --receipt "$ACOUSTIC_FUSION_EXPERIMENT/runs/preflight/my-gpu.json"
python scripts/experiment.py checks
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

The published weights can also be loaded from Python. The tensor inventory documents the network, final optimizer, generator and preprocessing files and how to open each split. Use `python scripts/experiment.py reconcile` to check the eight published rows from the saved forecasts and separate labels. [Weights and input tensors](results/studies/865a9d51bcc0a7ad0f33/pretrained/README.md) · [Adding or fine-tuning a model](EXPERIMENTS.md)

## Get the original WAVs

The three benchmark manifest ZIPs and a compressed index of the selected public audio members are in `data/`. In an initialized experiment, choose one route:

```bash
# Fetch just the selected members from the public release over HTTPS.
python scripts/experiment.py acquire

# Import an existing flat directory of original, unmodified WAV files.
python scripts/experiment.py acquire --audio-dir /path/to/PORTIA/wavs

# Extract from all seven original Zenodo split parts on disk.
python scripts/experiment.py acquire --parts-dir /path/to/PORTIA/parts
```

The first route reads byte ranges from the public archive. The other two work offline for a complete local source. The flat-directory route checks every WAV against the included release index and fetches missing members from Zenodo if needed. The split-part route expects `PORTIA_audio.z01` through `PORTIA_audio.z06` and `PORTIA_audio.zip` together under their original names. The seven parts total about 74.7 GB compressed. If a proxy blocks HTTP range requests or the release is temporarily unavailable, download those seven files manually and use the third command. [PORTIA v2 data release](https://zenodo.org/records/21409381)

The selected audio occupies **10,088,736,992 bytes** under the experiment’s `data/audio/`. Allow additional room for the environment, acquisition receipts and subsequent study outputs. Every selected WAV has 96,000 frames at 32 kHz, four 32-bit PCM channels and a three-second duration. The pipeline uses channel zero. Length and CRC are checked against the release index, and SHA-256 receipts are saved under the experiment’s `runs/acquisition/`. Repeat the same command after an interruption. Existing verified members are reused. For the published selection, check the local summary:

```bash
python -m json.tool "$ACOUSTIC_FUSION_EXPERIMENT/results/source-inventory.json"
cmp results/source-inventory.json "$ACOUSTIC_FUSION_EXPERIMENT/results/source-inventory.json"
```

Expect 6,568 verified WAVs and inventory SHA-256 `fe15a7bc74b222a7ba08a3b463bef1e77596775daeea9d32ad3998811330e7c6`. [Published inventory](results/source-inventory.json)

## Refit or change the experiment

Start a named experiment with the frozen features or initialize a raw-data experiment to change waveform processing. The walkthrough covers stage commands, fitting from the original optimizer or the best weights, and evaluating an additional architecture under the same dates, masks, thresholds and scoring weights. The original period-specific implementation is preserved at the submission commit. [Experiment walkthrough](EXPERIMENTS.md) · [Submission commit](https://github.com/mantzaris/ICASIS2027/tree/39a5fdecb8ce556384e0096b1de45718dacb4bd1/acousticFusion)

On the RTX 5000 Ada, all 21 released fits and the persistence baseline reproduced the archived one-clip quantiles and joint probabilities exactly. On a 4 GiB Quadro T2000, the acoustic-only and fused flows each produced 741 one-clip forecasts at seed 17. The joint probabilities matched the archived values and the largest absolute quantile difference was 0.000024 dB. This is an inference check on a second GPU. A new fit or a different hardware/software combination can produce different numerical results.
