# Run a new experiment with the Valencia data

The released tensors are enough to start training on an RTX 6000 Ada. They include the 2,125 training targets, 654 validation targets, 741 test targets, and the optimizer states for all 28 original fits. The extra arm in an experiment runs alongside the eight published comparators. The raw-data route is available for changes to waveform processing. [Tensor inventory, checksums and independent Python loader](results/studies/865a9d51bcc0a7ad0f33/pretrained/README.md)

## Continue the original fused model on a pod

From the repository, pull `main`, enter `acousticFusion/`, and run the commands below. `nvidia-smi -L` gives the full GPU UUID to substitute on the export line. For a pod with a persistent volume, choose an experiment directory on that volume. The setup script creates a separate Python 3.12 environment alongside the pod's existing PyTorch installation. [Python lock](requirements.txt) · [System dependencies and optional TeX tools](SYSTEM_REQUIREMENTS.md)

```bash
git pull --ff-only origin main
cd acousticFusion
bash scripts/setup_runpod.sh
source .venv/bin/activate
nvidia-smi -L
export ACOUSTIC_FUSION_GPU='GPU-REPLACE-WITH-YOUR-FULL-UUID'
export ACOUSTIC_FUSION_EXPERIMENT=/workspace/valencia-experiments/fused-continue-01

python scripts/experiment.py init --name fused_continued --base fused_flow --start last --epochs 5 --patience 15
python scripts/experiment.py fit
python scripts/experiment.py predict
python scripts/experiment.py score
python scripts/experiment.py reconcile
python scripts/experiment.py figures
```

`fit` restores the final weights, fused AdamW state, dedicated sampling generator, validation history, best weights and stale count for seeds 17, 29 and 43. Here `--epochs 5` allows up to five **additional** epochs per seed. All 28 original fits ended at ten stale epochs. Patience 15 preserves the ten already counted and allows up to five more before stopping if validation does not improve. The archived optimizer learning rate is restored. The validation-best weights are used for prediction even when later optimizer steps do not improve them.

The settings and output directory identify this run. Repeat the same stage after interruption to resume it. Each completed epoch writes a checkpoint. A completed fit or prediction shard can be reused on retry. To run the sequence from preflight through figures in one command after initialization, use `python scripts/experiment.py all`. The scientific stages use the selected CUDA device. Figure rendering uses Matplotlib. TeX is optional and separate.

## Choose how training starts

Initialize a fresh directory for each recipe. The `--output-dir DIR` option before the stage overrides the environment variable. With the environment variable unset, the experiment command asks for a directory. It accepts an external directory or a named directory beneath `acousticFusion/experiments/`. It rejects the submitted manuscript, published results, and existing nonempty directories as new destinations. The legacy `scripts/study.py` commands in the project README describe the original publication workflow. Use `scripts/experiment.py` for collaborator runs.

| Initialization | Fitting behavior |
| --- | --- |
| `init` | Loads the eight published arms, all six split tensors, and the validation lock. You can immediately replay predictions, reconcile the published exports, or render the published figures into your own directory. |
| `init --name fused_continued --base fused_flow --start last --epochs 5 --patience 15` | Continues each original selected final optimizer state. The restored epoch and history are the starting point. |
| `init --name fused_tuned --base fused_flow --start best --lr 0.0001 --epochs 20` | Starts at each validation-best network with a fresh AdamW optimizer, generator and stopping history. The initial weights compete against the new epochs on validation. |
| `init --name fused_refit --base fused_flow --start scratch --setting 32` | Initializes new weights and trains with the prespecified width used by the published matched flows. |
| `init --from-wavs` | Runs the original acquisition, QC, cohort freeze, feature extraction and eight-arm fitting stages in this directory. It can also train an extra scratch architecture alongside those arms. |

The original optimizer and generator snapshots are available **only at the final saved epoch**. The best-validation weights are available for all 28 fits, including the seven alternate seed-17 tuning candidates. The ready-made continuation uses the three selected fits for an arm. To continue an individual alternate tuning run, use its `last.pt` as `start_last` in `fusion.train.train_one` with that seed, parameter, matching source design and a new work directory. `scripts/check_continuation.py` demonstrates that call on real training and validation tensors. For a future study requiring an optimizer at every epoch, archive the complete state when each epoch finishes. The original best-epoch optimizer cannot be recovered from the best weights alone.

### Recreate an earlier epoch's optimizer

Find the arm, seed and setting in the [original epoch histories](results/studies/865a9d51bcc0a7ad0f33/optimization-epochs.json). The best epoch is the last one-based `epoch` with `epochs_without_improvement` equal to zero. To recreate a checkpoint at that epoch, initialize scratch training from the released tensors with the original base model and fixed setting. Set the cap to the desired epoch number. For example, the best epoch for the seed-17 fused flow at width 32 was epoch 1:

```bash
export ACOUSTIC_FUSION_EXPERIMENT=/workspace/valencia-experiments/fused-epoch1
python scripts/experiment.py init --name fused_epoch1 --base fused_flow --setting 32 --epochs 1
python scripts/experiment.py fit
```

The resulting `runs/study/<id>/fits/fused_epoch1-17-32/last.pt` contains that replay's optimizer, generator and stopping state. Compare its weights and epoch WIS to the corresponding original `fit.pt` and history. Use the same procedure with another epoch cap for an intermediate checkpoint. These are regenerated states. The original process-wide RNG snapshots and historical best-epoch moments were never written to disk, and results on a different GPU can differ numerically.

## Add a model architecture

The runnable example fits a conditional Gaussian for the two standardized residuals. It uses the same fused input design as the published fused flow. Start with an empty experiment directory:

```bash
export ACOUSTIC_FUSION_EXPERIMENT=/workspace/valencia-experiments/gaussian-01
python scripts/experiment.py init --name paired_gaussian --base fused_flow --model-file examples/paired_gaussian.py
python scripts/experiment.py all
```

1. Copy [the example module](examples/paired_gaussian.py). Its `build(inputs, width)` returns a CUDA `torch.nn.Module`. The generative interface takes a batch of standardized residual pairs and returns one conditional log density per row from `log_prob(residual, context)`. Its `sample_rows(context, base)` takes standard-normal draws of shape `[targets, draws, 2]` and returns residual pairs in the same shape. The runner adds the acoustic anchor and applies the training scale. The published direct-quantile implementation is another supported model interface. [Models](fusion/models.py) · [Drawing and scoring quantiles](fusion/sampling.py)
2. Set `--base` for the information available to the new network. For example, `audio_flow` suppresses traffic, `ais_flow` suppresses earlier acoustic levels, `fused_flow` permits both, and `unadjusted_flow` permits both with the traffic adjustment disabled. The new arm inherits that masking and anchoring for both fitting and prediction. Use importable dependencies or put your model definition in the supplied file. The runner copies the file into the workspace and records its SHA-256.
3. Set the model name, candidate settings and stopping rule before scoring test dates. A new independent architecture ordinarily compares widths 32 and 64 at seed 17, using the mean validation WIS across budgets, with ties going to the smaller setting. It fits the selected setting at all three seeds. The original four matched flows used a **shared** width selected by averaging seed-17 validation scores over those four arms and all budgets. For a matched comparison against them, specify `--setting 32`. For new matched source-removal experiments, evaluate candidate widths on validation across your four source variants, fix the same chosen width for all variants, and run each locked comparison in its own directory. The native Student model uses ridge candidates 0.001 and 0.01. [Original validation settings and provenance](results/studies/865a9d51bcc0a7ad0f33/validation-lock.json)
4. Use `fit` to create the experimental validation lock before `predict`. The other eight fitted baselines in a released-feature workspace are reused. For an independent `score`, run it on the saved prediction shards. `reconcile` then rebuilds the aggregate scores by reading the exported per-target forecasts and joining the separate observations. The results table includes the extra arm. The extra-arm comparison figure plots its held-out WIS against its base and the acoustic-only reference across budgets.

## Match the published protocol

| Partition | UTC dates in 2025 | Targets | Ten-minute blocks |
| --- | --- | ---: | ---: |
| Training | May 16–23 | 2,125 | 463 |
| Validation | May 27–28 | 654 | 139 |
| Held out | May 29–30, June 9–10 and June 12 | 741 | 160 |

Use the frozen target IDs and row ordering. Four candidate context slots precede a one-minute guard and the later target recording. At each acoustic budget, take the first 1, 2 or 4 slots in the preassigned order. Orders are nested within each of four masks (17, 29, 43, 71). Training and the primary evaluation use mask 17. The other three masks are prespecified held-out sensitivity checks. [Cohort, dates, orders, outage blocks and donor assignments](results/cohort/frozen.json)

- **Training.** Fit preprocessing on training dates. For training-row anchors, assign chronologically ordered training dates to three folds by index modulo three. Use the two other folds to fit the preprocessing for rows in each fold. Use the full training state for validation and test. Published training drew target rows with replacement using equal-date, equal-block weights, sampled budgets uniformly, masked the traffic panel with probability 0.25, and used batches of 256. Fused AdamW used learning rate 0.001, weight decay 0.0001, gradient norm cap 10, up to 80 epochs and patience 10. The primary optimization seeds were 17, 29 and 43. Persistence uses a fixed distribution at seed 17. [Training loop](fusion/train.py) · [Design and preprocessing](fusion/design.py)
- **Validation.** At each epoch, early stopping used 256 draws and the mean of the three budget-specific WIS values on the two validation dates. The selected networks were evaluated with 4,096 draws and checked with 8,192 at seed 17. A fine-tuning run with changed patience, learning rate or epoch cap records that change in its experiment configuration.
- **Prediction.** Use only the context tensors through the target time. A generative fit uses 4,096 draws with target- and optimization-seed-specific randomness. Store the 5th, 10th, 25th, 50th, 75th, 90th and 95th percentiles for both bands and the probability of jointly exceeding the two training thresholds. Each seed has 18 jobs across budgets, masks and AIS conditions. At mask 17 the outage comparison uses 361 affected targets from a 741-row forecast, and the wrong-time comparison uses the 733 targets with a matched donor. Keep these denominators fixed. [Forecast jobs and source masking](fusion/forecast.py)
- **Scoring.** Join by target ID to the held-out labels. Compute WIS for the median and central 50%, 80% and 90% intervals, then average the two band scores for each target. Compute coverage and width separately by band, and Brier score from the probability that **both** band levels exceed their respective training 75th percentiles. Average **scores** across fitted seeds for each target, weight targets equally within block, blocks equally within date, and the five dates equally. For fusion, gain is acoustic-only WIS minus fused WIS. The published one-clip scores are 3.866 dB for sound alone and 4.260 dB for fusion. [Scoring code](fusion/evaluate.py) · [Published results](results/studies/865a9d51bcc0a7ad0f33/table.csv)

## Run stages independently

| Command after initialization | Inputs and output |
| --- | --- |
| `python scripts/experiment.py acquire` | Acquires the selected WAVs into the experiment's `data/audio/`. Accepts `--parts-dir` or `--audio-dir` for local files. |
| `python scripts/experiment.py signal-qc`, then `freeze`, then `features` | In a `--from-wavs` experiment, checks the recordings, freezes the cohort and extracts six tensors. Run `audit` for the date/count metadata used by figures. In a released-feature experiment, `features` verifies its ready-to-use tensors. |
| `python plan/on_ada.py scripts/predict_pretrained.py --arm audio_flow --output audio-one.csv` | Loads an original model and writes one forecast CSV. With the experiment environment variable set, relative CSV paths resolve inside the experiment. The [collaborator guide](COLLABORATOR.md) lists budgets, masks and traffic controls. |
| `python scripts/experiment.py fit` | Reads training and validation labels and locks the weights, settings and validation measurements. |
| `python scripts/experiment.py predict` | Loads the locked networks and held-out **inputs**. Saves per-job tensors below `runs/study/`. |
| `python scripts/experiment.py score` | Reads saved prediction tensors and held-out labels to compute the table and export lossless forecast CSVs, observations, calibration, daily scores and paired comparisons. The example contour also uses the two locked flow models. |
| `python scripts/experiment.py reconcile` | Independently checks the exported forecasts against the scored table. A plain replay workspace can also check the published exports immediately after initialization. |
| `python scripts/experiment.py figures` | Reads saved scores and aggregate plot data. Writes PDF, SVG and PNG files into the experiment's `figures/`. A plain replay workspace can render immediately. |
| `python scripts/experiment.py status` | Shows cohort, lock and shard status. A released-feature workspace needs zero local WAVs. |

For a raw experiment, use `audit → acquire → signal-qc → freeze → features → fit → predict → score → reconcile → figures`. `all` runs these in order with the GPU preflight and equation checks. For a released experiment, `all` starts from the frozen inputs and skips raw-data acquisition and extraction. [WAV acquisition routes and expected checksums](COLLABORATOR.md#get-the-original-wavs)

The private `experiment.json` records the source study, cohort, validation lock, release manifest, study code digest, initialization recipe and any architecture file digest. Experiment files are ordinary copies, including the cohort, validation-selected weights and the final checkpoints. Look up `results/current.json` in the experiment to locate the active scored study in `results/studies/<id>/`. For new arms, `validation-lock.json` there records the parent lock and new validation settings. During fitting the lock lives under `runs/study/<id>/lock.json`. A new directory is required for a changed training recipe or changed scientific code. Rendering and reconciliation can be repeated against saved outputs.

To test an epoch-boundary restart on your own GPU, run `python plan/on_ada.py scripts/check_continuation.py`. It continues the real diffusion checkpoint for two epochs twice, interrupts one run after the first new epoch, then checks final and best parameters, optimizer moments, generator states, stopping state and all validation WIS values against the uninterrupted run. It uses training and validation data and a temporary directory. Exact restart on one device and numerical agreement across different GPU architectures are separate checks.
