# Codex execution plan for the ICASIS 2027 port-noise paper

**Paper idea.** Use a conditional generative model to draw paired 63 Hz and 125 Hz noise levels for one withheld three-second commercial-port recording. Give it time-matched AIS traffic summaries and one, two or four earlier hydrophone recordings. Score the same withheld recordings as access to each source changes. **Closest prior study.** Rogers, Wales and Means (2017) combined acoustic history, traffic observations and environmental information to forecast measured ambient noise. **Decisive check.** Retrieve the exact selected WAVs and verify that distinct, usable channel-0 recordings survive in all four context slots and at least two target slots per block on the fixed dates. The metadata side of that check has passed for a five-test-date Valencia case study. The WAV side is open. [Rogers et al.](https://doi.org/10.1121/1.5010764) | [PORTIA v2](https://zenodo.org/records/21409381)

## 1. Assignment and present state

Work in `/home/meow/Documents/repos/ICASIS2027/acousticFusion`. Implement the pipeline, acquire the civilian data, fit and score the complete matrix on the local **NVIDIA RTX 5000 Ada Generation with 32 GB VRAM**, regenerate publication figures and compile a six-page full paper in the official conference LaTeX template. Continue through a clean rerun of the aggregate and paper build. If an input fails, record the exact failure, retry a recoverable stage, and complete independent stages. Report an unavailable outcome as unavailable. Use measured outputs for every number in the results.

This handoff includes a GPU-selection script, CUDA implementations of the band-level and fusion equations, a metadata-audit script, the executed cross-task audit, the frozen candidate block list, and a figure of the actual manifest counts. The study runner, GPU model fits, predictive figures and paper PDF are deliverables for the executing Codex. The cross-task numbers here update the preliminary multi-label-only counts in the existing scientific plan. The second generative model is part of the full run.

| Verified locally on Dec 10, 2026 | Implication for execution |
|---|---|
| All three public benchmark ZIPs are in `/home/meow/Downloads/maritimeData`. Each ZIP matches the v2 checksum. All nine CSVs have 21 fields. The directory contains just these three files. | Start immediately from local metadata. The audio archive is a separate public download. |
| The union has 95,022 window IDs. 2,606 IDs have conflicting annotations across memberships, of which 557 belong to the multi-label sampling frame. The date intersection across its three publisher splits contains 16 dates. | Use the other tasks for auditing. A publisher train/test flag does not protect a temporal prediction experiment. |
| Across 19 dates represented in the multi-label manifests, 15 supply at least five qualifying blocks and four supply zero. All eligible scenes have at least one reported vessel. | Limit claims to recorded, AIS-positive windows on the evaluated dates. There is no measured sampling probability for an arbitrary unrecorded minute. |
| The operating system identifies the eGPU at PCI `0000:09:00.0`, UUID `GPU-10d1f16f-9e79-08bb-b2ba-3353c04422cf`. This planning session cannot access the NVIDIA device nodes. | The local run must pass the CUDA calculation below. PCI enumeration alone is insufficient evidence of GPU execution. |

The CSV key and time are `window_id` and `start_utc`. All nine files also contain `label_vessel`, `n_vessels`, `primary_class`, `primary_dist` in km, `primary_mmsi`, seven class-presence flags and seven class-specific distances in km. Each task has its own `train.csv`, `val.csv` and `test.csv`. UTC day is derived. The manifests supply aggregate snapshots and an identifier for the primary vessel. Raw AIS message timestamps, a complete list of vessel identities per scene, continuous hydrophone coverage, private cohort split tags and an end-to-end pressure calibration are unverified in these files. [Public schema](https://zenodo.org/records/21409381)

| Partition and fixed UTC dates in 2025 | Days | Blocks | Earlier clips | Target clips | Targets with two or more vessels |
|---|---:|---:|---:|---:|---:|
| Training, May 16 through 23 | 8 | 463 | 1,852 | 2,125 | 1,702 |
| Validation, May 27 and 28 | 2 | 139 | 556 | 654 | 543 |
| Held out, May 29 and 30, June 9, 10 and 12 | 5 | 160 | 640 | 741 | 574 |
| Total before waveform checks | 15 | 762 | 3,048 | 3,520 | 2,819 |

The five test dates contribute 149, 235, 135, 173 and 49 candidate targets in order. At one earlier clip with the primary mask, count or class presence changes between that clip and 559 of the 741 test targets. Both a real traffic contrast and an independently measured noise outcome are needed to establish incremental information. Only the former has been observed so far. [Audit](portia_cross_task_audit.json) | [Candidate blocks](cross_task_blocks.jsonl) | [Sampling figure](manifest_support.pdf)

## 2. Research claim, competing work and falsification

**Question.** For a recorded window at the same port on a held-out day, how much does contemporaneous commercial traffic information improve the predictive distribution of two underwater noise bands, given a controlled amount of earlier local audio?

**Narrow novelty claim to test.** Estimate the incremental information in AIS under controlled acoustic thinning on identical environmental outcomes, using a proposed mask-aware adjustment that carries an earlier measured acoustic residual forward as traffic changes. Evaluate the adjustment itself with a matched ablation. Treat both the protocol and equation as a proposed contribution. The underlying flows, diffusion, acoustic/AIS fusion and bands have prior art.

| Published precedent | Inference-time inputs | Predicted or generated quantity | Open comparison |
|---|---|---|---|
| Rogers, Wales & Means, 2017 | Prior array acoustics, radar/AIS traffic and environmental information | Near-term directional ambient-noise levels | Closest to the question. It leaves the calibrated change in predictive score from adding AIS to one versus four earlier port recordings open. [JASA](https://doi.org/10.1121/1.5010764) |
| Rovinelli et al., 2026 | AIS traffic, model/environmental inputs and a background field derived from hydrophones | Time-varying shipping-noise maps and distributions compared with nine monitoring stations | An observed seasonal CDF and a predictive distribution conditional on each target window answer different questions. [GeoInformatica](https://doi.org/10.1007/s10707-026-00580-4) |
| Bassett et al., 2012 | AIS and empirical acoustic source/background estimates | Received broadband levels and a site noise budget | Establishes a strong conventional alternative. It leaves sparse context and per-window predictive calibration open. [JASA](https://doi.org/10.1121/1.4763548) |
| Siddagangaiah, 2025 | Acoustic band-level history and temporal patterns | Hourly marine soundscape levels | Motivates the matched acoustic-history arm. AIS value at target time is a separate estimand. [Ecological Informatics](https://doi.org/10.1016/j.ecoinf.2025.103189) |
| Feng et al., 2026 | Structured conditions derived from recording metadata and environmental priors | Synthetic underwater audio for classifier training | Evaluates recognition after augmentation. Our test uses measured band levels and checks predictive calibration. [JASA](https://doi.org/10.1121/10.0046886) |
| Liu et al., 2026 | Reference recordings and acoustic spectral/modulation prompts | Time-varying ship-noise waveforms | Establishes a near generative precedent. Per-window environmental co-exceedance under paired audio/AIS removal is a different outcome. [Ocean Engineering](https://doi.org/10.1016/j.oceaneng.2026.124695) |
| Chen et al., 2025, SoundVista | Sparse microphone recordings and visual-acoustic scene information | Ambient binaural audio at a new viewpoint | Shows conditional environmental sound synthesis. Our target is calibrated same-station band-level risk over time. [CVPR](https://openaccess.thecvf.com/content/CVPR2025/papers/Chen_SoundVista_Novel-View_Ambient_Sound_Synthesis_via_Visual-Acoustic_Binding_CVPR_2025_paper.pdf) |
| Fernandez Garcia et al., 2026, PORTIA | Public benchmarks associate audio with AIS-derived annotations | Vessel presence, classes and proximity-related tasks | Here AIS enters the prediction and the unseen waveform provides the outcome. [Scientific Data](https://www.nature.com/articles/s41597-026-08384-9) |

**Primary hypothesis.** With one earlier clip, the fitted fused flow has lower equal-day mean weighted interval score (WIS) than the matched acoustic-only flow. Define gain as acoustic-only WIS minus fused WIS. A mean gain at or below zero falsifies the directional prediction for this cohort. A positive gain at one clip does not by itself establish that thinning makes AIS more valuable. Test the separate one-minus-four gain contrast for that statement. Both a null fusion result and a simpler model winning are publishable findings if the design and limitations support the conclusion.

## 3. Start the correct GPU and establish reproducibility

From the repo root, select the workstation's existing CUDA-enabled Python environment. Check `nvidia-smi -L`, `lspci -nn` and, if the external enclosure is not enumerated, `boltctl list` and the enclosure's power/Thunderbolt connection. Launch from the local GPU-enabled environment with the NVIDIA device nodes accessible. Use a project virtual environment with the host-compatible CUDA build of PyTorch if one is needed. Record interpreter, dependency lock, driver, CUDA runtime and git commit or source hash. Device ordinals can change on this two-GPU laptop.

~~~bash
cd /home/meow/Documents/repos/ICASIS2027/acousticFusion
nvidia-smi -L
python plan/on_ada.py --check --receipt runs/preflight/ada.json
~~~

`plan/on_ada.py` sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` and restricts `CUDA_VISIBLE_DEVICES` to the verified physical UUID before importing PyTorch. It checks the model and memory in NVIDIA's interface and PyTorch, checks that exactly one CUDA device is visible, and runs an FFT, matrix multiply and analytical gradient check on logical `cuda:0`. An unsuccessful probe exits nonzero. A probe receipt attests to the probe only. Each experimental stage must also log device placement and activity during the real work. [NVIDIA device-selection documentation](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html)

All signal transforms, feature scaling, statistical fits including baselines, neural training, random draws, interval and event scoring, group reductions and sensitivity calculations run on the Ada. Allocate tensors and random generators explicitly on `cuda:0`. Assert device placement for representative inputs, model parameters, outputs, losses and gradients. Use CUDA events to time stages, synchronize at measurement boundaries, and record peak allocated VRAM. Keep a short profiler trace for a real feature batch and each fitted model family showing CUDA kernels. Use float32 for neural training and spline inverses initially, float64 for band-power accumulation, weighted quantiles and final score reductions where useful. Halve the batch or sampling chunk after an out-of-memory error, preserving the effective optimizer batch by accumulation when training. Host work consists of I/O, lossless decode, identifiers, hashes, file bookkeeping, launching jobs, rendering finished numbers, and typesetting. Any numerical library defaulting an experimental stage to CPU is a failed run.

## 4. Assemble the cohort before fitting

1. **Reproduce the supplied manifest evidence.** The original MD5 values, archive SHA-256s, full schema, exclusions and per-day counts are recorded in `plan/portia_cross_task_audit.json`. The script below reads all three ZIPs. A fresh output directory is intentional, as the ID exporter protects an existing file. Compare the outputs to the supplied copies with `cmp`. Resolve an input or protocol discrepancy before training.
   
   ~~~bash
   mkdir -p runs
   audit_dir=$(mktemp -d runs/metadata-audit.XXXXXX)
   python3 plan/audit_portia_blocks.py --archives /home/meow/Downloads/maritimeData \
     --selected "$audit_dir/blocks.jsonl" > "$audit_dir/audit.json"
   cmp "$audit_dir/blocks.jsonl" plan/cross_task_blocks.jsonl
   cmp "$audit_dir/audit.json" plan/portia_cross_task_audit.json
   ~~~

2. **Acquire only the selected 6,568 candidate WAVs.** Reuse verified matching files from the team's public-data cache if present. Otherwise retrieve selected members of the public split ZIP64 archive, using its central directory and correct split-part offsets. The team's published `RemoteSplitZip` reader provides a starting point. Validate content range, decompressed size, CRC and headers, store atomic downloads and a SHA-256 receipt, and resume remaining IDs after interruptions. Respect server rate limits. If ranges are unavailable, use a local mirror or the full archive on storage with enough free space. All selected four-channel PCM32 files would occupy about 10.1 GB uncompressed. The record lists 74.7 GB of archives and the full extraction is about 146 GB at that encoding. Get the small general metadata ZIP for acquisition settings and license. [Public downloads](https://zenodo.org/records/21409381) | [Team selective reader](https://github.com/mantzaris/MVML2027/blob/9f14bf9b166dac0ded29a5e2a520af9b8d21fe7d/counterfactual-genai-underwater-object-detection/src/uac/data.py)

3. **Verify signal integrity and provenance.** Inspect actual WAV format, bit depth, sample rate, frame count and channel count. The release describes 32 kHz, 96,000 samples per channel, four channels, hydrophones at 0, 2 and 3 and an unused channel 1. A release checklist and overview differ on PCM bit depth. Decode according to each verified header. Hash canonical, full-scale-aligned signed PCM from channel 0 across all IDs, with known bit alignment, before floating point processing. Quarantine exact duplicates across different IDs consistently across roles and partitions. Exclude corrupt, wrong-format, incomplete recordings or documented device faults. Flag clipping, silence, noise-floor anomalies and suspected gain changes by day with predeclared rules. Retain valid extreme observations in the primary analysis. Do not normalize each clip to unit RMS or peak. If stable recording gain across days is unsupported, describe digital-level prediction on that acquisition chain and examine documented subsets as a sensitivity. Absolute pressure needs end-to-end channel, gain and ADC calibration.

4. **Match the audit's temporal rule.** Choose canonical multi-label IDs, skip conflicting shared fields, compare fractional filename time with the whole-second UTC column, and remove overlapping three-second intervals. In disjoint ten-minute UTC blocks choose the first complete clip in each of minutes 0 through 3, reserve minute 4, and choose the first complete clip in each represented minute 5 through 9. Require all four candidate context clips and at least two later targets. Cross-task membership and original split names are provenance. Preserve the fixed dates. Purge ten minutes on either side of a boundary between different partitions. Apply all data checks to the same master cohort. With a failed earlier WAV drop the entire candidate block. With a failed later WAV drop that target and retain the block only if two or more valid targets remain. Do not refill missing slots from outcomes. Emit per-day pre/post counts for every loss reason.

5. **Freeze the comparison.** Commit or hash the cleaned cohort, date allocation, negative-control assignments and mask manifest before fitting. Assign each block a nested order of earlier slots by sorting the raw bytes of `SHA256("17|<block_start_utc>|<slot>")`, where the UTC string is exactly the JSONL value including `+00:00` and slots are 0 to 3. Take the first 1, 2 or 4 ranked slots. Use mask seeds 29, 43 and 71 for sensitivity. Distinguish those from optimization seeds. Record the counts of multi-vessel scenes and of changed AIS summaries after QC. The prior team's derived single-vessel cohort may furnish WAVs with verifiable identities. Verify any proposed derived day or vessel split from its actual manifest. Use no private labels or old split assignments. Ocean Networks Canada is a separate possible replication with its own acquisition and calibration checks.

**Feasibility decision.** The earlier broad design required 18 qualifying dates, including at least eight test days. The public manifests support the narrower 8/2/5-day case study. For the planned case retain at least five strict blocks on each of the 15 fixed dates and at least 1,000/100/200 training/validation/test targets after QC. If a date or count floor fails, preserve the date assignments, disclose the attrition and reduce claims to descriptive scores on surviving dates/blocks with explicit support. If there is no comparable held-out cohort, deliver the audit, working GPU pipeline and measurement/feasibility paper draft, and mark the empirical fusion question unresolved. Never convert an absent target into a silent observation.

## 5. What the models see and what they generate

| Role at prediction for target time $t$ | Allowed values |
|---|---|
| Earlier audio in the acoustic-bearing arms | Channel-0 relative levels in both bands from the $k$ selected earlier clips, their actual ages in seconds, and slot masks. |
| Traffic in the AIS-bearing arms | All four earlier AIS summaries and the single summary associated with $t$, regardless of $k$. Use `log1p(n_vessels)`, the seven declared presence flags and `log1p(dist_<class>_km)`. The classes are tug, pilot, cargo, passenger, support, tanker and other. Keep structural absence, present-but-unknown distance, and whole-row loss distinct. |
| Shared information | Available slot times/ages, target time of day as UTC sine/cosine, source masks appropriate to the arm. Never pass date/ID, filename embeddings, primary MMSI or benchmark split to the models. |
| Independently measured outcome | Two channel-0 band levels from the target WAV. Its waveform, spectral features, levels, file-derived amplitudes, other hydrophone channels and later measurements are inaccessible to the prediction builder. The released AIS summaries are retrospectively aligned. The study tests a conditional estimate given that panel, without assuming an online AIS message-arrival time. |

Use the same chronological four-slot representation for each model. Scatter the selected audio into those slots and set a separate availability mask. Build a target-specific panel with no other late slot. Fit input medians/IQRs, output scales, thresholds and imputers from training days. Within the anchor cross-fit, fit the regression and its preprocessing only on the training folds available to it. Set a minimum continuous-feature IQR of 0.1 on the stated transformed scale. Fill omitted standardized distances with zero and preserve the corresponding flags. Keep labels and prediction tensors in separate stores. With the cohort frozen and random seeds fixed, permuting the held-out outcomes must leave predictions bitwise unchanged under deterministic kernels, or within documented numerical tolerance. Changing a suppressed source must leave its retrained removal arm invariant.

**Environmental outcome.** Convert PCM to full-scale amplitude $x$ using the signed format's scale. At 32 kHz take five Hann-windowed one-second frames at 50% overlap, no zero padding, one-sided PSD. For each frequency bin $j$ with one-Hz spacing use its overlap in Hz, $L_{bj}$, with the exact base-ten third-octave band $[f_b10^{-0.05},f_b10^{0.05}]$ for $f_b=10^{1.8},10^{2.1}$ Hz. Nominal labels are 63 and 125 Hz. Fix detrending to subtraction of each frame's mean before tapering. With $c_j=2$ at interior positive frequencies and $c_j=1$ at DC/Nyquist, compute

$$
\widehat S_j=\frac{c_j\sum_{\ell=1}^{5}|\operatorname{FFT}(w x_\ell)_j|^2}
{5 f_s\sum_n w_n^2},\qquad
P_b=\sum_j L_{bj}\widehat S_j,\qquad
y_b=10\log_{10}\!\left(\max\left\{P_b/(1\,{\rm FS}^2),10^{-12}\right\}\right).
\tag{1}
$$

Use periodic Hann on CUDA. Verify a 126 Hz sine of peak 0.1 yields approximately -23.0103 dB in its band (tolerance 0.05 dB), doubling amplitude adds 6.0206 dB, and digital silence yields -120 dB for the stated floor. Test a tone in the other band, out-of-band rejection and Parseval normalization. The outcome is total relative band level at this receiver. The frequencies have a monitoring precedent in the European marine-noise indicator. This three-second sampled study cannot estimate the indicator's annual calibrated exposure. [D11C2 frequency bands](https://www.legislation.gov.uk/eudn/2017/848/annexes/adopted/data.htm)

**Proposed fusion equation.** Let $a_i,a_t$ be the aggregate traffic vectors, $m_i,m_t$ their row-availability flags, $C_k$ the available earlier acoustic slots and $\mathbf y_i$ the earlier two-band measurements in relative dB. Estimate $\boldsymbol\mu(a)$, a two-output ridge-regularized additive traffic regression, from training days using a cubic spline basis for continuous count/distances and indicators for class and missingness. Use training-only knots and positive ridge. For a missing panel row use the training weighted mean. Define $D$ as the mean absolute coordinate difference of the training-scaled traffic representation, including indicators. With either row missing define both the distance penalty and the traffic shift as zero. An explicit implementation specification is

$$
\begin{aligned}
w_{it}&=\exp\!\left[-(t-t_i)/240-m_im_tD(a_i,a_t)\right],\\
\mathbf b_t&=\frac{\kappa\boldsymbol\mu(a_t)+
 \sum_{i\in C_k}w_{it}\!\left[\mathbf y_i+
 m_im_t\{\boldsymbol\mu(a_t)-\boldsymbol\mu(a_i)\}\right]}
 {\kappa+\sum_{i\in C_k}w_{it}},\qquad \kappa=1,\\
\mathbf Y_t^{(s)}&=\mathbf b_t+
 T_\theta(\mathbf z_s\,;h_t),\qquad \mathbf z_s\sim\mathcal N(\mathbf0,I_2).
\end{aligned}
\tag{2}
$$

Times are in seconds. $h_t$ contains the permitted slot features, masks, current traffic and clock, plus the anchor computed from those inputs. $T_\theta$ returns the residual in dB, including inversion of any training-only output scaling. Fit training anchors out of fold across three nonoverlapping groups of training **dates** (chronological training-day index modulo three), then refit the anchor on all training dates for validation and test. Use zero acoustic slots for the AIS-only anchor. With the AIS feed missing the available audio and training mean supply the anchor. The shift transports an earlier measured deviation from the typical sound under its traffic mix to the current mix. Remove **both** the traffic-change shift and distance penalty, with raw AIS, time weighting and target traffic mean retained, to test the usefulness of this specification.

**Why generate pairs?** Ensembles of plausible paired levels estimate the chance both bands are simultaneously high, and can be rescored for an environmental threshold. Two separate means or marginal interval widths do not specify that probability. The distribution describes unresolved variation across similarly conditioned recordings. It has no interpretation as individual vessel-source attribution, uncertainty in the model parameters or a continuous simulated trajectory of the whole port.

## 6. Implement and run all eight arms

For the proposed **conditional neural spline flow**, concatenate the ordered, masked context, target AIS and clock into a small GPU conditioner. Use four alternating two-dimensional rational-quadratic coupling layers, eight bins, linear tails outside a fixed standardized bound of 5, and two hidden layers of width 64. Reverse band order between layers. Identity initialization is a reasonable default. Give all matched flow arms the same conditioner shape and fill removed channels only with neutral values and masks. Let $r$ be the observed target minus the permitted anchor. For its fitted standardized invertible transformation use

$$
-\log p_\theta(\mathbf y_t\mid h_t) =
-\log\phi_2(\mathbf z_t)-\log\left|\det{\partial T_\theta^{-1}(\mathbf r_t;h_t)\over\partial\mathbf r_t}\right|,
\qquad \mathbf z_t=T_\theta^{-1}(\mathbf r_t;h_t).
\tag{3}
$$

Here $T_\theta$ includes the fixed residual scaling when evaluating densities in dB. Fit on genuine training targets via exact likelihood. Test forward/inverse agreement, opposing log determinants, finite gradients and sampling on CUDA. Given this two-number outcome and eight training dates, the flow is the primary generator because exact likelihood and sampling require only a few small transformations. [Durkan et al., Neural Spline Flows](https://proceedings.neurips.cc/paper_files/paper/2019/hash/7ac71d433f282034e088473244df8c02-Abstract.html)

For the second genuine generator, implement **conditional residual diffusion** with the *same* inputs, anchor, outcome scaling, masking and day weights. For training residual $r_0$, noise $\epsilon\sim\mathcal N(0,I_2)$ and a uniformly drawn diffusion index $j$, fit a two-hidden-layer time-conditioned MLP by

$$
r_j=\sqrt{\bar\alpha_j}\,r_0+\sqrt{1-\bar\alpha_j}\,\epsilon,\qquad
\mathcal L_{\rm diffusion}
=\mathbb E\lVert\epsilon-\epsilon_\psi(r_j,j,h_t)\rVert^2 .
\tag{4}
$$

Use 100 training steps with a cosine cumulative schedule (offset 0.008, per-step noise variance capped at 0.999), sinusoidal step embeddings and 20 deterministic DDIM reverse steps from different Gaussian draws. Include the terminal noise step and return the final denoised residual in dB. The endpoint approximates a joint predictive law by iterative denoising. It costs more draws of the network than a direct flow sample. Benchmark both at the same number of joint draws, including timing. [Tashiro et al., conditional generation of missing observations](https://proceedings.neurips.cc/paper_files/paper/2021/hash/cfe8504bda37b575c70ee1a8276f3486-Abstract.html)

| Arm | Fit and information supplied when predicting | Required output |
|---|---|---|
| 1. Acoustic persistence | Use the last chronologically available earlier level. Learn its paired target-minus-last residual distribution from training, separately at each budget, with day/block weights. | Two-band draws, marginal quantiles and co-exceedance probability. |
| 2. Acoustic-only flow | Retrain the matched flow on earlier levels, timing and acoustic masks. Use the training mean for every AIS-dependent term. | Primary source-removal comparator. |
| 3. AIS-only flow | Retrain with four earlier traffic rows, target traffic and clock. Suppress every level, acoustic-derived baseline and acoustic availability pattern. | Score the identical targets. Reuse identical predictions across acoustic budgets. |
| 4. Fused direct quantile and event model | Same available inputs and anchor as the full flow. An MLP predicts seven ordered quantiles per band using positive successive increments and a joint event probability via a sigmoid head. Minimize mean pinball loss on standardized outcomes plus binary cross entropy with weight 1. | Fused **non-generative** comparator. Score predicted quantiles and direct event probability. |
| 5. Fused bivariate Student-t | Fit a regularized additive regression on GPU with the same anchor, elapsed ages, age-weighted earlier levels, current and earlier traffic summaries and traffic differences. Use additive locations and log scales in each band, bounded correlation and common degrees of freedom above two. | Strongest simple distributional benchmark. Use a shared chi-squared draw per pair when sampling the bivariate t. A good fit can answer the entire environmental question. |
| 6. Fused flow | Earlier measured levels, time-matched traffic, clock and masks, equations (2) and (3). | Primary joint generator. |
| 7. Fused flow without traffic adjustment | Retrain arm 6 with distance penalty and mean shift removed from (2). Keep raw AIS and the target traffic mean. | Isolates the contribution of the proposed equation beyond generic learned fusion. |
| 8. Fused diffusion | Same inputs and opportunity to use the anchor, equation (4). | Second joint generator, including full held-out scoring and measured inference cost. |

Use the provided GPU implementation of equations (1) and (2) as the reference for `PortiaBands` and `traffic_adjusted_anchor`. Import from `plan/fusion_kernels.py` or move the tested kernels into the package and update imports consistently. The analytical checks include in-band tones, amplitude scaling, silence, and source-removal limits. Run them with the selected GPU before feature extraction.

~~~bash
python plan/on_ada.py plan/fusion_kernels.py --self-test
~~~

**Fitting budget and seeds.** Use common example weights (sample training day uniformly, block uniformly within day, then target uniformly) and a balanced mixture of the three acoustic budgets. For AIS-bearing models use 25% whole-panel dropout during training and masks to represent loss. Fit one budget-conditioned set of weights per seed in each neural arm. The same target under multiple masks stays in its assigned partition. Use training seeds 17, 29 and 43, an AdamW learning rate of 0.001, weight decay 0.0001, effective batch size 256 and a maximum of 80 epochs with patience 10. Define an epoch as enough sampled examples to cover the training target count times three budgets, rounded to full batches. Use a common validation WIS rule averaged equally over the three budgets. Compare two widths (32 and 64) at tuning seed 17 per neural family and fix the chosen setting before the other seeds. To keep the main source contrast matched, choose one width shared by the four flow arms, e.g. lowest mean of their four validation WIS values. Break ties with the smaller width. Give the Student-t two prespecified ridge settings (0.001, 0.01) and the same validation rule. Fix the initial traffic-mean ridge at 0.01 with continuous features scaled, cubic basis knots at weighted training quartiles, remove constant columns and use the weighted least-squares **mean** plus ridge on nonintercept coefficients. Freeze settings before test access. Log optimization or identifiability failures. The direct event threshold must be available from training before fitting arm 4.

**Repetitions and test matrix.** For each arm score all cleaned targets at $k=1,2,4$, including the main fully observed AIS condition. Use 4,096 paired draws per stochastic arm, target and optimization seed in bounded CUDA chunks. Use validation to check Monte Carlo stability at 8,192 draws before locking. Freeze draw seeds by target and repetition, use common initial draws between flow removal arms, and check that changing chunk size preserves predictions within sampling tolerance. Compute a proper score for each of the three fitted seeds and average **scores** within target to estimate mean performance over these fits. Record per-seed results. Deterministic baselines count once. Seeds and sample draws do not increase the number of recording days.

| Stress test | Fixed change | Paired comparison |
|---|---|---|
| Reduced acoustic sampling | Same targets and AIS, nested $k=1,2,4$ earlier clips. | Full curves for all arms. Repeat with mask seeds 29, 43 and 71 using the locked weights. |
| Missing AIS feed | In each test day rank blocks by a separate frozen SHA-256 seed and hide all five rows in the first floor(half). Remove derived traffic features too. Preserve audio and targets. | Compare masked and original predictions on the exact same withheld blocks. Score the whole test cohort as a second description. An observed class absence is distinct from a feed outage. |
| Wrong-time AIS | For each test day, UTC two-hour bin and target minute slot (5 to 9), deterministically rotate entire five-row panels between distinct eligible blocks. Keep recipient audio and times, recompute all traffic-derived features including the anchor, and record eligible IDs. | Compare to the correctly aligned panel on the identical eligible records. Singletons contribute to neither side of this control. A persisting gain may reflect day/time or traffic prevalence. |
| Equation and source removals | Use independently fitted arms 2, 3 and 7. | Pair each with arm 6 for identical targets and mask seeds. Show both source contributions. |

Use, for example, the literal tags `ais-outage-20261210` and `ais-shuffle-20261210` followed by the ISO block key to derive the two deterministic rankings. Rerun the two AIS stress tests at all budgets for the main mask. Use alternate acoustic mask seeds on the full-AIS cohort. Train once per declared fit and reuse fixed weights for stress tests. Audit denominator equality per comparison. Check the distribution of actual AIS changes, event support and recorded gain settings. If primary MMSIs are available, a descriptive score on test targets whose *primary* MMSI was absent from training is optional, with its denominator. This subset alone cannot establish novelty of every vessel in a mixed scene.

## 7. Score, quantify variability and decide what can be claimed

For each band evaluate the median and central 50%, 80% and 90% predictive intervals in original relative dB. Define $[v]_+=\max(v,0)$ and use the following primary proper score, lower is better.

$$
\begin{aligned}
IS_\alpha(y)&=(u_\alpha-l_\alpha)+\frac{2}{\alpha}
\{[l_\alpha-y]_++[y-u_\alpha]_+\},\\
WIS(y)&=\frac{\tfrac12|y-q_{.5}|+
\sum_{\alpha\in\{.50,.20,.10\}}\tfrac{\alpha}{2} IS_\alpha(y)}{3.5},\\
G(k)&=\frac{1}{D}\sum_{d=1}^{D}\{S_{d,\mathrm{audio}}(k)-S_{d,\mathrm{fused}}(k)\}.
\end{aligned}
\tag{5}
$$

In each model's $S_d$, average over two bands per target, target windows per block, then blocks in that date. Give each date equal weight in $G$. The primary estimate is $G(1)$, the sparsity interaction is $G(1)-G(4)$. The seven required quantiles are .05, .10, .25, .50, .75, .90, .95. Unit-test zero score for a perfect point forecast and positive penalties for observations below and above known intervals. [Bracher et al., weighted interval score](https://doi.org/10.1371/journal.pcbi.1008618)

Use two secondary diagnostics. (1) Empirical coverage and average width of the 80% predictive interval for each band. Report both to detect intervals that cover well by being excessively wide. (2) Brier score $(p-e)^2$ for both recorded levels exceeding their own day/block-weighted **training** 75th percentiles, where $p$ is the fraction of joint draws above both thresholds, or the direct model's event probability. Use the same hierarchical weighting and report event counts per date. Thresholds describe relatively high recorded noise. An independent product of marginal exceedance rates is not a joint sampler. Lock the sample-based quantile convention (e.g. linear ranks for draws and inverse weighted empirical CDF for training thresholds).

**Uncertainty.** Five test dates span three calendar runs (May 29-30, June 9-10 and June 12). Display the five paired daily gains, their mean, the range of daily gains, all leave-one-date-out means and the three leave-one-run-out means. These ranges are descriptive. There is no support here for a population-level 95% interval treating the clips or seeds as independent. Identify a central 80% *predictive interval for a window* clearly in every caption. If a separately declared replication one day supplies the prespecified minimum of eight reasonably independent test days, compute a paired day-cluster percentile interval using 10,000 resamples, seed 20261210, and report sensitivity to whole consecutive-run resampling. Nothing in the current analysis depends on obtaining that replication.

**When to recommend the neural generator.** On validation, select the stronger of arms 4 and 5 at the primary $k=1$ contrast, using mean WIS across fitted seeds after each model's tuning. Report both test comparisons. Claim a consistent advantage on these dates only if comparator-minus-flow mean WIS is positive, all leave-one-date-out means are positive, joint-event Brier is lower and absolute 80% coverage error per band worsens by at most five percentage points. An equal or better Student-t or direct model favors the simpler explanation. A gain from AIS with no improvement from arm 6 over arm 7 supports fusion but leaves the adjustment unproven. A favorable $G(1)$ alone cannot identify a cause of the measured noise.

## 8. Build the figures and paper from the real predictions

**Main figure. How the value of AIS changes with acoustic sampling.** Panel A plots paired daily acoustic-only minus fused WIS at one, two and four clips. Draw the five identified day curves lightly, the equal-date mean prominently and a horizontal zero reference. Use distinct point shapes/direct date labels. Show the interaction with its sign and units in the caption. Panel B shows joint 50%, 80% and 95% predictive-mass contours for acoustic-only and fused flow on the same axes for a single withheld target at $k=1$, alongside its subsequently observed two-band point and the training thresholds. Choose the target before outcome access as the lexicographically smallest SHA-256 of `figure-main|<window_id>` over final test IDs. Use optimization seed 17. Fix common axis limits using training quantiles plus padding, expanding if needed to display the actual held-out point and both distributions. Compute grids/contour mass on GPU from the exact conditional density and the grid-cell area. Extend the grid until integrated mass exceeds 0.995 or report numerical failure. Rendering receives the finished grid. Label the point as one example. Submit the result even if the two contours coincide or the day gains are negative.

**Main table. What each source contributes.** Rows for all eight arms, columns for WIS at 1/2/4 clips, $G$ relative to acoustic-only at one clip where defined, 80% coverage by band and joint-event Brier at one clip. Use a compact grouped header and one footnote with direction, common number of dates/targets and descriptive scope. Report interval widths and timing alongside in text or the reproducibility supplement. Calculate numbers once, emit the LaTeX table and CSV from the same unrounded results. Support the equation claim with its own paired difference in the text.

Create three additional reproducible figures for the project. Include (a) the observed day-support timeline, updated with a before/after-WAV layer, (b) a ten-minute example showing actual observed clip extents, guard, selected and hidden slots, with aligned aggregate AIS counts underneath, and (c) a calibration plot by band with nominal versus observed coverage, interval widths, and a joint-event reliability strip with bin counts. Compute all histogram bins, coverage and uncertainty on GPU before rendering. Indicate gaps explicitly. Use partial transparency only for background curves. Apply a colorblind-safe palette, e.g. navy `#253C54`, teal `#007A74` and vermilion `#B74A26`, plus line types and direct labels for grayscale. Export vector PDF and SVG for the paper figures and a 300 dpi PNG for slides. Save the plotting code, figure input tables and cohort/configuration hashes. Inspect at final printed size (roughly 8-10 pt interior labels), including grayscale. Avoid 3-D surfaces and smoothed lines over missing observations. [Actual pre-WAV support figure](manifest_support.pdf)

**Conference template.** Download the LaTeX archive linked from the official submission page and its A4 PDF example. Retain the original archive and its SHA-256. The author page supplies the archive link. The executing workstation must retrieve the template package. Check it is a ZIP, extract into a separate directory, compile the supplied example and inspect its class, options, bibliography and engine. Base `manuscript/main.tex` on the working example. Keep source-package licensing alongside it. Match the single column layout and A4 geometry in the official sample. The sample puts captions below figures and above tables, limits the abstract to 250 words and allows up to eight keywords. Use the official class configuration for references, margins, headers and page numbering. Target exactly six pages including all figures, tables and references. The conference recommends up to six pages and lists January 25, 2027 as the submission deadline. The sensor data fusion and deep learning topic fits the paper directly. [Author instructions](https://icasis.org/Sub.html) | [Official LaTeX ZIP](https://icasis.org/file/Latex%20template.zip) | [Official A4 sample](https://icasis.org/file/ProcSPIETemplate_A4.pdf) | [Scope](https://icasis.org/Cfp.html) | [Dates](https://icasis.org/)

~~~bash
mkdir -p manuscript/vendor
curl --fail --location --retry 3 --output manuscript/vendor/icasis-latex.zip \
  'https://icasis.org/file/Latex%20template.zip'
unzip -t manuscript/vendor/icasis-latex.zip
sha256sum manuscript/vendor/icasis-latex.zip > manuscript/vendor/icasis-latex.sha256
~~~

Once the template and bibliography build are confirmed, compile from `manuscript/` (typically `latexmk -pdf -halt-on-error -file-line-error main.tex`). Verify the exact page count and A4 size with `pdfinfo`, embedded fonts with `pdffonts`, figure and citation references in the final log, then rasterize all six pages to inspect clipping and readability. Honor the actual template's build instructions if different. Use confirmed author names and affiliations only. A draft can identify pending authorship clearly. Deliver `manuscript/main.tex`, the bibliography, generated figure/table sources and `manuscript/main.pdf`. The task ends with a reviewable first draft.

| Target page | Content and evidence |
|---|---|
| 1 | Title, abstract with measured effect and denominator, environmental motivation, closest prior work, precise hypothesis. |
| 2 | PORTIA release versus campaign size, fixed days, selection, time guard, calibration and outcome equation (1). |
| 3 | Prediction-time features, original equation (2), conditional flow and diffusion, simpler alternatives. |
| 4 | Comparisons, missingness, scores, uncertainty and main table. |
| 5 | Main two-panel figure, both source removals, adjustment and sparsity interaction, calibration. |
| 6 | Interpretation including null findings, limitations of the sampled dates and relative units, reproducibility and references. |

**Proposed title.** How much do commercial traffic data add to underwater noise estimates when hydrophone sampling is sparse?

**Pitch to send.** We can use recordings from the Port of Valencia to test whether commercial traffic reports help estimate underwater noise when a hydrophone is sampled intermittently. For every withheld three-second recording, we would give a model one, two or four earlier recordings and the traffic summaries available for those times and the target. A conditional generator would estimate the joint distribution of noise in the 63 Hz and 125 Hz bands, including the chance that both are elevated. The public manifests identify 741 candidate target clips across five held-out dates before waveform checks. Comparing predictions for those same clips against acoustic-only, traffic-only and conventional statistical models would show what each source contributes and whether a neural generator is warranted.

## 9. Two-week execution schedule and completion checks

| Dates, 2026 | Work and checkpoint |
|---|---|
| Dec 10-11 | Run the Ada probe and analytical checks. Reproduce the manifest audit. Acquire the official template and compile its sample. Fetch missing WAVs selectively, saving verified progress. |
| Dec 12-13 | Verify all WAV headers/hashes, embargo, gain evidence and duplicates. Freeze final IDs, masks and attrition. Compute GPU features, pass leakage and normalization checks. |
| Dec 14-15 | Fit training-only transforms and out-of-fold anchors. Implement persistence, Student-t and direct quantile/event heads. Validate scoring and checkpoints. |
| Dec 16-17 | Train matched flow arms, the equation ablation and diffusion. Measure per-epoch time/peak memory and project the remaining GPU queue. Fit each prescribed seed. |
| Dec 18-19 | Finish validation and Monte Carlo checks. Lock settings, thresholds, comparison and figure IDs. Run held-out predictions at all budgets, source removals and stress tests. |
| Dec 20-21 | Finish any remaining locked runs. Compute scores, daily effects and calibration. Regenerate the table, composite and supplementary plots from saved predictions. Draft methods and results in the official template. |
| Dec 22-23 | Repeat aggregation and the clean LaTeX build. Review every numeric claim against the output files, check plots at print size, and deliver the six-page PDF plus sources. |

Implement one resumable entry point, for example `scripts/study.py`, with CPU-hosted bookkeeping stages `acquire`, `freeze`, `render` and `paper` and CUDA stages `signal-qc`, `features`, `fit`, `predict` and `score`. Names here specify the CLI to implement. Expose a status command listing incomplete (arm, seed, budget, stress, mask) records. Use data/config/seed hashes in paths, write outputs and completion records atomically, and invalidate descendants after upstream cohort changes. A resume should skip only artifacts with verified checksums. Keep raw public WAVs in a local cache outside git.

~~~bash
python scripts/study.py acquire
python plan/on_ada.py scripts/study.py signal-qc
python scripts/study.py freeze
python plan/on_ada.py scripts/study.py features
python plan/on_ada.py scripts/study.py fit
python plan/on_ada.py scripts/study.py predict
python plan/on_ada.py scripts/study.py score
python scripts/study.py render
python scripts/study.py paper
python scripts/study.py status
~~~

Deliver the cleaned cohort and exclusions, locked config and masks, hardware/feature/fit receipts, checkpoints, target-level quantiles/probabilities and day-level scores, figure-source tables, vector figures, reproducible run commands, and a clean six-page draft. Each row of the prediction store identifies target, block, day, arm, optimization seed, budget, acoustic-mask seed and AIS condition. Keep observed target values in a separate scoring join. Save joint draws or their reproducible seeds and generator versions for the preselected figure. Add a reconciliation test that re-creates the table from target-level outputs. Mark any remaining blocker, exact denominator change or failed fit explicitly. The success criterion is a verifiable experiment and manuscript, independent of which model wins.


