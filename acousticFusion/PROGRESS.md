# ICASIS 2027 acoustic fusion progress

## 2026-12-10 | Inputs, device access and publication format

* Reproduced the three-task manifest audit from the repository's public ZIPs. The original Downloads/maritimeData folder was empty. Both the full audit and candidate list matched the handoff byte for byte. The 762 candidate blocks contain 3,048 context and 3,520 target WAV IDs. Before waveform checks, 741 targets fall on the five fixed test dates.
* The workstation lists NVIDIA RTX 5000 Ada Generation at 0000:09:00.0 on a Thunderbolt-connected enclosure. The shell lacks NVIDIA device nodes. Both the device probe and the equation-check launcher stop at nvidia-smi, before any numerical work. No experimental timing or VRAM has been measured.
* Downloaded the official ICASIS LaTeX archive and sample and the PORTIA v2 general metadata. The metadata ZIP matches the published MD5. It gives counts and distance summaries but supplies no deployment gain history or end-to-end calibration.
* Built the unchanged conference example using latexmk and BibTeX. The archive selects US Letter by default and documents a4paper as an alternative. The separately published PDF, although named A4, has a US Letter media box. Use the supplied class with a4paper for this manuscript.
* The date and split counts in this checkpoint are metadata evidence only. A completed waveform inventory, frozen post-QC cohort, measured test scores and empirical claims require the real recordings and the selected GPU.

## 2026-12-10 | Control support, software and manuscript

* Applying the predeclared hash order to candidate blocks assigns 78 of 160 test blocks (361 of 741 targets) to simulated AIS outage. A same-day, same-two-hour-bin, same-minute-slot donor exists for 733 targets. Eight singletons have no partner. These are pre-waveform counts. The freeze stage recomputes all assignments after QC.
* Implemented local/HTTP split-ZIP64 retrieval, PCM header validation, CUDA-only signal and model stages, fits and source removals, joint sampling, controlled prediction, separate scoring, target-export reconciliation and figures. CUDA code is unexecuted in this workspace. No WAV present on the accessible workstation matched the candidate set; the earlier project Git tree contains no native WAVs. The selective acquisition attempt stopped during Zenodo name resolution.
* Built a six-page A4 feasibility manuscript with references in the official class, two figures from actual manifest records and a table of control eligibility. It explicitly distinguishes its measured metadata findings from the empirical fusion question.
* The original checkout is mounted read-only. The local staging repository is on main. Direct git transport cannot resolve github.com and the connected GitHub application returned HTTP 403 for the first write. No remote commit has been confirmed.

## 2026-12-10 | Reproducibility and transfer checks

* Regenerated the actual metadata figures and table and rebuilt the paper twice. The PDF, vector and raster figure exports and generated table were byte-identical. The final feasibility PDF has six A4 pages including eight references and 17 embedded fonts. Inspected all six pages and checked the final LaTeX log for unresolved references and overflowing boxes.
* Tested a synthetic multi-disk ZIP64 container at the byte-envelope level, native 16/24/32-bit WAV headers and truncated header/payload handling. Verified that candidate masks and donors are invariant to block enumeration order and every wrong-time match uses a different block in the required day, two-hour period and target slot. No signal transform or learned model was run for these host-side checks.
* The full pipeline was invoked. Its Ada launcher exited before the CUDA probe because the device nodes are unavailable in this session. Zero verified WAVs and zero of 396 planned prediction outputs are present. There is no measured GPU runtime, VRAM, calibration score or fusion result. The public-data path is ready to resume from a network-enabled terminal.
* Tested the main-only checkpoint importer against a disposable copy of the original repository layout, including a conflicting preexisting file and unrelated local notes. It preserved both. Nothing was written into the original read-only checkout.

## 2026-12-10 | Wrong-time traffic audit and workstation continuation

* Among 733 eligible wrong-time matches, 676 replace the target row with a different vessel count or class vector. In 722 matched five-row panels, at least one row changes by those criteria. Only 11 panels retain all five count/class vectors, and those can still differ in reported ranges. This is an audit of the released annotations before waveform QC.
* Saved the six-page paper containing those counts, its figure sources and reproducibility hashes. Repeated the clean typesetting and figure builds after the final change. No acoustic outcome is available.
* Added a single workstation command which fast-forwards the original main checkout, preserves identical or unrelated existing files, performs the GPU-only study and attempts main-only pushes at acquisition, freeze, fit, prediction and final paper checkpoints. Verified the commit and push behavior against a disposable local Git remote, including preservation of unrelated staged changes.

## 2026-12-10 | Physical workstation verification

Imported the earlier main-only checkpoint after verifying that the incoming files matched all existing paths. The Thunderbolt RTX 5000 Ada passed the launcher's FFT and gradient checks at PCI 00000000:2F:00.0. The CUDA tests returned −23.0103 dB for each in-band 0.1-peak tone and −120 dB for silence. The flow inverse, Jacobian, gradients and WIS checks passed. The full numerical check took 0.53 s with 76,423,168 bytes of peak allocated VRAM. Receipts and the package versions are in results/preflight.

The three manifest archives were in acousticFusion/data. The fresh audit matched the original JSON and block list byte for byte. The official LaTeX ZIP and PDF sample matched the stored copies. A fresh build of the original example produced six US Letter pages. The paper uses the class's documented A4 option. The public PORTIA server accepted a byte-range request for the audio.

## 2026-12-10 | Waveform retrieval and GPU runner

The Zenodo split ZIP64 directory contains all 6,568 selected filenames. Its multipart byte-range interface returned native WAVs that passed the central-directory CRC and size checks. Verified files have individual SHA-256 receipts. A May 16 header records four channels, 32-bit PCM, 32 kHz and 96,000 frames. Acquisition resumes from completed files.

Before fitting, the physical Ada passed tests of weighted training quantiles, three-fold date cross-fitting, source masking, all seven optimized arms, empirical persistence, flow inversion, joint sampling and score conventions on artificial tensors. The tests caught and corrected a PyTorch searchsorted API error in the earlier checkpoint. Training records per-epoch validation WIS and time. The forecast export stores lossless per-target results by arm and separate observed levels for table reconstruction.

## 2026-12-10 | Checkpoint replay and publication checks

Interrupted an artificial diffusion fit after epoch three and resumed from disk on the Ada. The final eight model-state tensors and validation WIS at all three budgets matched the uninterrupted fit bit for bit. The public receipt is in results/preflight/checkpoint-replay.json. CUDA profiling also captured real device kernels. The study now preserves completed stage measurements on resume and publishes a small kernel summary while keeping profiler traces local.

Fetched the conference template and sample again, checked them against the archived originals, compiled the untouched example and reviewed all six example pages. The independently supplied PDF sample has five US Letter pages. The example uses US Letter by default and the class supplies an A4 option. The paper uses A4.

## 2026-12-10 | Pre-fit reporting specification

The paper generator now takes its cohort table, date- and run-omission ranges, alternate acoustic masks, traffic-outage and wrong-time differences, per-band coverage, and timing from saved results. The outcome store is separate from the prediction exports. The empirical text and plots require completed predictions. More than half of the public WAVs have already passed their individual archive checks.

## 2026-12-10 | Portable reproduction path

The clean-export check takes a Git archive of main, removes the generated manuscript material from the export, then rebuilds it using the compact forecasts and observed levels. The full WAV cache and model checkpoints are kept locally. The distributed compiled template example matches the new workstation receipt.

## 2026-12-10 | Verified audio and frozen cohort

Retrieved all 6,568 selected PORTIA WAVs, totalling 10,088,736,992 bytes. Size, CRC and SHA-256 were checked before signal processing. GPU QC retained every window and found 6,568 distinct canonical channel-zero PCM hashes. The freeze on main at d39c02d fixes 762 blocks and 2,125 training, 654 validation and 741 test targets. The five test dates contribute 149, 235, 135, 173 and 49 targets. All 15 dates pass the prespecified support floor. The compact per-file waveform ledger, date allocations, nested slot orders, outage blocks and wrong-time donors are in results/cohort. The empirical manuscript now uses the post-verification cohort and draws its results from saved predictions.

While fitting and before examining held-out scores, we specified a descriptive check motivated by the waveform ledger. We will compare the paired acoustic-only minus fused WIS on targets with no digital rail sample, on targets whose retained earlier recordings also avoid the rails, and on dates with and without the prespecified 6 dB broadband median-shift flag. Each subset uses the original date/block weighting over its own eligible rows. These diagnostics do not change the frozen primary cohort, training or model selection. A broadband change alone cannot identify a change in recorder gain.

## 2026-12-10 | Locked validation and held-out results

The Ada completed 28 optimized fits plus the empirical persistence fit. Validation chose width 32 for the flow, direct and diffusion models, 0.01 for the Student ridge, and the direct quantile model for the prespecified conventional comparison. The lock was pushed before held-out predictions. The 396 stored shards cover eight arms, all three budgets, four acoustic masks, three optimization seeds for the fitted models, and the outage and wrong-time controls. One complete prediction pass took 98.04 seconds. The fit and validation stage took 282.31 seconds and peaked at 332,146,688 bytes of allocated CUDA memory.

The primary one-clip WIS gain from adding AIS was −0.395 dB, with the audio-only and fused models at 3.866 and 4.260 dB. Two- and four-clip gains were −0.312 and −0.214 dB. The one-minus-four interaction was −0.181 dB. Four of five daily primary comparisons favored audio alone and so did every date and run omission. The fused generator's 80% intervals covered 59.5% and 48.8% across the two bands. Persistence, direct quantiles and the fused Student model all had lower one-clip WIS than the fused flow. The denoising model's prediction intervals averaged 2,232 and 2,020 dB, and its very large error was also present on validation.

At least one channel-zero sample reached a digital endpoint in 5,431 of the 6,568 WAVs, representing 0.1435% of samples overall. Restricting to 213 targets with endpoint-free earlier and later recordings gave a one-clip gain of +0.015 dB. Three test dates had broadband median-shift flags. The test medians in both target bands were below the training medians. Of the 52 two-band high-level events, 47 occurred on May 30. The paper treats these as distribution and measurement limitations.

The lossless exports contain 292,908 target-condition-seed forecasts. Reconciliation from those files and a separate observation file matched all table entries within 4.55e−13. The source-removal, chunk-size and held-out-label permutation checks passed. The selected contour grid integrated to 0.99977 and 0.99971. Historical feasibility notes above describe earlier work before waveform acquisition and are superseded by these empirical results.

## 2026-12-10 | Repeat aggregation and print review

Repeated the CUDA score, forecast reconciliation, figure rendering and LaTeX build after final typesetting. The results table and six-page A4 PDF matched the first final build byte for byte. Reviewed all six pages and the main figure in grayscale. The paper contains nine references, a 158-word abstract and 20 embedded fonts. The public execution record covers the actual GPU stages, 32 CUDA traces and 28 training histories. The native WAVs, raw model checkpoints, prediction tensors and full traces stay in the local cache.

## 2026-12-10 | Reproduction from the published files

The clean Git archive of empirical main commit 92b1bffd5e9d113d92990daa4cf8f9e6cbd634a2 contained the forecasts and separate outcomes. It reproduced all eight table rows on the Thunderbolt Ada with maximum absolute discrepancy 4.55e−13. The six-page PDF, TeX results table and twelve vector/raster figure files matched their published hashes byte for byte. The check ran without local WAVs or model checkpoints. Its receipt is portable-rebuild.json in the study results. All scientific and manuscript deliverables are complete.

## 2026-12-10 | Validation reversal and digital-endpoint revision

Used the saved results from study 865a9d51bcc0a7ad0f33 and the models, splits, forecasts and scoring recorded at 22cf8df. Across the two validation dates, subtracting fused WIS from acoustic-only WIS gave +0.047, +0.076 and +0.053 dB at one, two and four clips. On the five held-out dates the corresponding gains were −0.395, −0.312 and −0.214 dB. The one-clip held-out WIS worsened by 10.2%. At 125 Hz the nominal 80% interval narrowed from 20.12 to 14.53 dB and coverage fell from 68.1% to 48.8%.

Independently joined the archived acoustic-only and fused forecasts to the saved observations on the physical Ada. Applied the original date/block/target weights and the frozen primary mask. For all 741 targets in 160 blocks, the one-clip gain was −0.394783 dB. For 393 target waveforms without an endpoint sample in 147 blocks it was −0.270078 dB. For 213 pairs in 76 blocks where neither waveform reached an endpoint it was +0.014779 dB. All three sets span five dates. The near-zero estimate describes a selected subset. The evidence does not identify clipping as the cause of the primary result or establish equivalence.

The abstract on page 1 leads with the reversal and gives the three nested comparisons. On page 5, Table 3A compares partitions at each budget, Table 3B gives subset denominators and gains, and Figure 3A shows validation alongside each held-out date and the held-out mean. Table 4 preserves the date and calendar-run omissions. Page 6 discusses the lower recorded test levels as a possible explanation and what the results imply for an operator deciding whether to use AIS at this receiver.

Reproduced the PDF, tables and updated figure by rerendering the saved results. Verified the official A4 template, six pages including nine references, embedded fonts and a clean typesetting log. Inspected all six final pages and the grayscale main figure. The 38 checked study, acquisition-QC and cohort files matched the frozen commit byte for byte, as did the original training and scoring code.

A clean Git archive of manuscript revision fe92ac33fa39d2fbe397669ac74216440b1e7f32 reproduced 15 files byte for byte, including the reviewed six-page PDF, both LaTeX results tables and all four publication figures in PDF, SVG and PNG. Reconciliation on the Ada matched every entry in the original eight-arm table within 4.55e−13. The archive used the committed forecasts and measurements. The full receipt is in the study’s portable-rebuild.json.

## 2026-12-10 | Readability revision and second author

Added James H. Korris as the second author with the affiliation Creative Technologies Inc. Updated the PDF author metadata and checked both superscripts against the affiliations on the rendered title page. The 171-word abstract and the two conclusion paragraphs match the supplied wording in the PDF. Section 2 follows one recording through selection and waveform checks. Sections 3 and 4 explain how the two sources enter a forecast and how each forecast is scored.

Section 5 presents the validation reversal and the three nested waveform comparisons together in Table 3 on page 5. Its calibration paragraph reports the narrower intervals and lower coverage. Table 4 on page 6 retains the individual dates and omissions, with 47 of the 52 joint events on May 30 in the caption. The two sentences after the table describe the lower recorded levels on the test dates and the uncertainty about their cause. Section 6 closes with the paired comparison another station can use to evaluate accuracy and coverage.

Checked 23 supplied passages against the typesetting source and all three displayed equations against the original study. Rechecked the gains and 125 Hz calibration from the archived per-target predictions on the physical RTX 5000 Ada. The 48 checked study and cohort files and 37 method and plan files matched the frozen study commit. The repeat build reproduced all 15 included TeX inputs and the PDF byte for byte. Reviewed all six A4 pages and the main figure in grayscale. All nine citations resolved and all 22 fonts were embedded. The official class, bibliography style, type sizes and figure scales are preserved. Table 4 and its interpretation share page 6 with the conclusion and references.

A clean archive of the published manuscript commit edcd1132c5ee773f3be9207a62a2d23a3e6f86fc regenerated the six-page PDF, all 15 LaTeX inputs used by the manuscript and 12 publication figure files byte for byte. The Ada reconciliation matched all eight model rows from 741 separately stored target observations and their forecasts, with a largest absolute difference of 4.55e-13. The study’s portable-rebuild.json records the source commit and artifact hashes.

## 2026-12-11 | Traffic variation and adjustment

Restored two sentences. Section 2 reports that the vessel count or class mix changed in 559 of 741 held-out comparisons with the earlier clip. The frozen cohort recorded 109, 200, 92, 118 and 40 changes on the five test dates. The paragraph after Table 2 reports what the traffic adjustment contributed. Removing it lowered WIS from 4.260 to 4.203 dB with one clip, from 3.828 to 3.766 dB with two, and from 3.421 to 3.389 dB with four. The acoustic-only model had the lowest WIS at each budget.

Compared the full extracted text with the preceding PDF and verified that exactly the two supplied sentences were added. Adjusted the space around Figure 2 to retain six A4 pages at the existing type and figure sizes. Inspected every page and reproduced the PDF and its 15 included LaTeX files from the saved study.

A clean archive of manuscript commit e7a997e80723b9335086a88138d7623e12e60ba6 reproduced the reviewed PDF, 15 LaTeX inputs and 12 figure files byte for byte. The Ada check reconciled all eight model rows with the archived forecasts.

## 2026-12-11 | Self-contained conference manuscript

Consolidated the abstract, all sections, equations, captions and tables in manuscript/main.tex. The seven build inputs are main.tex, references.bib, spie.cls, spiebib.bst and the three cited PDF figures. A clean directory containing just these files produced the same PDF as the repository build using pdfLaTeX and BibTeX through latexmk. The study renderer refreshes five marked regions containing measured values and table rows. An editorial edit outside the regions survived regeneration.

Verified the conference's current LaTeX download against the archived package. The class and bibliography style match byte for byte. Centered the class's single-column text area on the A4 sheet and adjusted spacing around Figure 2 on page 3. All six pages reproduce the prior revision's text and page breaks, including the traffic-change count on page 2, the traffic-adjustment result on page 4 and both comparisons in Table 3 on page 5. Reviewed each page at 110 dpi and the main figure in grayscale. The PDF has a 171-word abstract, six keywords, nine resolved references, 22 embedded fonts and no overfull boxes. The publisher's Crossref record for the PORTIA descriptor has no assigned volume, which accounts for BibTeX's sole warning. [ICASIS submission instructions](https://icasis.org/Sub.html) · [Conference A4 specifications](https://icasis.org/file/ProcSPIETemplate_A4.pdf) · [PORTIA descriptor](https://doi.org/10.1038/s41597-026-08384-9)

Repeated rendering from the frozen study and typesetting. The master, PDF, inline-data receipt, score table and 12 figure files were byte-identical across the two checks. The verified PDF SHA-256 is 4949562ecf7fc6a0f1fd1366d8c0c7fc64a8b3702e3ea579c85565afb0a50f1a.

A clean archive of the published manuscript commit c75b8efe9764c25b6761276bb252444cf5f955cb regenerated the five inline regions, all 12 figure files and the PDF. The physical RTX 5000 Ada reconciled all eight model rows from the 741 target observations and their saved forecasts, with a maximum absolute difference of 4.55e-13. The seven-file source ZIP was unpacked and compiled independently with latexmk. Its PDF matched the reviewed copy byte for byte. [Portable rebuild receipt](results/studies/865a9d51bcc0a7ad0f33/portable-rebuild.json)

## 2026-12-11 | Manuscript title

Set the printed title and PDF metadata to “Does Fusion of Sparse Acoustic Recordings and Vessel Traffic Reports Improve Underwater Noise Estimates?” and inspected the two-line title on page 1. Compared the six A4 pages with the preceding PDF. The only visible change was the title. All nine references resolved, and the repeated manuscript build reproduced the PDF byte for byte.

The seven-file LaTeX source bundle and a clean archive of manuscript commit 4dc533ecac948fb6d0d538e59080950e3e5ae129 each reproduced the reviewed PDF byte for byte.

## 2026-12-11 | Scientific review of the editorial draft

Saved the review of main_2.tex as manuscript/main_2_reviewed.tex and manuscript/main_2_reviewed.pdf. Applied the two supplied paragraphs after Equation 3 and Table 2 first and compiled that six-page reference layout. Checked the monitoring records and selected WAVs, the eight training, two validation and five test dates, the interval scores and the missing or mistimed traffic controls against the frozen study. The complete text of Section 5, all three equations, all four tables and all three figures match the editorial draft.

Inspected all six A4 pages of the reviewed PDF. The sections, tables, figures and equations fall on the same pages as in the two-paragraph reference layout. All nine references appear on page 6 and all cross-references resolve. A clean build from the reviewed source, bibliography, conference styles and three cited figures reproduced PDF SHA-256 9dbc9600d5060e6c0398aaf8478b88e45b57174b3916cba43a2b94e725f370ed.

## 2026-12-11 | Paired generation and manuscript archive

Promoted the reviewed editorial source to manuscript/main.tex. The abstract now describes drawing plausible pairs of recorded levels at 63 and 125 Hz. Section 4 explains how residual pairs drawn from the conditional flow give an interval for each band and the probability of exceeding both thresholds. The seventh keyword is “conditional generative modeling.”

Archived the three original source/PDF pairs in manuscript/previous/ before editing. These SHA-256 values matched before and after archiving. Each archived source also rebuilt its own PDF byte for byte using the relative links to the shared bibliography, SPIE class, bibliography style and figures.

| Archived version | Source SHA-256 | PDF SHA-256 |
| --- | --- | --- |
| main | 4bf5a4f00476ecb12f1540cf3868acdb937232f1018b0f728f6c8c6f5f332749 | 342b49adc0b1490c4335e8fe37665395208fecfe56872c9784306a121b077133 |
| main_2 | aa2149127a2a8a4e61174e09da19f3ebc6297a3f236c4001e60d46f0b75fa449 | 23ebf8c4530a64fd2f5d049a7e6cd4f8b8a50285454e4409e4ef219c4b9e008c |
| main_2_reviewed | 5bd92c8b12c25e2de189df39dccec42ac018b5730e508985ff56376af1408c26 | 9dbc9600d5060e6c0398aaf8478b88e45b57174b3916cba43a2b94e725f370ed |

Clean-built and inspected manuscript/main.pdf. Page 1 shows the revised abstract, seven keywords and both authors. Page 4 shows the paired-draw explanation and the four alternatives with the diffusion citation. The paper occupies six A4 pages, with four tables, three figures, nine references and resolved cross-references. A build from the seven standalone source files reproduced the active PDF SHA-256 06168c2ca3de4112fc11667d1194d7aa7a990ff97e6e56c733a879d81d09403a.

## 2026-12-11 | ICASIS submission package

Set the printed title and PDF metadata to sentence case. The authors’ AI use disclosure appears verbatim after Section 6 and before the references on page 6. Reduced the space around Table 4 to accommodate the disclosure at the existing type size. Inspected all six A4 pages. The four tables, three figures and nine references appear on their original pages.

The submission archive at manuscript/ICASIS2027-Valencia-acoustic-fusion-submission.zip contains the active main.tex and main.pdf, references.bib, spie.cls, spiebib.bst and the three cited PDF figures. Verified all eight entries against the active files. After extracting the archive and removing its PDF, a clean LaTeX build reproduced the included PDF byte for byte. PDF SHA-256 `14c20efa4fdcf12cf846507a8aec677d9c1c54f4bbefe83345430758c463f684`. ZIP SHA-256 `484a432824ad67011dec602e6f38e11931f25d3680e86c805bb2a3fbe4921a38`.

## 2026-12-19 | Collaborator setup and pretrained models

Added the collaborator guide, explicit physical GPU selection and a forecast command that works from a clone with the published weights and held-out contexts. The released tensors total 2,627,588 bytes. Verified every fitted weight and both training-state files against the validation lock. On the original RTX 5000 Ada all 21 fits and the persistence baseline matched the archived one-clip forecasts exactly. A four-clip wrong-time and a two-clip outage replay also matched the corresponding fused forecasts. On a 4 GiB Quadro T2000 the numerical checks passed and both seed-17 one-clip flows generated all 741 forecasts. Their joint probabilities matched the archive and maximum absolute quantile differences were 0.000012 dB for acoustics and 0.000024 dB for fusion.

Included the compressed PORTIA member index to enable offline WAV import. A fresh acquisition ledger rebuilt from all 6,568 local WAVs matched the published inventory byte for byte. A bounded live download of one selected WAV from Zenodo matched the local file. The manuscript, forecasts, cohort and published scores retain their original bytes. [Collaborator guide](COLLABORATOR.md)

## 2026-12-19 | Original training state and split release

Published the original final optimizer checkpoints and best weights for every one of the 28 fits, plus all three feature/label pairs. Checked their bytes against the original receipts, target IDs against the frozen cohort, epoch histories against the published optimization records, and the best weights inside each final checkpoint against its corresponding fit. Restored each dedicated training RNG state on the original Ada. Reconstructed the training-only cross-fit preprocessing on that GPU and verified the all-training state tensor for tensor. The artifact inventory distinguishes the saved final-epoch optimizer from the best-validation weights. [Training artifact inventory and loader](results/studies/865a9d51bcc0a7ad0f33/pretrained/README.md)

## 2026-12-19 | Pinned Ubuntu environment

Captured the 39 direct and transitive packages for torch, NumPy and Matplotlib from the original Linux Python 3.12 environment. Tested the RunPod setup script in a new Ubuntu 24.04 virtual environment. It installed from public wheels, passed pip check, and reported PyTorch 2.10.0+cu128, CUDA 12.8, NumPy 2.2.3 and Matplotlib 3.10.0 with working GPU access. Tested the older-image Python 3.12.3 bootstrap separately. Documented the system dependencies for scientific stages, headless plotting, and optional TeX. [System requirements](SYSTEM_REQUIREMENTS.md)

## 2026-12-19 | Independent experiments on the released study

Added an experiment directory for archived-model replay, final-optimizer continuation, best-weight fine-tuning, and fitting new architectures. Each directory contains its own checkpoints, validation lock, forecast exports, scores, and figures. The walkthrough lists the exact dates, budgets, nested masks, optimization seeds, missing-AIS controls, scoring rules, and aggregation weights. Scientific stages run independently of manuscript typesetting. [Stage commands and extension protocol](EXPERIMENTS.md)

On the Quadro T2000, continued the three published fused fits from epoch 11 through epoch 13. Each restored AdamW advanced from step 275 to 325. Fine-tuned all three direct-quantile fits from their validation-best weights for one epoch using a fresh optimizer at learning rate 0.0001. A deliberately interrupted two-epoch diffusion continuation matched its uninterrupted counterpart exactly in final and best weights, AdamW moments, sampling and global CUDA RNG states, early stopping and validation WIS. [Repeat the restart check](scripts/check_continuation.py)

On the RTX 5000 Ada, a ninth-model trial using only the released tensors generated 450 prediction shards. All eight reference rows in the scored table matched the published table field for field. Independent reconciliation of the nine rows from exported forecasts and observations agreed to within 4.55 × 10⁻¹³. A separate raw-WAV run regenerated the six split tensors and all 21 selected weight files byte for byte, then reproduced the eight published score rows alongside a ninth architecture. A one-epoch replay of each fused-flow seed on the original Ada also reproduced its published best fit byte for byte and produced a new optimizer snapshot at that epoch. Rendering the published exports with TeX absent from the executable path reproduced all four figure PDFs byte for byte. The submitted paper, figures, published predictions, scores, cohort and validation lock retain their original bytes. [Example architecture](examples/paired_gaussian.py)
