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
