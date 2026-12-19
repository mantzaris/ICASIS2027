# Ubuntu system dependencies

The tested Python stack targets x86-64 Linux. On a RunPod GPU pod, run `nvidia-smi -L` in the container. The CUDA-enabled PyTorch wheel and its user-space CUDA libraries come from the [pinned Python requirements](requirements.txt). The host provides the GPU driver. The original environment reported driver 590.48.01 and PyTorch 2.10.0+cu128. [GPU and environment receipts](results/preflight)

## Training, prediction and scoring

Use Bash, Git, CA certificates, a working NVIDIA driver and Python. Ubuntu 24.04 provides Python 3.12 and its venv module. If a minimal image lacks these packages, install them from an administrative shell:

```bash
apt-get update
apt-get install -y ca-certificates git python3 python3-pip python3-venv
```

Then run `bash scripts/setup_runpod.sh` in `acousticFusion/`. It creates `.venv`, installs the pinned wheel set from PyPI, runs `pip check`, and checks the actual PyTorch build and GPU access. A pod image with PyTorch 2.8 can keep that environment. Activate the new one with `source .venv/bin/activate`.

Set `VENV_DIR` to place the environment elsewhere, for example on a mounted persistent volume with enough free space for a 7 GiB installation plus wheel download space. On older Ubuntu images without a Python 3.12 command, the script uses the existing `python3 -m pip` to bootstrap pinned uv and a managed Python 3.12.3 beside the venv. It needs network access to PyPI and the Python distribution download. Pinning covers Python packages for this platform. Save the driver and physical GPU UUID with each run. [PyTorch release](https://pypi.org/project/torch/2.10.0/) · [RunPod storage options](https://docs.runpod.io/pods/storage/types)

## Publication figures

The `figures` stage uses the pinned NumPy, Matplotlib and Pillow wheels, the noninteractive Agg backend and DejaVu Sans. Matplotlib includes this font. To also make the font available system-wide on a minimal Ubuntu image, use `apt-get install -y fontconfig fonts-dejavu-core`. This stage runs headless, with no TeX installation.

## Optional manuscript build and PDF inspection

Install the typesetting and inspection tools only when building the manuscript:

```bash
apt-get install -y latexmk texlive-latex-base texlive-latex-recommended texlive-latex-extra texlive-fonts-recommended poppler-utils
```

These packages supply pdfLaTeX, BibTeX, the packages used by the SPIE class (including `authblk`), and the Poppler utilities `pdfinfo`, `pdffonts` and `pdftoppm`. The conference class, bibliography style and figure PDFs are already in `manuscript/`. To test a typeset copy outside the submission directory, run:

```bash
paper_dir=$(mktemp -d)
unzip -q manuscript/*-submission.zip -d "$paper_dir"
(cd "$paper_dir" && latexmk -gg -pdf -halt-on-error main.tex && pdfinfo main.pdf)
```

This last example also uses the Ubuntu `unzip` package.
