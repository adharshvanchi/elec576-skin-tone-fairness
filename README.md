# Closing the Skin-Tone Gap in AI Skin-Lesion Triage

ELEC 576 final project — Ramadharsh Vanchinathan, Rice University.

**Question:** which low-cost mitigation (skin-tone color augmentation, balanced sampling, or Group DRO) most reduces the gap in skin-lesion malignancy detection between light (Fitzpatrick I–II) and dark (V–VI) skin?

- Training data: Fitzpatrick17k-C (cleaned Fitzpatrick17k)
- External test: Diverse Dermatology Images (DDI), never used for training or tuning
- Winner metric: smallest FST I–II vs. V–VI ROC-AUC gap on DDI, with overall ROC-AUC dropping ≤ 2 points vs. baseline

Project documents: [proposal](proposals/proposal-1-skin-tone-dermatology.md) · [dev plan](dev-plan.md)

## Repository layout

```
configs/    experiment configs (one YAML per run)
splits/     train/val/test CSVs (committed; images are not)
src/        data, model, training and evaluation code
scripts/    setup and utility scripts
results/    summary CSVs and figures (committed)
data/       raw images (gitignored)
runs/       TensorBoard logs and checkpoints (gitignored)
```

## Setup (Windows + WSL2, Ubuntu 22.04+, Python 3.10+, NVIDIA GPU)

1. **Windows:** install the latest NVIDIA driver. It provides CUDA inside WSL2; do not install a Linux NVIDIA driver inside WSL.
2. **WSL:** confirm the GPU is visible:
   ```bash
   nvidia-smi
   ```
3. **Clone inside the WSL filesystem** (not under `/mnt/c`, which makes image loading slow):
   ```bash
   mkdir -p ~/projects && cd ~/projects
   ```
   ```bash
   git clone <your-repo-url> elec576-skin-tone-fairness && cd elec576-skin-tone-fairness
   ```
4. **Create the virtual environment** (Ubuntu may first need `sudo apt install python3-venv`). If your shell sets `PYTHONPATH` (e.g. ROS), run `unset PYTHONPATH` after activating so outside packages don't leak in:
   ```bash
   python3 -m venv .venv
   ```
   ```bash
   source .venv/bin/activate
   ```
5. **Install PyTorch with CUDA** using the command generated at https://pytorch.org/get-started/locally/ (Linux, Pip, Python, latest CUDA).
6. **Install the remaining packages:**
   ```bash
   pip install -r requirements.txt
   ```
7. **Run the environment check** (writes `results/env_check.json`):
   ```bash
   python scripts/check_env.py
   ```
8. **Record exact package versions:**
   ```bash
   pip freeze > requirements-lock.txt
   ```

## Data

Download instructions are added in the data-pipeline stage. DDI is distributed by Stanford AIMI under a research-use agreement and must not be redistributed; it lives only in `data/`, which is gitignored.
