# CLAUDE.md — ELEC 576 skin-tone fairness project

Context for Claude Code sessions on this project. Read this first, then `dev-plan.md`.

## Where the project lives
- **Owner machine:** the Windows desktop, inside WSL2 (Ubuntu 22.04, Python 3.10.12), with an NVIDIA RTX 4060 (8 GB). This clone is the source of truth.
- **Python env:** `.venv/` in the repo. ROS 2 Humble is sourced in `~/.bashrc` and sets `PYTHONPATH`; `.venv/bin/activate` unsets it. In non-interactive commands use `env -u PYTHONPATH .venv/bin/python ...`. Don't edit `~/.bashrc` (ROS is used for other work).
- The user reaches this session from their Mac or phone via Remote Control.
- A Mac copy exists as a **read-only backup**; never treat it as current.
- Repo: private GitHub repo `elec576-skin-tone-fairness`. The final report needs a public link, but **never make the repo public (or change its visibility) until the user explicitly asks** (decided Dec 3).

## Project in one paragraph
Solo ELEC 576 final project by Ramadharsh Vanchinathan (Rice University). Skin-lesion classifiers are less accurate on darker skin. **Core question:** which low-cost mitigation (skin-tone color augmentation, balanced sampling, Group DRO) most shrinks the gap? **Winner metric:** smallest FST I–II vs. V–VI ROC-AUC gap on DDI, with overall ROC-AUC dropping ≤ 2 points vs. baseline. Train on Fitzpatrick17k-C; DDI is external test only (held-out F17k-C subset until DDI access arrives). Primary goal is the course grade, so work should serve what the poster and report rubrics grade. Audience for conclusions: clinicians and health-equity researchers.

Full charter, decision log, data and paper links: `dev-plan.md`. Submitted proposal: `proposals/proposal-1-skin-tone-dermatology.md`.

## How to work with this user (agreed process)
- Work in **buckets** (B0–B7 in `dev-plan.md` §6). For each bucket: present a short plan → wait for approval → build → **checkpoint** showing code + summary, results/figures, and decision-log updates.
- Ask the **drift check** at every checkpoint (`dev-plan.md` §0).
- **Never assume a decision**: interview the user about any choice not already in the decision log, and record each decision with its date and reason.
- **No automatic commits.** Commit only when the user says so.
- **`dev-documentation.md`** explains each bucket (what happened, why, what to say in the presentation, likely questions) plus a glossary. Add a section at every bucket checkpoint.
- **`adharsh-tasks.md`** (gitignored, local only) is the user's single list of things only they can do (downloads, forms, emails, decisions). Add to it whenever something needs the user; keep it current.
- DDI images are under a no-redistribution agreement: they stay in `data/` (gitignored) and are never used for training, tuning or threshold selection.
- `project-rubric.md` is kept **locally** in this clone for review and rubric checks, but is gitignored (it contains a course password). Never commit it or quote the password. It was committed by mistake; on Dec 1 it was purged from git history and the cleaned history was force-pushed (see `dev-plan.md` §8).
- Rubric inconsistencies to confirm with course staff: Step 2 says presentations are Dec 11/12 while the rest says Dec 9; the poster due date is written as "2025".

## Status (Dec 6)
- B0 (charter) approved Nov 24.
- B1 done Dec 1 (pending user checkpoint sign-off): env check passed on the RTX 4060; results in `results/env_check.json`, versions in `requirements-lock.txt`. All three backbone candidates fit at batch 32.
- **Project data = F17k-C and DDI only** (Dec 6). Only F17k-C images from one of its two source websites (DermaAmin) are used; the other site's images are not used anywhere. DDI (`data/ddi/`, gitignored) is the only external test; per-image DDI outputs go in gitignored `results/preds_ddi/`. Never add other datasets or mention them in project files (pretraining-weight names and cited paper titles excepted).
- B2 closed Dec 2: splits in `splits/`, stats in `results/split_stats.md`, images extracted to `data/f17k/` (re-create with `scripts/prepare_images.py --zip data/archives/Fitzpatrick17k_CategorizedAbbrvs.zip`). Decided Dec 1: 3-way label scored by P(malignant); unknown-FST images dropped. Images come from the Zenodo 11101338 zip, downloaded by the user (Zenodo blocks this machine).
- B3 closed Dec 2: backbone DINOv2 ViT-S/14; baselines show no significant skin-tone gap, so B4 adds a case-mix analysis; winner = smallest absolute gap. Figure 1 at `results/figures/fig1_baseline_gap.png`.
- B4 closed Dec 2: winner rule = eligible (AUC drop ≤ 2 pts) and |gap| smaller than the baseline's; E5 cut. Judged on DDI since Dec 6: `python scripts/predict_ddi.py`, `python -m src.evaluate`, `python scripts/b4_report.py --poster` → `results/b4_winner_table.md`, Figure 3 `results/figures/fig3_gap_by_method.png` (internal test: `--split test_internal`).
- B5 closed Dec 2: Grad-CAM on DINOv2 hooks `blocks[-1].norm1` (CLS-only head gives zero gradient on last-block outputs). Figure 4 at `results/figures/fig4_gradcam.png`; `python scripts/fig_gradcam.py`; center-share check on DDI `python scripts/gradcam_center.py`. Figure 4 examples come from the internal F17k-C test (DDI images can't be redistributed).
- B6 closed Dec 3 (poster to be reviewed by the user in the final review; poster-sized figures added Dec 3): Figure 2 (`scripts/fig_pipeline.py`), poster source `poster/poster.tex` (tikzposter 48×36 landscape), talk `poster/talk-script.md`. Build: `cd poster && ~/.local/bin/tectonic poster.tex`; it uses the `*_poster` figure versions (regenerate each figure script with `--poster`) (installed Dec 3 with user approval).
- B7 draft Dec 3: `report/report.tex` (IEEEtran, 6 pages + refs). Build: `cd report && ~/.local/bin/tectonic report.tex`. Figs. 1 and 4 use `*_report` versions (`--report`), Figs. 2 and 3 the `*_poster` versions. Revise after Dec 9 feedback; repo link needs the user's go-ahead to make public. Re-checked Dec 6: 6 pages of non-reference content (references may spill to p7); per-diagnosis DDI breakdown in Table IV (`python scripts/ddi_by_diagnosis.py` → `results/ddi_by_diagnosis.md`).
- Training runs: `scripts/run_configs.sh "0 1 2" configs/<x>.yaml` (in background); evaluate with `python -m src.evaluate`. Ask the user not to game on the PC during runs (shares the GPU, ~3× slower).

## Next step
1. Bucket re-check done Dec 6 (B2–B7). Report to be revised after Dec 9 feedback.
2. Decided Dec 6: E3's 0.0004 |gap| difference on DDI is a tie → no winner (`TIE_TOL` in `scripts/b4_report.py`).
3. Poster due **Dec 8, 5 pm**; presentation Dec 9; report Dec 15.
