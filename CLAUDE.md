# CLAUDE.md — ELEC 576 skin-tone fairness project

Context for Claude Code sessions on this project. Read this first, then `dev-plan.md`.

## Where the project lives
- **Owner machine:** the Windows desktop, inside WSL2 (Ubuntu 24.04), with an NVIDIA RTX 4060 (8 GB). This clone is the source of truth.
- The user reaches this session from their Mac or phone via Remote Control.
- A Mac copy exists as a **read-only backup**; never treat it as current.
- Repo: private GitHub repo `elec576-skin-tone-fairness`, made public before Dec 15 (the final report needs the link).

## Project in one paragraph
Solo ELEC 576 final project by Ramadharsh Vanchinathan (Rice University). Skin-lesion classifiers are less accurate on darker skin. **Core question:** which low-cost mitigation (skin-tone color augmentation, balanced sampling, Group DRO) most shrinks the gap? **Winner metric:** smallest FST I–II vs. V–VI ROC-AUC gap on DDI, with overall ROC-AUC dropping ≤ 2 points vs. baseline. Train on Fitzpatrick17k-C; DDI is external test only (held-out F17k-C subset until DDI access arrives). Primary goal is the course grade, so work should serve what the poster and report rubrics grade. Audience for conclusions: clinicians and health-equity researchers.

Full charter, decision log, data and paper links: `dev-plan.md`. Submitted proposal: `proposals/proposal-1-skin-tone-dermatology.md`.

## How to work with this user (agreed process)
- Work in **buckets** (B0–B7 in `dev-plan.md` §6). For each bucket: present a short plan → wait for approval → build → **checkpoint** showing code + summary, results/figures, and decision-log updates.
- Ask the **drift check** at every checkpoint (`dev-plan.md` §0).
- **Never assume a decision**: interview the user about any choice not already in the decision log, and record each decision with its date and reason.
- **No automatic commits.** Commit only when the user says so.
- DDI images are under a no-redistribution agreement: they stay in `data/` (gitignored) and are never used for training, tuning or threshold selection.
- `project-rubric.md` is kept **locally** in this clone for review and rubric checks, but is gitignored (it contains a course password). Never commit it or quote the password. It was accidentally committed in `a1e47c6` and pushed; it was untracked on Dec 1 and the history cleanup before the repo goes public is tracked in `dev-plan.md` §8.
- Rubric inconsistencies to confirm with course staff: Step 2 says presentations are Dec 11/12 while the rest says Dec 9; the poster due date is written as "2025".

## Status (Dec 1)
- B0 (charter) approved Nov 24.
- B1 files written (README, requirements.txt, `scripts/check_env.py`, empty `src/` packages). `check_env.py` passed a CPU self-test on the Mac; **not yet run on the RTX 4060**.
- DDI access requested; not yet confirmed granted.
- Open decisions: training label (B2 checkpoint), backbone (B3 checkpoint).

## Next step
1. Finish B1: follow README setup steps, run `python scripts/check_env.py`, then `pip freeze > requirements-lock.txt`. Review `results/env_check.json` with the user (both backbones must train at batch 32, or note the batch size that fits) and close the B1 checkpoint.
2. The schedule has slipped about a week and the poster is due **Dec 8, 5 pm** (availability form **Dec 2**). Before planning B2, propose compressed bucket dates to the user and get approval. Cut order if behind: E5 → stretch goals → demo.
