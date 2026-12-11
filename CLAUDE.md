# CLAUDE.md

Before working on this repo, read:

1. `README.md` – project overview, final results, to-do list
2. `docs/PROCESS_LOG.md` – what was tried and why
3. `docs/review/REVIEW_NOTES.md` – TNZAN's review (2026-12): corrections, prioritized to-do, detailed improvement plans, final-presentation outline

Conventions:
- Discussion and docs are in Traditional Chinese.
- Model code lives in `src/v2/`; review/diagnostic scripts in `scripts/review/` (run from repo root, they only read `site/data/`).
- 2026 data has been looked at many times. Decide changes on the 2024–2025 walk-forward folds first; treat 2026 as a final check.
- Any typhoon-module change must be evaluated with nested leave-one-typhoon-out (see REVIEW_NOTES §5.1).
- Rebuilding the model tables follows the README; one training run takes about 40 minutes.
