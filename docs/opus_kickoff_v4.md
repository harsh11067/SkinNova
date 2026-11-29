# Message to paste into Opus (in the repo)

Copy docs/plan_v4.md, docs/data_v4.md, docs/test_v4.md into docs/. Read PROGRESS.md, then those three.
1. Week 1: write D-0..D-2 and every PR rule from test_v4.md into docs/decisions.md and commit before any result.
   Freeze india_val/india_test as soon as DermaCon-IN arrives; extend the leakage test to cross-dataset copies.
2. While data access is pending: Lite tier end-to-end with no LLM file (TR1, TR2), R9–R15 + fixtures (SF1–SF3),
   care navigation (FT2), Kannada phrase bank + strings (FT5). Put phone steps and content needing dermatologist review into d2y PENDING.
3. Data pipeline v4 (licence column, soft labels, label map v3, coverage report) → teacher on Kaggle (CV1) → distillation (CV2)
   → hierarchical/crop/open-set (CV5, CV6) → india_test once (CV9).
4. Then leprosy check (SF6), cream check (FT1, SF7), household plan + check-ins (FT3, FT4), Standard tier 1B LoRA (TR3–TR6),
   reference photos (FT7), health-worker mode (FT6), simple mode (FT9).
Follow each rule as written; ADOPT/REJECT with the report file; run test_v4 §7 after every adoption; update PROGRESS.md and final_report.md.
