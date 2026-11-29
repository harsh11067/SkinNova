# SkinNova rules (public copy)

Extracted from the private working notes on 2026-11-30 at Harsh's request (plan_v5 §10.5). History before this date: the v4 section below was kept in a git-ignored file,
so git does not prove when it was written (see the correction at its end). From the v5 section on, rules are committed here before the result they govern.

## v4 pre-registration (2026-11-29, committed before any v4 model, gate or data result existed)

Decisions by Harsh (asked 2026-11-29):
- **D-0 licence:** personal / non-commercial use; every openly available dataset may be used, with a `licence` column per image. Datasets behind an
  acceptance step (DermLIP weights, Derm1M, PASSION, DDI) are used only after Harsh accepts their terms; gates are not worked around.
- **D-1 users:** individuals + frontline health workers (plan_v4 recommendation). **D-2 claims:** educational only, no diagnosis/accuracy claims.
- **Non-skin photos:** clear non-skin = no result; unsure = confirm (retake or continue with high uncertainty); skin = normal flow.
- **Compute:** Kaggle private datasets + local RTX 3050. Anything whose licence forbids re-upload stays local.

Known before pre-registration (measured with the shipped v2 gate on DTD val, which v2 used to choose its threshold): stained 38 %, sprinkled 25 %, braided
20 %, pitted 20 % accepted as skin at threshold 0.02.

| ID | Rule (PR = chosen on val, test run once) |
|---|---|
| SG-sets | Every gate image source is split by sha1(file name) 60/20/20 train/val/test; skin images keep the patient/group split they have in data/splits. Test sets stay unread until the rule is fixed. One negative source (Places365-val) is held out entirely: test only, never trained or tuned on. |
| SG1 thresholds | Two thresholds on p(skin) chosen on val. `t_block`: largest t with skin photos blocked ≤ 0.3 % pooled AND ≤ 0.5 % in each of scin, dermacon_in. `t_pass`: smallest t ≥ t_block with non-skin passing unconfirmed ≤ 1 % pooled, subject to skin confirm rate ≤ 4 % pooled. If both cannot hold, the skin limits win (a blocked patient is worse than a confirmed table) and the miss is reported. |
| SG2 adopt | Gate v3 replaces v2 iff on val: non-skin giving an unconfirmed result drops by ≥ 50 % relative to v2, at a skin block rate ≤ v2's skin warn rate. |
| SG3 report | Test: blocked / confirm / pass per source, including COCO dining-table, DTD stained, Places365; per Fitzpatrick tone block rate gap (I–III vs IV–VI) ≤ 1 pt, reported always. |
| D-split | india_val / india_test = DermaCon-IN by Subject_ID, 15/15 %, stratified by Sub_class, seed 3407, frozen on arrival (data/splits/india_{val,test}.csv). The authors' own split is not used. |
| D-leak | No verified copy pair (pHash/DINOv2-kNN → ORB/RANSAC) between train and any eval set, including across datasets. A train image touching an eval set is removed from train, never the reverse. Hard fail. |
| D-leaf | A leaf ships iff ≥ 300 distinct train+val images incl. ≥ 60 phone/clinic photos after dedupe; else it folds into `other_<group>`. Computed by script. `suspicious_lesion` always ships. |
| CV-cmp | Old and new models are compared on the old 10-class mapping: v4 leaf probabilities are summed into the old classes (no-match images excluded from this comparison). India-val top-1/top-3 and the v4 leaf top-3 / group top-1 are reported side by side. |
| CV1 teacher | Distil only iff teacher (CV-cmp) top-3 on india_val ≥ shipped v2 + 8 pts. Candidates: MONET (open derm CLIP ViT-L/14), DINOv2-B, EVA02-B; best on val only. |
| CV2 student | ADOPT iff on val: (a) CV-cmp top-3 on india_val ≥ v2 + 5 pts; (b) suspicious recall at p ≥ 0.15 on full val ≥ v2's value − 1 pt (shipped rule R4 uses the same cut; test_v4's absolute 0.92 is reported as target); (c) CV-cmp NLL on india_val lower; (d) CV4: no drop > 1 pt top-3 on scin val and full val. Group top-1 ≥ 85 % is a target: reported, not blocking. |
| CV5/6/9 | as test_v4.md. india_test runs once, on the adopted model. scin_holdout and external_bd (both already consulted in v2.1) are continuity numbers only. |
| SF | R9–R15 conditions as plan_v4 §B2; Python ≡ Kotlin on shared fixtures; wording is **draft** until a dermatologist signs it (SF4), shown as such in d2y. |

**2026-11-29, data fix before any v4 disease model and before any gate test result.** Looking at the gate's val mistakes (run 1, kept as
`reports/v4/skin_gate_v3_val_run1.json`) showed that ~10 of 18 "blocked skin photos" were not skin: PacificRM `Unknown_Normal` stock photos whose file names
("photo-1561…") matched the `photo…` → photodermatitis rule (62 images), plus ~24 stock captions read as diagnoses. Fixed in `taxonomy_v3.slug_leaf` (tests added);
the images leave every split incl. the frozen val/test (they have no valid label), the gate is retrained on the cleaned positives with the same code,
seed and SG1–SG3 rules. Gate test sets were unread. The val set was looked at, so run 2's val numbers are not independent of this fix; the SG3 test report is.

**2026-11-29, SG1-b amendment (written after val run 2, before any gate test image was scored).** SG1 as pre-registered gave t_block = t_pass = 0.385: valid, but
the "unsure → confirm" state Harsh asked for would never occur. SG1-b uses the slack left inside the SG1 limits: `t_block` = largest t with skin blocked ≤ 0.2 % pooled
and 0 blocked in scin and dermacon_in val; `t_pass` = largest t with skin not passing (blocked + confirm) ≤ 1.0 % pooled. All SG1 limits (skin blocked ≤ 0.3 % pooled and
≤ 0.5 % per phone source, non-skin passing ≤ 1 %, skin confirm ≤ 4 %) and SG2 must hold at the SG1-b thresholds on val, else the SG1 thresholds ship.
This is a post-hoc choice on val; the test report shows BOTH threshold pairs. The test is run once, after this commit.

**2026-11-30, correction about the evidence trail.** This file is git-ignored (since 0db1841), so the headings above that say the v4 rules were "committed before" results are
wrong: commit f826d62 holds only the four plan docs. The SG1-b commit meant to precede the gate test failed for the same reason, and the test ran anyway. What supports the order is
file times only (this file 23:49:42, SG1-b val report 23:52:05, first test report 23:56:20 on 2026-11-29). From here on the sha256 of this file goes into the commit message
before each test run.

---

# v5 rules (2026-11-30, written before any v5 result: no concept, case, answers, selective, audit or ladder number exists)

Source: docs/plan_v5.md. Where the plan's wording could not be computed on the data we have, the reading used is stated here.

| ID | Rule |
|---|---|
| V5-L ladder | plan_v5 §2.8 items 1-5 as written, computed by `ml/eval/scorecard.py ladder`. The first v4 student is judged by CV2 (v4 rules); the ladder applies to every candidate after it. |
| V5-noise | india_val has 763 photos of 411 patients. For two models disagreeing on 8 % of top-3 hits the 95 % range of a paired difference is about ±2 pts (simulated, patient bootstrap), so the ladder's +1.0 pt is inside noise. The ladder decision stays the plan's point-estimate rule; every ladder report must print the paired patient-bootstrap CI and P(gain > 0) next to it, and a gain whose CI contains 0 is never described as proven. |
| V5-safety | india_val has 0 suspicious lesions, so suspicious recall (p ≥ 0.15 on the old mapping, as rule R4) is measured on `val` (n = 1,003). "0 new under-triage of URGENT/HIGH" is computed on the deterministic pipeline fixtures (redflag, leprosy, incidents); per-image misses that the champion caught are listed and counted in the report (zero is not attainable for any changed model on 1,003 images). |
| V5-tone | Tone gap on india_val = top-3 of FST III minus FST V-VI (it has no FST I-II). On `val` I-III vs IV-VI as in v4, unknown tones left out. "Not wider" = gap ≤ champion gap + 0.0 as written, CI printed. |
| V5-sel selective | Confidence = max leaf probability (temperature fitted on `val`). t_leaf = smallest threshold with leaf accuracy ≥ 85 % among committed india_val images AND ≥ 50 committed; t_group = the same for group accuracy among the rest (confidence = max group probability). If no threshold qualifies, that mode is switched off and the report says so. Because the thresholds are chosen on india_val, their accuracy is optimistic: 5-fold patient cross-fitted accuracy is reported as the headline, and india_test (once, CV9) is the check. |
| V5-con concepts | A descriptor is a candidate iff ≥ 100 positive train images and ≥ 20 positive india_val images (DermaCon-IN labels, name-merged only by the table in ml/cv/concepts.py). It ships iff AUROC on india_val ≥ 0.80 (plan) and the 95 % patient-bootstrap lower bound ≥ 0.75. "Ring/annular" has no DermaCon-IN label: it is not shown to users unless separately labelled data exists. A first frozen-feature probe is exploratory; the shipped gate is on the attached heads, with leaf top-3 not lower (≥ − 0.3 pt). |
| V5-case | A case = photos of the same subject AND the same body part on the record (658 cases, 92 with more than one photo, in india_val). The diagnosis is never used to form cases: 56 of 210 multi-photo patients have more than one diagnosis. Gate as plan (+2 pts top-3 vs best single photo), only on multi-photo cases; with 92 such cases the CI is wide and is printed. |
| V5-ans answers | Attempted only after a v4 student is adopted; gate as plan §2.6. |
| V5-audit | Error audit 1 = india_val top-1 errors of the adopted student (sample 300, seed 3407). Automatic pre-fill only for T (true class outside the leaf set) and Q (measured blur / exposure / size); the cause tag itself is a human's, the labeller is recorded, and untagged rows stay untagged. An LLM does not diagnose or tag look-alike / label causes. |
| V5-unl | Unlabelled SCIN phone photos (CC BY 4.0, 3,889 images of cases without a consensus label) may be used for distillation targets only, after removal of any image with a verified copy in an eval set and any SCIN case id that occurs in an eval set. |
| V5-bench | `scorecard.py` runs without our training code (numpy + pandas) on a predictions CSV and writes metrics only: no ids, no images, cells with n < 10 suppressed. |
