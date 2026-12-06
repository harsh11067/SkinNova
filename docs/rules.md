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

---

# No-dermatologist route (2026-11-30, docs/no_dermatologist_route.md; written before any model error was listed, opened or tagged)

| ID | Rule |
|---|---|
| ND-audit | Replaces V5-audit. All top-1 errors of the adopted model on india_val (no sample). Each error gets the FIRST cause that applies, in this order: **U** DermaCon-IN certainty ≤ 4 of 5 → **T** true class is an `other_*` class (no leaf of its own) → **Q** outside the shipped capture-coach limits (blur < 34.8, luma < 41 or > 227.5, side < 224; same code as `ml/eval/quality_gate.py`) → **A** true and predicted class share a group, or the pair is in LOOKALIKE below → **X** unexplained. U and T and Q are also counted among the CORRECT answers, and the excess rate is reported: a feature that is as common in correct answers does not explain errors. S (tone) = error-rate difference by FST with patient-bootstrap CI. D is not computed: DermaCon-IN has no camera/phone field. `Gradability` is not used: it is "Yes" for all 5,450 images. Nobody, and no AI, tags cases by looking. |
| ND-audit-use | The largest of T, Q, A, X (by excess over correct answers) decides the next investment. A shared group is a weak sign of visual similarity, so A is split into A-group and A-list in the report. The automatic audit does not show that a label is right. |
| LOOKALIKE | Unordered pairs, fixed now: tinea with eczema_atopic, contact_dermatitis, psoriasis, lichen_simplex_prurigo, granulomatous, candidiasis, photodermatitis, other_papulosquamous, other_eczema, other_fungal · psoriasis with eczema_atopic, lichen_planus, lichen_simplex_prurigo, other_papulosquamous, other_eczema, keratosis_xerosis · vitiligo with other_pigmentary, other_fungal, other_eczema · scabies with eczema_atopic, insect_bite, lichen_simplex_prurigo, folliculitis_boils, contact_dermatitis · acne with rosacea, folliculitis_boils, other_appendages, warts · urticaria with insect_bite, drug_eruption, other_reactive · bullous with drug_eruption, other_bacterial, other_viral, contact_dermatitis, insect_bite · benign_lesion with suspicious_lesion, warts, other_growths, keratosis_xerosis · candidiasis with contact_dermatitis, psoriasis, other_eczema · lichen_planus with drug_eruption, lichen_simplex_prurigo, other_pigmentary · photodermatitis with other_autoimmune, contact_dermatitis, eczema_atopic, other_pigmentary |
| ND-conflict | Label conflicts = verified copies whose source labels map to different leaves, and same patient + same body part with different leaves (DermaCon-IN; reported separately, because one patient can have two diseases). Counted, never used to relabel an eval set. |
| ND-loso | Leave-one-source-out on frozen teacher features (exploratory): head trained without source S vs with S (same steps, same seed), scored on S's val images. Sources: scin, dermacon_in (india_val), pad_ufes20, fitzpatrick17k (fitz_val), skindisnet. S's own training images are the only difference. |
| ND-e3 | E3 reader study: the pilot uses india_val (never india_test); pilot readings are never pooled. Main cases come from india_test after its single run (CV9), drawn by label, tone and action only, never by whether SkinNova was right; PASSION and DDI only if their terms are accepted. Tone × aid interaction is a pre-specified secondary endpoint (published AI help widened the gap for primary-care doctors). Safety co-endpoint: urgent cases under-referred, aided vs unaided. The action table is an engineering draft until a faculty co-investigator approves it. |
| ND-e4 | Treating-doctor labels: training only, never eval, weight 0.5 of a dermatologist label; the photo of a prescription is never stored, only the diagnosis text the user confirms. |
| ND-h17 | The emergency rules, class floor and LLM prompt keep reading the OLD keys: v4 leaf probabilities are summed into them (one model, two views). A v4 model enters the app only if every safety fixture passes unchanged, the mapping is exact on fixtures Python ≡ Kotlin, and CV2 (b) holds. |
| V5-tone fix | `ladder()` compared tone bins that do not exist in our CSVs (`fitz_3`); item 3 could only return "not measured". india_val predictions now carry FST III / IV / V–VI from the metadata. Fixed before any ladder run. |

---

# DDI, PASSION, action table (2026-11-30, before any DDI or PASSION image was available and before the CV2 comparison; the training log's per-epoch validation numbers had been seen)

| ID | Rule |
|---|---|
| ND-ddi | DDI: evaluation only, one run per release candidate, local copy. Endpoint: share of biopsy-malignant images with p(suspicious_lesion) ≥ 0.15 (rule R4's cut, not re-tuned), overall and by tone I-II / III-IV / V-VI, with intervals; flagged benign and AUROC alongside. Not used for training, thresholds, selection, or the reader study (Research Use Agreement: no distribution, no derivative works, no use in diagnosis or care). It is a lesion set from one US centre: it does not measure rashes. |
| ND-passion | PASSION (if access is granted): local only, trained on the RTX 3050, never uploaded, including to private Kaggle (licence: no reposting on any other hosting platform). Split by patient 70/15/15 (seed 3407) before any use; `passion_test` once per candidate; models trained with it are marked. Both licences are silent on model training: the publication and release of weights trained on PASSION is Harsh's decision after reading the licence, and is not assumed. Because PASSION is added after the v4 teachers were planned, a Kaggle-trained teacher never sees it. |
| ND-act | `ml/study/action_table.json` v1 (Harsh, 2026-11-30) replaces v0: four levels, raise-only modifiers. Not approved: the main study cannot be built until approved_by, approved_on and sources_complete are set, and every case has a confirmed action with a name. A modifier whose facts are not on the record is "unknown", never "absent". Pilot shares: urgent 20 %, soon 25 %, routine 30 %, home 25 %. |

---

# Wider coverage (2026-11-30, before the enlarged data set was built)

| ID | Rule |
|---|---|
| V5-wide | New leaves: leprosy, mpox, larva_migrans, pityriasis_rubra_pilaris, acanthosis_nigricans, neutrophilic, lichen_sclerosus, scleroderma, nail_disorder. A leaf ships iff ≥ 300 distinct images AND (≥ 60 phone/clinic photos, as D-leaf, OR ≥ 3 sources with ≥ 20 images each). Exception: leprosy ships with ≥ 300 images although 672 of 702 come from one atlas, because hiding it inside "other" is worse in India; its accuracy on other sources is reported separately and the deterministic leprosy sign check stays the safety net. |
| V5-ladder-map | A wider model is compared with the champion on the champion's 35 classes: its probabilities are summed by `to_champion`. The ladder's items are computed there; the wider model's own-class numbers are reported beside it. |
| V5-isic | ISIC clinical: MILK10k + Buenos Aires only (the MSKCC subset has 376 dark-skin photos, all benign). Split 15/15 % by patient or lesion. DDI stays external: it is never used to choose data, thresholds or models; each adopted candidate is scored on it once. |
| V5-lesion | After the v4 ladder items, a candidate trained on the enlarged data must also not lower AUROC (malignant vs benign growth) on isic_val and on val by tone group where n ≥ 50 per class. |

**V5-train (2026-11-30, before training `_v5b0`):** EfficientNet-B0@384 on the 50,524-image, 48-class set; 14 epochs; CutMix/MixUp on 60 % of batches; stochastic depth 0.2; last-epoch EMA, no epoch picked on val. Reason: in `_v4b0`
india_val top-3 peaked at epoch 4 and fell while the loss kept falling. Judged by the ladder (V5-L, V5-ladder-map) and V5-lesion. fitz_test is pinned to its original 1,143 images (the rebuild had let 3 in).

**2026-11-30, `_v5b0` result and next run (written before the run).** `_v5b0` is NOT adopted (safety, tone, continuity and lesion items fail; phone photos better, atlas photos worse: under-fitted by strong mixing over 14 epochs).
Ensemble v4b0 + v5b0 (equal weights): accuracy, safety, continuity pass; V5-lesion fails by 0.001 on `val` unknown-tone; latency of two models is not measured; not adopted. Code fix found while reading it: `ladder()` used
|gap| although V5-tone defines a signed gap (light minus dark); changed to the written rule. This was noticed because it blocked a good candidate, so it is stated here; no adoption depends on it.
**V5-polish (`_v5c`):** from `_v5b0`'s weights, 10 epochs, no CutMix/MixUp, stochastic depth 0.1, lr 1.5e-4, same data and sampler, last-epoch EMA. Judged by the same ladder. If it fails too, the next step is teachers, not more variants of this recipe.

## V6-KD (written 2026-11-30, before any teacher output existed; plan_v6 is proposed, not approved)
Targets: mean over the passing teachers (CV1) of softmax(logits / 2). Loss per photo: 0.3 · hard + 0.7 · KL (T = 2); unlabelled photos (V5-unl) only 0.7 · KL, no invented label, no class weight (each unlabelled photo is sampled like the median training photo). alpha, T and the unlabelled weight are fixed and not tuned on india_val. One run (B0@384, 20 epochs, no mix); then V5-L ladder and parity. Teachers and student must have the same 48 classes; a photo without teacher output stops the run. The teacher saw the training photos, so its targets there are optimistic; the unlabelled photos are the ones it did not see.

## V6-KD35 result (2026-11-30)
Student _v6s35: India top 3 69.3 -> 74.3 (+5.0, CI +2.1..+7.9), first guess 52.4 -> 56.6, family 61.1 -> 64.9; val +2.2, SCIN +6.8, fitz +3.4; suspicious recall 92.5 -> 92.6; parity passes. NOT adopted: item 3 tone gap 0.61 -> 0.89 pts (rule: not wider) and V5-lesion on `val` unknown tone 0.9463 -> 0.9409 fail. The rules are not changed after seeing this; the result waits for the 48-class teachers.

## V6-KD result (2026-12-01)
Student _v6s48 (48 classes, both 48-class teachers), judged in the app's 35 classes: India top 3 69.3 -> 75.8 (+6.4, CI +3.4..+9.2), first guess 52.4 -> 58.2, family 61.1 -> 64.0 (CI -0.1..+6.2); SCIN top 3 +8.8, fitz +2.5, val +1.1; ISIC lesion AUROC 0.806 -> 0.863; parity passes. NOT adopted: item 2 safety (suspicious recall on val 92.5 -> 90.4, rule: not more than 0.5 lower; 37 newly missed, 16 newly caught), item 3 tone gap 0.61 -> 0.69 pts, V5-lesion on `val` unknown tone 0.9463 -> 0.9332. The 48-class teachers showed the same loss before (90.5 and 91.2). Rules unchanged; no further variant of this recipe without a written reason.

## V6-T local teacher (2026-11-30, before the run; asked for: stop the old teachers)
DINOv2-B @448, 48 classes, 7 epochs, mix 0.4, drop 0.1, layer decay 0.75 as in the Kaggle v5 recipe, but on the local RTX 3050: batch 8 instead of 16, so the learning rate is halved (2.5e-5, linear scaling). Nothing else changes and nothing is tuned on india_val; the last EMA epoch is the model. MONET stays on Kaggle. Gate CV1 as written.

## V6-fast result within 10-14 s (asked for 2026-11-30; written before any measurement of the short task)
Phone facts (vivo V2059, GPU): photo step 0.86 s, first result 1.2 s; the writing model needs about 12 s to read the prompt and about 71 s to write (logs 2026-10-08, 1,017 characters; 81 s in total on 2026-11-30). Frozen llm_test, 150 cases (reports/arms C = no writing model, D = with): top 1 118 = 118, top 3 139 vs 138; the writing model raised the level in 9 cases (2 wanted by the reference, 7 not) and lowered it in 0; under-triage 2 without it, 0 with it. So it adds no accuracy, but two needed raises: it may not simply be made optional.
Candidate: explanation written at once from templates on the same facts; the model only answers the advice level (a few tokens) on a shorter prompt. Ships only if on llm_val: every case the full run raised to the reference level is still at least that level; under-triage not worse; JSON valid 100 % after one retry; and on the phone the p90 of photo -> final result is <= 14 s over 20 runs with the engine loaded. The full text stays available on request. Measured only after the local teacher has finished (the PC has no memory for both). llm_test is not used again for this decision.

## V6-KD35 (2026-11-30, after the 35-class teachers' validation results, before any student exists; agreed by the owner)
V6-KD with 35 classes: both teachers passed CV1 (reports/v6/teacher_v4_*.json), targets = mean of their softmax(logits / 2), student EfficientNet-B0@384 from ImageNet, 20 epochs, no mix, alpha 0.7, T 2, the 35,245 training photos the teachers used plus 3,869 unlabelled photos, run on Kaggle (private). Same class list as the app, so no new condition names are needed. One run, tag _v6s35; nothing tuned on india_val; the last EMA epoch is the model. Then the V5-L ladder against v4b0, parity, and only if replace_champion is true: concept head, DDI once. The skin-tone gap rule stays as written.
Known before the run (validation): the teachers' top-3 gap light minus dark is +4.6 pts (DINOv2), -3.7 (MONET), +0.3 (both), v4b0 +0.6; every interval is about +-8 pts wide, so none differs measurably from 0.

## V6-BIG large model on the phone (2026-11-30; written before any of its safety figures except the india_val tone gaps were looked at)
Candidates, fixed: (a) DINOv2-B int8, one view; (b) DINOv2-B + MONET, equal weights. Judged by the whole V5-L ladder and V5-lesion against v4b0, unchanged, on the phone files themselves; parity = the int8 file's own predictions, not PyTorch's. Device item: photo -> result p90 <= 14 s and peak memory <= 1.2 GB on the test phone; app size is the owner's decision. `reports/v6/big_partial.json` (from the two-view teacher logits: val and india_val only) is information before that work, never a pass.

## V6-MED MedSigLIP as a third teacher (2026-11-30, asked for by the owner; before any output existed)
Access accepted by the owner. Licence: Health AI Developer Foundations terms (read 2026-11-30): modification and distillation allowed; a distilled model is a Model Derivative. Nothing derived from it (features, head, student) goes into the public repository or any release without the owner's decision plus the required notice and terms; no token leaves this PC.
Pre-trained on SCIN and PAD-UFES-20 (model card): those two are never used to judge it, or anything distilled from it, or to choose its settings.
Stage 1 (Kaggle, private, both T4s, hard stop 2.3 h so that MONET keeps its hours): frozen image encoder, features = pooled output + mean patch token, 448 px, view id, then h if time is left; sets: india_val, isic_val, val, unlabelled, train of the current split (48 classes). Head: multinomial logistic regression (class-balanced sqrt weights) on train features; regularisation chosen on `val` without SCIN and PAD by NLL; temperature on the same rows. Judged on india_val as 35 champion classes (summed).
Use: third teacher iff DINOv2 + MONET + MedSigLIP (equal weights) beats DINOv2 + MONET by >= 1.0 pt India top 3. Otherwise reported and dropped. Fine-tuning it is a separate decision (GPU hours after 5 Dec).

## V6-BIG result and the owner's decision (2026-12-01)
Result (`reports/v6/big_ladder.json`, written rule, unchanged): pair not adopted; item 3 tone 0.61 -> 0.91 pts (bootstrap -8.2..+8.6), decided by one dark-skin photo; items 2 (fixtures) and 5 (device) were unmeasured. Without temperature the gap is 0.34; temperature is the standing practice, so 0.91 is the result.
V6-BIG-own: the owner, told of this result, asked for the heavy model to be tested on the phone and installed there permanently. It is therefore installed as an optional add-on on the owner's own phone. It is NOT the champion: the app's default stays v4b0, the files are not in the repository or a release, the screen states the failed rule, and it can be removed in Profile. Two additions that can only make it safer: (a) the guard in `BigMath.guard` (the pair can add a cancer alert, never remove one), (b) any failure of the pair falls back to the app's own model. Thresholds for the selective card come from `reports/v6/big_app.json` (V5-sel, cross-fitted).
Correction: `ml/cv/ladder_v5.py` passes `fixtures_under_triage=0` as a constant. The fixtures are the deterministic rule tests, which do not depend on the photo model and are run by `scripts/gate.sh` before every push (0 under-triage), so no earlier verdict changes; but it was an assumption in code, not a measurement, and is stated here.
Phone test (vivo V2059, `reports/device/v6/`): photo to photo result p90 13.1 s over 24 runs (limit 14), peak 863 MB (limit 1,229): device item met. Parity phone against PC on 20 photos: 20/20 first guesses, largest difference 0.049 (limit 0.02): NOT met; 200 validation photos on the phone itself: first guess 60.0 % on both, top 3 80.5 % against 80.0 %, no cancer alert differs (`reports/v6/phone_sample.json`). DDI once, with the guard: 83.0 % of 171 cancers flagged (built-in 72.5), 72.2 % of benign (57.7), AUROC 0.645; darkest skin AUROC 0.489 (chance).
The early red-flag look uses the built-in model and the rules at once and never waits for the pair; the final advice is never below it (`BigMath.atLeast`).


---

# V7: PASSION and plan_v7 (2026-12-06, written before any PASSION image was opened and before any V7 run; asked for by the owner: "train on PASSION too" and "do the planned items")

PASSION access was granted to the owner through the project's form. Licence (PASSION Data Public License, read 2026-12-06 on the project's GitHub): non-commercial use only, attribution, no attempt to re-identify anyone, only the project website link may be shared, never the download link. ND-passion applies unchanged: local only (RTX 3050), never uploaded, also not to private Kaggle; models trained with it are marked; publishing such weights is the owner's decision. Metadata used: `label.csv` (1,653 subjects: Fungal 579, Scabies 471, Eczema 414, Others 189; impetigo flag 191; FST 3-6 except one).

| ID | Rule |
|---|---|
| V7-P-split | All 1,653 subjects are split 70/15/15 into passion train / `passion_val` / `passion_test` by subject_id, stratified by condition × impetigo flag, seed 3407, written to `data/splits/passion_subjects.csv` from label.csv alone (no image read) and frozen. The authors' TRAIN/TEST split is not used (as D-split for DermaCon-IN). All photos of a subject share its split; the normal copy check (D-leak) then removes any training photo that is a verified copy of an evaluation photo. |
| V7-P-map | Training labels: Eczema → `eczema_atopic` (hard; the same reading as the generic "Eczema" folder of other sources); Scabies → `scabies` (hard); Fungal → 0.7 `tinea` + 0.3 spread equally over the other fungal leaves (the label names the group, not the leaf: DT3's form); Others → excluded (not a diagnosis); any subject with impetigo = 1 → excluded from training (two conditions under one label; same as the existing exclusion of impetiginised / infected eczema and tinea). Photos whose subject is not in label.csv are excluded. Tone from `fitzpatrick`. Excluded photos never enter training; they are not part of the copy check (limitation, stated). |
| V7-P-eval | Metric on `passion_val` (information) and `passion_test` (once per candidate): the model's probabilities are summed into the four PASSION categories, Fungal = fungal group, Eczema = eczema group, Scabies = `scabies`, Others = everything else; the answer is the largest. Reported: accuracy and balanced accuracy over all photos of the split (impetigo-flagged photos scored by their main condition and also reported apart), by FST, with patient-bootstrap 95 % intervals. Not a gate: the ladder (V5-L, V5-lesion) decides adoption, unchanged. |
| V7-L | Plan_v7 item 6, the cancer-safe small student: V6-KD35 unchanged (35 classes, EfficientNet-B0@384 from ImageNet, 20 epochs, alpha 0.7, T 2, no mix, targets = mean of the 35-class DINOv2-B and MONET teachers, the same training and unlabelled photos) plus one change: the loss of every photo whose hard label is `suspicious_lesion` is multiplied by 2.0 (fixed, not tuned). Kaggle (private), no PASSION, tag `_v7s35l`. |
| V7-LP | V7-L plus the PASSION training photos (V7-P-map labels; teacher targets = the same two teachers' outputs on these photos, computed locally with the same code and views). Local RTX 3050 only, tag `_v7s35lp`, marked as trained with PASSION. `_v7s35lp` against `_v7s35l` measures PASSION; `_v7s35l` against `_v6s35` measures the weight (other hardware, stated). Both are judged by V5-L and V5-lesion against v4b0, unchanged, and scored by V7-P-eval. |
| V7-MED-FT | Plan_v7 item 5: MedSigLIP image encoder fine-tuned on the current 48-class training set (Kaggle private, from the private copy of the encoder; no token leaves this PC). Recipe fixed now: 448 px, MedSigLIP's own attention-pool head + new linear layer, layer decay 0.75, lr 2.5e-5, batch 8, weight decay 0.02, mix 0.4, drop path 0.1, 3 epochs of 25,000 sampled photos, the sampler of train_v4, last-epoch EMA, nothing tuned on india_val. MedSigLIP was pre-trained on SCIN and PAD-UFES-20: those are never used to judge it. Judged on india_val as 35 champion classes: it joins the teachers iff alone it reaches the best existing teacher's India top 3 (DINOv2-48, 79.8 %) or, added to the existing teachers, it raises their India top 3 by ≥ 1.0 pt. Anything derived from it follows V6-MED (no repository, no release without the owner's decision and the notice). |
| V7-BD | Plan_v7 item 3 (SkinDiseaseBD in training) is not done: its photos are the frozen `external_bd` continuity set (CV5/6/9), and about 250 distinct photos do not justify losing the only Bangladesh check. |

**V7-MED-FT clarification (2026-12-06, before the run):** head dropout 0.1 (as V6-T; the script default 0.3 was never meant for teachers), gradient checkpointing on (memory, not a setting of the model). The judge sets (india_val, val, isic_val) are scored before the training-set outputs, so a session that runs out of time still gives a verdict.

## V7-SSL self-supervised pre-training (plan_v7 item 4; owner, 2026-12-06: "go for it" this week; written before any code or output)
Images: the training and unlabelled photos of the current 48-class split (Kaggle v5 pack: 50,524 + 3,869); no photo of any evaluation set, no PASSION (ND-passion). Labels are not read.
Model: `vit_base_patch14_reg4_dinov2.lvd142m` (the DINOv2-48 teacher's backbone, `_t5_dinov2b`), student and teacher both from its weights; new DINO head and iBOT head (2048 hidden, 256 bottleneck, 16,384 normalised prototypes), DINO centering.
Recipe, fixed now and not tuned: 2 global crops 224 px (scale 0.32-1), 8 local crops 98 px (0.05-0.32); flips; mild colour jitter (0.2 / 0.2 / 0.1 / 0.02, p 0.8), grey p 0.05, blur (global 1.0 / 0.1, local 0.5), no solarisation (colour carries the diagnosis in skin); iBOT block masking 10-50 % of patches on half of the global crops; loss = DINO + iBOT + 0.1 KoLeo; student temperature 0.1, teacher 0.04 -> 0.07 over 5 epochs; EMA 0.994 -> 1.0 (cosine); AdamW, backbone lr 2e-5 with layer decay 0.9, heads 5e-4, weight decay 0.04 -> 0.2; epoch 1 trains the head MLPs only (backbone and prototypes frozen); drop path 0.1; 25 epochs; 32 photos per GPU on two T4s; fp16. Output: the EMA teacher's backbone. If the weekly quota ends first, it resumes from the last saved epoch.
Judge: fine-tuned locally with exactly the `_t5_dinov2b` recipe (RTX 3050, 448 px, batch 8, lr 2.5e-5, layer decay 0.75, wd 0.05, drop 0.1, mix 0.4, 7 epochs, last EMA), only the starting weights differ; tag `_t7_ssl`. It replaces `_t5_dinov2b` as the DINOv2 teacher iff India top 3 (35 champion classes, summed) >= `_t5_dinov2b` + 1.0 pt; paired patient-bootstrap CI printed (V5-noise); val, fitz_val and isic_val lesion AUROC reported beside it.

**2026-12-06, correction found while adding PASSION (copy check).** `embed_dedupe.pairs` kept only verified copy links between *today's* nearest-neighbour candidates, so adding photos could drop links found before. Fixed: every verified link in the cache counts (+352 links). Effect, measured on the frozen sets: every evaluation set is unchanged (fitz_test is back at its pinned 1,143: the 3 photos "the rebuild had let in" were this bug); `openset` lost 4 photos that are copies of other evaluation photos. Earlier training sets held a few direct copies of evaluation photos: the 35-class set (v4b0, v6s35, V7-L/LP) 1 of `val` and 1 of `isic_val`; the 48-class set 3 of `val`, 3 of `test`, 1 of `fitz_val`; **none of india_val / india_test**. No verdict depends on them; the 48-class build now drops 45 such photos. The 35-class base set is kept as it is so V7-L and V7-LP stay comparable with V6-KD35.

## V7-LP result (2026-12-07)
Student `_v7s35lp` (35 classes, V6-KD35 + suspicious ×2 + PASSION), judged against v4b0 by V5-L and V5-lesion, unchanged (`reports/v5/ladder_v7s35lp.json`): India top 3 69.3 -> 73.3 (+3.9, CI +1.2..+6.6), first guess 52.4 -> 56.2, family 61.1 -> 63.4 (CI -0.4..+5.2); SCIN val top 3 +7.1, fitz_val +4.7, val +2.2; suspicious recall on val 92.5 -> 93.9 % (11 newly missed); ISIC lesion AUROC 0.806 -> 0.819. PASSION val 4-way (V7-P-eval): 30.7 -> 60.1 % (balanced 36.6 -> 59.5; scabies found 7.6 -> 66.5 %).
**NOT adopted:** item 3 tone gap 0.61 -> 2.40 pts, although dark skin improved: india_val FST V-VI top 3 70.3 -> 76.0 %, FST III 70.9 -> 78.4 %; the widening is +1.8 pts with patient-bootstrap CI -6.0..+10.1. V5-lesion on `val` unknown tone 0.9463 -> 0.9448 (CIs 0.937-0.955 and 0.936-0.954). The rules are not changed after seeing this.
