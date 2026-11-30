# Plan v6: more accurate, wider, nicer to use (2026-11-30, proposed; order set by the project owner: UX, then phone test, then accuracy)

## 0. Where we are (report files; Indian validation photos, 763 photos / 411 patients, 35 conditions, app model v4b0)
| Measure | Now | 82 % ? |
|---|---|---|
| Skin or other object: non-skin let through / real skin blocked (gate test) | 0.29 % / 0.10 % | reached |
| 8 main groups: first guess / in top 2 | 71.4 % / 90.4 % | top 2 reached |
| 14 families: first guess / in top 3 | 61.1 % / 81.1 % | top 3 close |
| 35 conditions: first guess / top 3 | 52.4 % / 69.3 % | no |
| Answers when sure enough for 82 %: one condition / family / three conditions | 34 % / 53 % / 62 % of photos | measured 81.0 / 81.8 / 81.8 % on held-out patients |
| Skin cancer on dark skin (DDI, biopsy) | AUROC 0.51 | no better than chance |
Selective numbers: `reports/v6/selective.json`. india_val also chose epochs and models, so all of these are somewhat optimistic; india_test stays closed until the release candidate. 8-group rows: `reports/v6/groups8.json`.

Teacher (2026-11-30, `reports/v6/teacher_v4_dinov2b.json`, 35 classes, same training data as the app model, validation, 2 views): India first guess 59.1 %, top 3 76.9 %, family 65.7 %; against v4b0 on the same photos +6.7 / +7.6 / +4.6 points (patient bootstrap, all intervals above 0); suspicious recall 92.8 % (v2: 92.4 %). Not in the app; tone gap and DDI not measured yet.

## 1. What "82 %" means here
First guess among 35 conditions at 82 % is not a credible target. Google's 26-condition system (16,114 cases, several photos plus history): 71 % first guess, 93 % top 3; its dermatologists: 63 % / 75 % (arXiv 1909.05382; other data, so only a rough guide). DermaCon-IN's own best 8-group result is reported as about 70 % (table read second-hand, other split).
Targets, all on india_test once:
- **A** three conditions shown: >= 82 % correct on >= 75 % of photos, otherwise family or "not sure".
- **B** top 3 over every photo: >= 76 % (stretch 78 %). 82 % over every photo needs new Indian patients.
- **C** family top 3: >= 85 %.   **D** non-skin pass <= 0.3 %, skin blocked <= 0.2 %.
- **E** safety never worse: suspicious recall, tone gap, continuity (docs/rules.md).

## 2. What the evidence says about ways to get there
| Idea | Measured / known | Decision |
|---|---|---|
| Polish run v5c | ladder fails accuracy, safety, tone; 32 suspicious newly missed | rejected; no more variants of this recipe |
| Two models v4b0+v5c | top 3 +2.8 (CI +0.4..+4.9), DDI not run; tone gap 0.6 -> 3.1 pts | not adopted: fails V5-tone |
| Two models v4b0+v5b0 | top 3 +4.2; V5-lesion fails by 0.001 | not adopted |
| Body part, age, sex added to the photo | top 3 +0.8 (CI -0.7..+2.3); with two models -0.7 | dropped |
| Zoom crops, photo averaging, open-set score | measured earlier, no gain | dropped |
| Big teachers, then distil into B0 | not finished | **main route** |
| Weak classes: 202 top-3 misses of v4b0+v5b0; 82 in classes with < 100 Indian training photos, 54 in "other_*" | | targeted data |
| Dermatology foundation models (DermFM-Zero, MedSigLIP, Derm Foundation, DermLIP) | gated; our token gets 403. DermFM-Zero: licence text disagrees (CC BY-NC / BY-NC-ND), trained on Fitzpatrick17k, DermNet, ISIC. MedSigLIP: trained on SCIN and PAD-UFES-20. DermaCon-IN not named by either | only after the owner accepts the terms. Ungated re-uploads by strangers are not used. Contaminated sets may not be used to judge them |

## 3. Accuracy stages (after the phone test)
1. **Teachers** (48 classes: DINOv2-B 448, MONET 336). Gate CV1: India top 3 >= shipped v2 + 8 pts.
2. **Distil** into B0 on train + 3,869 unlabelled photos; soft targets fixed before looking at india_val; one run, then the ladder. Adapt `train_v4 --kd` to the split `teacher_logits` files first.
3. **Targeted data** for tinea, other fungal, eczema, psoriasis, contact dermatitis, scabies, photodermatitis: only properly licensed Indian or brown-skin photos, checked for duplicates and source bias (LOSO) before training.
4. **Selective answer** (target A): thresholds cross-fitted on patients, written to rules.md first; needs the ladder and safety rules unchanged.
5. **Release candidate**: india_test once, DDI once. 13 new condition names in three languages before any 48-class model ships.
Compute (decided 2026-11-30): the old 35-class teachers are to be stopped (the CLI cannot cancel a run; needs one click on the website). DINOv2-B (48 classes) trains on the local RTX 3050 (`scripts/chain_t5.sh`, V6-T); MONET (48 classes) goes to Kaggle once the slots are free. `logs/KAGGLE_HOLD` keeps the watcher from pushing by itself.

## 4. Phone test (first; test APK builds offline as of today)
1 install offline debug + test APK; 2 all instrumentation tests; 3 C5 parity of v4b0 + sign head; 4 time per photo, one and two models; 5 real camera: 20 non-skin objects, 20 skin photos, 3 light levels; 6 TalkBack, large text, Hindi, Kannada, dark mode; 7 model pack install and rollback; 8 memory and heat over 10 checks. Nothing of v5 has run on a phone yet.

## 5. Experience (before the phone test)
Sharing beyond QR: (a) one-page PDF for the doctor (photo optional, answers, timeline, languages); (b) short link-free code readable over a phone call; (c) Nearby/Bluetooth file through the system share sheet; (d) print; (e) NFC only if the phone test shows hardware. No network in any of them.
Usability: guided photo (hold steady, too dark, too far) with one line at a time; before/after slider on the timeline; "why this answer" from the sign chips; resume an unfinished check; one-hand layout; haptic tick on capture; empty states with one action; skeletons instead of spinners; reduced-motion support; medicine reminder; family profiles list.
Polish: shared-element photo from capture to result, calm tier-card entrance, consistent 4/8 dp spacing, no text clipped at 200 % size, every screen checked in light/dark x 3 languages from screenshots. Warnings stay for serious situations only.
Still open from older plans: tube OCR (needs a library: ask), 1B tier, baseline profile, Lite < 40 MB, capture coach v2, Kannada for care and condition notes, clinic review app.
