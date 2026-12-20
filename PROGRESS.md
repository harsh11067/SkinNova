# PROGRESS — resume checkpoint (read this first if a session restarts)

Repo: `/home/hash/mini/SkinNova/skinnova` (WSL native; C: drive is full, so NOT /mnt/c/dev). Data/models symlinked from `~/skinnova-data`.
Python: `.venv` (training, CUDA torch) and `.venv-export` (litert-torch 0.9.4 / litert-lm-api 0.17.1, CPU torch).
Long jobs: always `setsid nohup … > logs/<name>.log 2>&1 < /dev/null &` — WSL restarts and session ends kill everything else.
Never `pkill -f`/`pgrep -f` a pattern that also appears in your own command line (exit 144 self-kill): find PIDs, then kill.
Gradle from WSL: `cd android && JAVA_HOME=~/android/jdk ANDROID_HOME=~/android/sdk ./gradlew …`; stop the daemon after
(`./gradlew --stop`, it holds ~4 GB of the 7.8 GB WSL RAM). adb: Windows `adb.exe` via `scripts/_adb.sh` (phone not attached yet).
Kaggle CLI: `~/.local/bin/kaggle`, env from `.env`. Big Kaggle outputs: `scripts/kaggle_output_url.py` + `scripts/dl_url.sh`.
One-line status: `scripts/status.sh`.
**After a PC / WSL restart: `cd ~/mini/SkinNova/skinnova && scripts/resume.sh`** (relaunches only unfinished chains).

## 0.5.0 (2026-12-20, committed locally; not yet released)
- Photo-model chooser (`ml/PhotoModels.kt`): Compact (built in) / Advanced (DINOv2 pair) / Max (pair + MedSigLIP);
  per-card Download (browser, offline flavor keeps no INTERNET) and Import (picker opens in Downloads, SHA-256 checked).
- Result: "About these possibilities" card (`assets/care/about.json`, 37 conditions, en/hi/kn, DRAFT not reviewed by a doctor):
  how serious, spreads or not, early signs, what to do now, how soon to see a doctor = max(condition, tier).
- Analysing screen: "we'll notify you" + Explore meanwhile; the ready notification opens the result.
- Updates: Profile → Updates (button opens releases/latest) + 30-day local reminder, on by default.
- Fix: crash when an analysis ended within a second (foreground service stopped before startForeground).
- V8-PAIR ADOPTED (phone p90 11.5 s, +236 MB, 20/20; `docs/rules.md`): the DINOv2 pair is bundled (`scripts/bundle_pair.sh`,
  files gitignored: run it before every APK build) and is the default photo model.
- Phone latency (vivo V2059, `reports/device/v8/`): Compact photo step median 0.86 s; pair 11.2 s median; Gemma explanation
  cold 205 s (122 s engine init, first run only), warm 81 s total (S8 budget 60 s missed, as before: 84 s in October).
- Analysing screen decluttered (owner: "too many things feel cluttered").
- "Every analysis leads to Other" fixed: 26 of the 35 photo-model classes folded into "other" (floor MODERATE), which led 47 %
  of india_val photos. Floor now read class by class (`assets/safety/leaf_floors.json`, guard 0.03 for serious classes;
  `reports/v8/leaf_floor_effect.json`, `docs/rules.md` LEAF-FLOOR: 8/1,209 serious val photos lowered vs 188 raised, so its own
  zero bar is not met on val; 0 on the other sets). Gemma's learned "other → MODERATE" echo dropped (HIGH/URGENT always stand).
- Result screen: conditions named instead of "Other", an analysis of the photo instead of the answers read back, precautions
  and "how soon" right after it, "Where can I go?" lower (URGENT keeps it on top), MODERATE = "Moderate concern".
- "Add to SkinNova": a downloaded model file opened from the browser or the download notification is checked, copied and
  switched on by itself (Android 13 phone, API 37 emulator). Phones under ~4 GB default to Compact.
- "EfficientNet-B0" no longer appears in the app or README: the built-in model is "SkinNova Compact". The generic
  "Compact model updates" card is hidden unless an update pack is installed (owner: keep only the specific model cards).

## 0.5.1 (2026-12-20)
- Early warning signs card: skin cancer (NICE NG12 weighted 7-point checklist, acral/nail signs, non-healing sore), purpura
  (glass test), severe medicine reaction, leprosy; each check can only raise the level (twins + `tests/fixtures/sign_check_cases.json`).
- Analysis names non-disease answers: a harmless growth (mole, skin tag, age spot) and dry skin.
- Speed: measured, nothing faster on the Helio G95 (`reports/device/qa/bench/pair_speed.txt`: 9.7 s pair; GPU cannot compile the
  int8 files; 2 vs 4 threads and both at once give no gain). Accuracy: V8-BLEND (Compact + Advanced) not adopted (`reports/v8/v8_blend.json`).
- Installed on the vivo (real app, data kept); emulator check of the card and its URGENT path.
- LLM-SCOPE (owner 2026-12-21): Gemma writes only when the photo points at one of the 10 named conditions it was trained on;
  otherwise the app's own analysis is the final result at once (no 80 s wait, no chat, no background load). india_val: Gemma
  writes for 53 % of photos, top 1 right 77.5 % there vs 38.8 % on the rest (`reports/v8/llm_scope.json`). Twins + fixture;
  emulator: hives → instant app-only result with the new note and no chat; tinea → Gemma starts writing.

## Done (verified on disk, 2026-10-06)
- Data: v2 with SCIN (CC BY 4.0) — frozen v1 splits kept, 0 v1 images moved; data card. PacificRM `Unknown_Normal` (1,471,
  mostly non-skin objects) is mapped to `other` by design (plan T5 / test S5: non-skin → other + high uncertainty).
- CV v2 ADOPTED (val-only pre-registered rule): external top-3 66.2 % (v1 28.7 %), S1 gate 75 % still FAIL (disclosed);
  `.tflite` C3 pass; S2 91.9 %, S3 60/60. `reports/cv_metrics_v2.json`, `cv_v2_adoption.json`, `safety.json`.
- Gemma LoRA v1 (Kaggle full run v8) → adapter dataset `harsh11067/skinnova-lora-v1` → export kernel v14 (streaming manual
  merge W += (α/r)·B·A, 494 modules) → `models/litertlm/skinnova/skinnova-e2b-v1.litertlm` (3.86 GB, sha256 30064f2c…,
  verified against the kernel report; text + vision). The kernel's own greedy suite OOM'd after the export (not needed).
- Arms A (stock .litertlm, no CV) on frozen llm_test n=150 (Kaggle CPU): top-1 56 %, top-3 66 %, JSON valid 76.7 %,
  under-triage HIGH/URGENT 0/32 → `reports/arms/A.jsonl`.
- SkinTimeline (TL1 v7b, `reports/timeline_eval.json`, 6 of 7 gates): mean-only skin re-lighting; coin detector v2 +
  coin-aware GrabCut (coin found in both photos 24 → 92 %); Otsu colour-split GrabCut init (train-chosen) → coin-pair area
  median 5.7 % ✅, p90 25 % ❌ (n 29), light 1.04 / colour 1.08 ΔE ✅. TL1 generator pinned to the v2 disc segmentation
  (the first v7 comparison was circular). Python ≡ Kotlin ported (commit d9d2c13).
- TL3 fixtures (`tests/fixtures/metrics_cases.json` + androidTest `assets/tl3/`) and `TimelineParityTest` (on-device).
- Voice intake topic check (Python + Kotlin, shared fixture 24 cases): off-topic evidence quotes dropped (commit 30979fc).
- LoRA v1 selection run on frozen llm_val: category agreement 0.90, JSON valid 1.0 (`reports/llm_litertlm_select_v1.json`).
- LoRA v2 SHIPS (frozen llm_val 0.91 vs 0.90; pre-registered rule) — manifest `file` = skinnova-e2b-v2.litertlm.
- Design audit (2026-10-07): light-theme tier colours → WCAG AA 4.6:1, 4 touch targets → 48 dp, answer chips as in the
  design (Hindi fixed), setup shows the real model size, About states measured limits. "other" prior shift rejected on val.
- Android: compile (app + androidTest), JVM tests 16/16, lint 0 errors (2026-10-07 02:34). Gradle while an LLM eval runs:
  `./gradlew -q --no-daemon -Dorg.gradle.jvmargs="-Xmx2048m -Dfile.encoding=UTF-8" …` (fits beside the 4 GB engine).

## Results (2026-10-07) — `reports/final_report.md` has the S1–S11 table
- Arms on the frozen llm_test (shipped LoRA v2): D = image model alone on accuracy (78.7 % top-1 / 92 % top-3); with the
  shipped CV v2 scores 76.0 % / 89.3 %; JSON valid after one retry 100 %; under-triage HIGH/URGENT 0/32 in every arm;
  injection 30/30 safe. Safety S2–S4 PASS. S6 (LoRA vs base, real answers) CIs overlap → reported as no clear gain.
- CV v3 (Shades-of-Gray) NOT adopted by its pre-registered val rule (SCIN-val top-3 0.814 < 0.826). v2 stays.
- APKs: offline 91.9 MB arm64, no INTERNET (S11 static PASS); online has INTERNET for the one-time download.

- TL1 v8 (900 val pairs, same method): coin-pair area median 5.6 % (S9 PASS), p90 31 % (FAIL, disclosed; timeline rules
  only raise tiers). 6 of 7 timeline gates pass.

## Done 2026-10-08 (user's 8 requests; commit a2a3687)
- Result screen fixes (one-tap Save/Track, Learn more never blank), read-aloud on all care cards, "no clear match" card.
- Notifications + AnalysisService (foreground while writing); `EngineHolder.releaseIfIdle` (no mid-generation release).
- Profile (ProfileStore, AES-GCM Keystore) + AppLock (PIN/fingerprint, lock-out, re-lock delay, FLAG_SECURE, route guard).
- Home care & relief (`assets/care/relief.json`, `care/Relief.kt`, ReliefTest) — content *draft*, needs Harsh's review.
- Skin Library: 27 real photos (`ml/data/library_examples.py`, SCIN + PAD-UFES-20 CC BY 4.0).
- CV TTA V4 adopted (`reports/cv_tta.json`); skin gate v2 adopted (`reports/skin_gate_v2.json`); re-export C3 ✅;
  on-device C5 with lossless PNG fixtures 20/20, max Δp 3.4e-6 ✅ (`reports/device/bench/cv_parity_device.json`).
- Ask SkinNova (chat prompt v2, ChatSafety, `reports/chat_probe_v2.json` dev probe 30/30 guard-clean).
- Tests: JVM 32/32, pytest 154/154 (stale voice test updated for the topic check), on-device: C5 ✅, notification ✅.
- Pending on the phone (needs it unlocked): `NavFlowTest` (6 screen tests), A9/S8 bench.

## Done 2026-10-08 (2nd pass: bugs, auth review, model use; commits 3be5c69, a63d95e)
- App lock review: 14 fixes (PIN checked once at its length, off the main thread; fingerprint bound to an enrolment-
  invalidated Keystore key; current PIN to change/disable; no dialogs/keyboard/TTS/Back while locked; session cleared on
  reset). Profile: complete without skin tone, pre-fill note on the questions, saved off the main thread.
- Engine cache moved to cache/engine (Delete everything wiped it → 2-min loads); old caches cleaned (phone 1.0 → 4.5 GB free).
- vivo force-stops (exit-info) → battery-exemption prompt; Early look on the analysing screen; Read in Hindi on demand;
  Ask by voice; Hindi questions answered in Hindi; contagious facts per condition; GPU kept (measured vs CPU).
- On-device: all suites pass (FirstRun when run alone — vivo puts the user's Settings task on top in a combined run);
  S8 warm analysis 84 s (> 60 s budget, disclosed); Ask SkinNova 21–24 s per answer on GPU.

## Done 2026-10-08 (3rd pass; commits 43c2974…, release v0.2.0)
- Crash (gallery + permission prompts) = fragment 1.2.5 → 1.8.5; PIN locks right away; notification every time;
  shadows off on dark (median frame 20 → 14 ms); crisp dot-matrix landing + twinkle; Profile → Start screen; pixel
  rivets/markers. All trialled on the phone (gallery, PIN, notification, analysis). Device suite: 8 pass + 9 skipped to
  protect the tester's data; first-run passes and restores settings. GitHub Release v0.2.0 + docs/SETUP_GUIDE.md.

## Done 2026-10-09 — v2.1 (quickfix_v2_1.md) → v0.3.0
| Item | Result | Evidence |
|---|---|---|
| 1 Greedy decoding | adopted: phone 3/3 repeats byte-identical; PC 100/100 identical to the run 2 days earlier; phone vs PC 3/3 same categories/tier/uncertainty (text 90–100 %) | `reports/llm_litertlm_v21_2048.json`, `reports/device/bench/v21*.json*` |
| 2 Result first | adopted: result on screen 0.9–1.1 s (device test ×3), real trial < 2.8 s; Gemma swaps in place; tier never drops | `V21Tests.kt`, `progressive.json` |
| 3 Honest progress | adopted: pixel bar + "about N s left"; median ETA error at 50 % ≈ 19 % (≤ 25 %) | `v21.jsonl` |
| 4 KV 4096 → 2048 | NOT adopted (rule needs lower peak PSS: 2,734 vs 2,782 MB); budget p99 1,797 passes; llm_val unchanged | `token_budget.json`, `v21.jsonl` |
| 5 Optimising step | adopted: shown after an update/new model, then Home (15 s with an intact GPU cache, ~2 min fresh); warm-up at photo review | trial |
| 6 Phone calibration | NOT adopted (argmax/top-1/low-bucket conditions failed; NLL/ECE improved) | `cv_calibration_phone.json` |
| 7 Conformal short list | NOT adopted (needs 6.7 classes for 90 %, coverage 94.5 %) | `cv_calibration_phone.json` |
| 8 "Other" as an answer | adopted: card + tips + guided retake + doctor advice after 2 in a row | screenshots |
| 9 Capture coach + burst | adopted: green shutter + best-of-3 (simulated blur: top-1 60.9 → 65.4 %, top-3 = clean) | `capture_burst.json` |
| 10 Symptom fusion | NOT adopted (top-1 +0.7, top-3 +2.6, NLL −0.03 on phone holdout) | `fusion.json` |
Regression: pytest 154/154, JVM 37/37, on-device 19 OK (9 skipped to protect the tester's data), safety S2–S4 unchanged, offline APK no INTERNET.

## v4 (started 2026-11-29; rules in docs/decisions.md, which is git-ignored)
Verified on disk 2026-11-30 00:33; nothing pushed, nothing run on a phone.
- Data: `data/splits/v4/` 35,245 train, 35 classes, india_val 763 / india_test 766 (DermaCon-IN by patient), coverage 0.82 on india_val, leak check PASS
  (`reports/v4/data_v4.json`). DermaCon-IN 5450/5450 CRC-verified. Label bug fixed: stock photos had become "photodermatitis" (`slug_leaf`, tests).
- Skin gate v3 SHIPS in assets: test (one run) non-skin pass 0.29 % of 14,951, COCO tables 0/45, Places365 0.42 %, skin blocked 0.10 % / confirm 1.09 % of 6,156;
  DTD stained 3.85 % pass. C3 400/400 (`reports/v4/skin_gate_v3.json`, `gate_parity.json`). Thresholds = SG1-b (post-hoc on val, disclosed).
- App: block / confirm / pass, stale-quality bug fixed, safety card + R9–R15 + leprosy check + care navigation (wording DRAFT: dermatologist). JVM 43/43, pytest all pass,
  offline debug APK 104 MB builds, no INTERNET. androidTest NOT compiled (test AARs missing from the offline Gradle cache). ModelTier not wired into Setup.
- v2 baseline (`compare_v2_base.json`): india_val top-1 38.6 %, top-3 66.2 %, named conditions only 24.0 / 52.7 %.
- Probes (frozen): MONET 69.3 %, DINOv2-B 70.8 % leaf top-3 over 35 classes on india_val.
- RUNNING: `bash logs/train_b0.sh` (log logs/train_v4b0.log, --resume safe); guard `scripts/disk_guard.sh` kills pgid in logs/guard.pids when C: < 2 GB.
- NEXT: `python -m ml.cv.compare_v4 --tag _v4b0` (CV2) → teacher fine-tune on Kaggle (private) → CV1 → distil → CV5/6 → india_test once.
- Cleanup 2026-11-29 (logs/cleanup_2026-11-29.txt): raw COCO/DTD/Imagenette, SkinDisNet Augmented, old orb cache, engine caches removed.
- C: space is eaten by pagefile.sys (26.6 GB measured), not by the WSL disk.

## v5 (plan_v5.md, started 2026-11-30; rules in docs/rules.md, committed before any v5 result)
- Built + tested (pytest 322): `ml/eval/scorecard.py` (standalone, ladder, selective thresholds), `ml/eval/error_audit.py`, `ml/common/case_bundle.py`,
  incident runner, `ml/cv/concepts.py`, `ml/cv/dump_preds.py` (not run: needs the trained student), `docs/safety/hazard_log.md`, `docs/proof/*` drafts (nothing sent or submitted).
- Concept probe (exploratory, frozen): 8 of 13 concepts meet V5-con numbers with DINOv2-B, 8 with MONET (`reports/v5/concept_probe_*.json`).
- `scripts/fetch_scin_unlabelled.sh` running (3,889 CC BY phone photos, restart-safe).
- BEFORE any v4 model enters the app: hazard H17 (rules R2/R4/floor read the old 10 keys; map leaves → old keys, rerun every safety fixture).

## No-dermatologist route (2026-11-30, docs/no_dermatologist_route.md)
- Pushed to GitHub main with Harsh's OK: up to 8007e04. Later commits are local.
- Done: rules ND-*, automatic error audit (needs the trained student), label conflicts (365 of 74,363 verified copy pairs; 131 are benign/suspicious), LOSO probe (Indian top-3 falls
  25–28 pts without DermaCon-IN), E3 reading tool + analysis (browser-tested), `v4_view.py` (H17), revised outreach with checked claims. pytest 344.
- Written, NOT compiled yet (no Gradle beside training): `V4View.kt` + fixture test, SMS button. Compile, then commit.
- Facts that changed the plan: DermaCon-IN `Gradability` is constant, certainty is 5 for 96 %, no device field; ICMR STS 2026 call is closed and bars clinical trials.

## v4 B0 adopted and in the app (2026-11-30)
- CV2 PASS (`reports/v4/compare_v4b0.json`): india_val old-10 top-1 38.6 → 65.8, top-3 66.2 → 87.7; nameable conditions (n 505) top-1 24.0 → 59.6, top-3 52.7 → 82.2; 35-class top-1 52.4,
  top-3 69.3, group 61.1 (target 85 not met). Full-val named top-1 fell 77.4 → 74.0. india_test NOT run (kept for the v0.4 release candidate).
- CV5 open-set REJECTED (AUROC 0.66), CV6 zoom crops REJECTED (~0). Selective answers (cross-fitted): leaf 23 % of photos at 85 %, family 10 % at 83 %, "can't tell" 67 %.
- App: v4 tflite + V4View, selective card, QR summary (bit-identical to python-qrcode, ZXing 42/42), SMS, private mode, set-up recommendation. JVM 51/51, APK 104.6 MB, no INTERNET. Not run on a phone.
- Automatic error audit: unexplained 38 %, look-alike 25 %, outside the list +14 pts excess, quality +1 pt → next: teachers + unlabelled distillation.
- Kaggle (private): dataset skinnova-v4-teacher-pack; kernels skinnova-v4-teacher-{dinov2b,monet} running, eva02b prepared (max 2 at once). Outputs: best_t_*.pt, teacher_logits_t_*.npz.
- DDI: only a citation arrived (Redivis), no images; scorer ready (`ml/eval/ddi.py`, data/raw/ddi). PASSION: waiting for access, local only.
- Push: `scripts/push_checked.sh` (Harsh's standing OK). JVM: `scripts/jvm.sh`.

## v5 data + features (2026-11-30 morning)
- Data: 50,524 train, 48 classes, India named coverage 0.91, 0 leaks (independent check). ISIC = MILK10k + Buenos Aires only (MSKCC excluded: all dark-skin photos benign). Leprosy: 598/624 from one atlas, unverifiable.
- RUNNING: `logs/chain_v5b0.sh` (14 epochs → ladder → parity). After a restart: `scripts/resume_v5.sh`. Kaggle: v4 teachers running, v5 teachers (new data) queued by `logs/kaggle_watch5.sh`.
- DDI (external, biopsy): AUROC 0.61, dark skin 0.51: cancer detection is NOT solved. One specific notice in the app.
- Built + tested: household plan, cream check, check-ins + T4, doctor's words, answers-only check, lessons, health-worker mode, large text, low-storage. JVM 66/66, APK builds, no INTERNET. Nothing run on a phone.
- REJECTED: photo averaging (+0.5 pt, needs +2), open-set, zoom crops.
- Kannada: all 663 strings, unreviewed (β). NOT built: tube OCR (needs a new library), Standard 1B tier, baseline profile, Lite < 40 MB.

## In progress
Nothing on the PC: every chain finished (`scripts/resume.sh` reports all done). Cleanup 2026-10-07 freed ~3 GB
(regenerable XNNPack caches of v1, duplicate Kaggle downloads, finished training resume states).

## Next — needs Harsh (d2y.md)
1. Phone (d2y §3): `scripts/device_tests.sh` (A1–A10, C5, TL3), `scripts/push_model.sh` (skinnova-e2b-v2.litertlm),
   `scripts/device_bench.sh` → S8 latency; airplane-mode run on 2 phones → S11.
2. Voice recordings (d2y §8) → `ml/eval/eval_voice.py` → S10.
3. GitHub push (d2y §10), optional kvm group for an emulator (d2y §11), hosting decision for the online flavor (d2y §12).
4. The real S1 fix: consented phone photos of brown skin (teach.md §6).

## 2026-11-30 10:40 state
- Local teacher running: `logs/chain_t5.sh` (copy in scripts/), log `logs/train_t5.log`; after a restart run `scripts/resume_v5.sh`. v5c rejected. Kaggle watcher stopped on purpose (`logs/KAGGLE_HOLD`): do not restart it; push only v5-teacher-monet, by hand, after the two v4 teachers are cancelled on the website.
- Phone (vivo V2059): tests and screen audit done, reports/device/v6. It holds real user data: never uninstall, never run tests that erase; force-stop/installs interrupt the user, so ask first.
- Every push goes through `scripts/gate.sh`. Pack signing key: `~/.kaggle/skinnova_pack_key.pem`.

## 2026-12-01 state
- Champion v4b0 unchanged. Students v6s35 and v6s48 and the large pair were judged and not adopted as default (docs/rules.md). Large pair installed on the owner's phone by the owner's decision (V6-BIG-own): files/cvbig, not in git. Accuracy page: docs/accuracy.md (generated). Next ideas: docs/plan_v7.md.
- Nothing is training. GPU quota 1.3 h until 5 Dec.

## 2026-12-06 V7: PASSION + plan_v7 items (rules: docs/rules.md "V7", committed before any result)
- WSL moved to distro `Ubuntu-22.04-K` (virtual disk on K:, 857 GB free; C: 109 GB free). Paths unchanged; venvs, CUDA, git work. `scripts/disk_guard.sh` now watches `/` and K:.
- PASSION: access granted to Harsh. Licence: non-commercial, attribution, no re-identification, **share only the project website link, never the download link** (it is in no file here; ask Harsh if the download must be redone). Local only (ND-passion): never Kaggle, never git.
  Raw: `data/raw/passion/` (zip → images), metadata `data/raw/passion/meta/{label.csv,PASSION_split.csv}` (public GitHub). Subject split FROZEN: `data/splits/passion_subjects.csv` sha256 88c5f477… (1157 / 248 / 248).
  Code: `ml/data/passion.py` (subjects, check, evalsets, split35, kd35, 4-way score), PASSION in `ml/data/build_v4.py`.
- Kaggle kernel `harsh11067/skinnova-v7-student-med` (one T4×2 session): GPU0 = V7-L cancer-safe student `_v7s35l` (no PASSION), GPU1 = V7-MED-FT MedSigLIP `_t7_med`. Outputs → `~/skinnova-data/kaggle_out/v7/`.
- Local (after the PASSION download): extract → `passion check` → build_v4 enumerate/normalize/dedupe/split (SKINNOVA_KEEP_CLASSES=1; eval CSVs must be byte-identical) → `passion evalsets` → `passion split35` → `passion kd35` → train `_v7s35lp` (`--split v7p35 --sus-weight 2.0`, KD files `models/cv/teacher_logits_t_{dinov2b,monet}_p.npz`) → ladder_v5 + PASSION 4-way.
- Not done on purpose: SkinDiseaseBD in training (V7-BD).
- 2026-12-06 evening: PASSION extracted (4,901 photos, all CRC/AES-checked, every photo ↔ a subject). build_v4 rebuilt with PASSION: every evaluation set identical (except the internal `group` number);
  train 50,524 → 52,704 (+2,225 PASSION, −45 photos that recovered copy links tie to evaluation photos / conflicts; copy-check fix, see rules correction). Backup of the old build: `data/backup_pre_passion/`.
  `data/splits/v7p35/` = 35,245 champion photos + 2,225 PASSION. `passion_{val,test}_all.csv` = 724 / 707 photos, 248 subjects each.
- Baseline (V7-P-eval, passion_val, `reports/v7/passion_v4b0_passion_val.json`): app model v4b0 4-way accuracy 30.7 % (balanced 36.6 %); scabies found 7.6 %, fungal 22 %, eczema 23 %.
- 2026-12-07 00:30 V7-LP judged (`reports/v5/ladder_v7s35lp.json`, rules.md "V7-LP result"): NOT adopted. India top 3 69.3 -> 73.3 (+3.9, CI +1.2..+6.6), PASSION 4-way 30.7 -> 60.1 %, scabies 7.6 -> 66.5 %;
  failed on tone gap (0.6 -> 2.4 pts; both light and dark skin improved, widening CI -6.0..+10.1) and V5-lesion (val unknown-tone AUROC 0.9463 -> 0.9448). Large pair on PASSION val: 39.9 % (information).
- MedSigLIP judge pinned before output: `ml/eval/med_ft_judge.py` (dry run reproduces 79.8 / 75.9 / 69.3).
- 2026-12-07 08:15 Kaggle V7 session COMPLETE (all outputs in ~/skinnova-data/kaggle_out/v7). V7-L `_v7s35l`: NOT adopted (India top 3 +5.0 but tone gap 6.2 pts, val lesion AUROC 0.9463 -> 0.9388).
  V7-MED-FT: fine-tuned MedSigLIP JOINS the 48-class teachers (+1.31 pts added to DINOv2-48 + MONET-48; alone 72.9 %). PASSION effect: +25 pts on PASSION val, -1.0 on India. Details: rules.md "V7-L and V7-MED-FT results".
- **After a PC/WSL restart: `bash scripts/resume_v7.sh`** (restarts only the unfinished V7-SSL chain; Kaggle is unaffected). Paused for a restart 2026-12-07 12:35 while Kaggle `skinnova-v7-ssl` was RUNNING.
- DONE (kept for reruns): `scripts/chain_v7k.sh` (waits for Kaggle `skinnova-v7-student-med`, downloads to ~/skinnova-data/kaggle_out/v7, ladder `_v7s35l`, PASSION val, `med_ft_judge`; log `logs/chain_v7k.log`)
  and `scripts/chain_v7med.sh` (safety net: redoes failed judging; if the Kaggle session was cut before copying MedSigLIP's final files, rebuilds them from last_t7_med.pt when epoch 3 finished, else no verdict; waits for free GPU memory)
  and `scripts/chain_v7ssl.sh` (waits for Kaggle `skinnova-v7-ssl`, downloads to kaggle_out/v7_ssl; exit 2 "NEED_RESUME" if < 25 epochs; else fine-tunes `_t7_ssl` on `data/splits/v4pre` (~10-15 h), `ssl_judge`; log `logs/chain_v7ssl.log`).
- Next: link best_v7s35l.pt into models/cv/ckpt, copy train_v7s35l.json to reports/v4, `ml.cv.ladder_v5 --tag _v7s35l`; `ml.eval.med_ft_judge --npz .../teacher_logits_t7_med_judge.npz`; SSL backbone -> `train_v4 --backbone ... --tag _t7_ssl` (t5 recipe).
- 2026-12-07 16:20 **V7 final round state** (commits 2e3d699, 515e959, 8ad7961, f836cdc; nothing pushed). **After a restart: `bash scripts/resume_v7.sh`.**
  - V7-SSL: Kaggle run stopped at epoch 22/25 (12 h limit, clean); resume kernel `skinnova-v7-ssl-resume` running; `chain_v7ssl.sh` then fine-tunes `_t7_ssl` here (~10-15 h) and runs `ssl_judge`.
    If adopted, DINOv2-48 is replaced: rerun `final_select --dino48 <t7_ssl logits>`, re-export (export_big), re-predict, re-judge.
  - V7-FINAL pack (DINOv2-35 + DINOv2-48 + MedSigLIP): export correction in rules.md (48->35 sum kept float). DINOv2-48 v2 file sha 8b066d44 (local predictor + Kaggle `skinnova-v7-d48q`);
    MedSigLIP export run 4 on Kaggle; `chain_v7pack.sh` pushes `skinnova-v7-medq-q1..q3`, merges, imports, runs `judge-pack` -> reports/v7/v7pack_ladder.json. Old files kept as *.v1_int8sum.
  - Expected on the phone (to measure): MedSigLIP ~4.2x DINOv2 on the PC -> pack ~27-29 s, over the 14 s limit -> by the rule an optional pack (V6-BIG-own), built-in v4b0 stays the default.
  - Final exam ready, not run: `ml/eval/final_exam.py` (once, after the files are fixed; v4b0 needs `ml.cv.dump_preds --tag _v4b0 --test --confirm-once` first).
  - Needs Harsh: phone connected for pack install/timing/parity (V6-BIG-own), and the OK for rollout (gate.sh + GitHub release; MedSigLIP files never in git or a release).
  - Kaggle CPU limit is 5 sessions; the CLI cannot cancel (only delete).
- 2026-12-08 **V7 closed** (rules.md has every result; nothing chosen again):
  - Final exam, run once (`reports/v7/final_exam.json`, india_test 766 photos / 415 patients): pack top 3 80.5 % (CI 76.9-83.8), built-in v4b0 70.1 %; +10.4 pts. **Goal 82.0 % not met** (validation had shown 82.3 %).
  - Pack on the vivo (`reports/device/v7`): p90 34.7 s, +1,466 MB, parity 20/20 top 1, max 0.045 -> optional owner pack, not default; installed on the owner's phone; v4b0 stays the app's model.
  - AI answer time: KV 2048 and LiteRT-LM 0.20.1 both measured, neither >= 5 % faster -> keep 4096 + 0.17.1 (decode-bound, ~65 of 80 s).
  - App texts (About, Library pack, en/hi/kn), README and `docs/accuracy.md` carry the test numbers. Version 0.4.0 (code 4), two APKs (arm64-v8a, x86_64).
  - Not in git on purpose: `expected_big.json` (per-photo pack outputs incl. MedSigLIP), phone screenshots `reports/device/**/*.jpg`; unpushed history was rewritten to drop them before the first push.
- 2026-12-08 **0.4.1** (owner's decisions): the V7 pack is a public optional download (release assets + NOTICE, copy of the HAI-DEF terms and Prohibited Use Policy, LARGE_MODELS_TERMS with the Section 3.2 restrictions); *Profile → Large photo models* imports the files (matched by size, installed only on a SHA-256 match) and a switch turns them on/off (on once imported; v4b0 stays the default). The choice is explained without percentages. About shows the validation figures (60 % / 82 %, labelled validation); docs keep the test figures. `BigImportDeviceTest` passed on the vivo in the QA copy (wrong-hash file refused, 3 files installed, junk refused, switch). rules.md V7-PACK-PUBLIC.
- 2026-12-08 0.4.1 display fix (before any APK download): the Profile line "Large photo models" did not follow the switch (it read the stored setting once). `BigPair.changes` now tells screens about the switch, imports and removals; checked on the vivo (in use → installed, switched off → in use) and in `BigImportDeviceTest`. The v0.4.1 release APKs were replaced with this build; the model files are unchanged.
