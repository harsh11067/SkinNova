# SkinNova: test plan v4

Extends `test.md`, `test_v3.md` and quickfix gates. Every row: what · how · pass rule. **PR** = pre-register in `decisions.md` before running.

## 0. Frozen sets (create before any v4 training; never tune on test)
`india_val` / `india_test` (DermaCon-IN, patient split 15/15) · `passion_test` · `scin_holdout` (existing) · `external_bd` (existing) · `field_v1` (Field Set, release candidates only) · `redflag_v2_cases.json` · `leprosy_cases.json` · `cream_tubes_v1` (≥ 100 team photos of real tube labels) · `tier_bench_cases.jsonl` (20 fixed cases).
Leakage test (extends D3): no pHash/DINOv2-kNN copy pair across any train ↔ eval set, including **cross-dataset** copies (DermNet images re-uploaded in Kaggle sets). Hard fail.

---

## 1. Data & taxonomy (DT)
| ID | Test | Pass |
|---|---|---|
| DT1 | every new image has `source`, `licence`, `patient/group id`, `phone_photo` flag, `tone` (if known) | 100 % |
| DT2 | label map v3: every source label mapped or explicitly excluded; leaf eligibility (≥ 300 distinct, ≥ 60 phone) computed by script | report lists shipped leaves + folded leaves |
| DT3 | soft labels: SCIN weighted differentials sum to 1 after mapping; DermaCon-IN certainty mapped consistently | unit tests |
| DT4 | coverage on `india_val`: share of images whose label is a shipped leaf | ≥ 75 % (target; report always) |
| DT5 | Path-B filter: `licence ∈ {CC BY, CC0, own}` subset builds and trains (smoke run) | runs |

## 2. Image model v4 (CV)
| ID | Test | Pass (**PR**) |
|---|---|---|
| CV1 | teacher on `india_val` | leaf top-3 ≥ shipped-v2 (same leaf mapping) + 8 pts, else no distillation |
| CV2 | student v4 on `india_val` | leaf top-3 ≥ shipped-v2 + 5 pts; group top-1 ≥ 85 %; suspicious recall ≥ 0.92; NLL ↓ |
| CV3 | per-tone gap (I–III vs IV–VI) on `india_test` + `passion_test` | ≤ 5 pts top-3, reported always |
| CV4 | continuity: `scin_holdout`, `external_bd`, full-val (old mapping) | no drop > 1 pt top-3 vs v2 |
| CV5 | open-set: AUROC known vs held-out conditions | ≥ 0.80 |
| CV6 | crop TTA (simulated zoom crops) | top-3 ↑ ≥ 2 pts on `india_val`, latency ≤ 1.5 s on the 4 GB phone |
| CV7 | label cleaning audit: reviewed sample of flagged images | confirmed-wrong rate reported; retrain only if ≥ 30 % |
| CV8 | C3/C5 parity for the new `.tflite` (PC vs phone) | as before |
| CV9 | `india_test` run once on the adopted model | reported with bootstrap CI; no re-tuning after |
| CV10 | robustness (blur, JPEG, lighting) on `india_val` | top-3 drop ≤ 3 pts each |

## 3. Tiers (TR)
| ID | Test | Pass |
|---|---|---|
| TR1 | Lite with **no LLM file**: full flow, Hindi/Kannada result, timeline, PDF, health-worker mode, airplane mode | all pass on the 4 GB phone |
| TR2 | tier recommendation from `totalMem` / storage (unit tests with fake values) | correct tier for each band |
| TR3 | Standard (1B LoRA) on `llm_val`: EXPLAIN valid ≥ 0.99, guard 0, tier ok 1.0, free-text use ≥ 0.8; EXTRACT field acc ≥ 0.92, hallucinated fields after validation 0 | **PR** |
| TR4 | Standard language gate: 30 HI + 30 KN explanations, native-speaker score ≥ 4.0/5, 0 medical meaning changes | per language; failing language → English LLM text + note |
| TR5 | blind A/B: Standard vs Full explanation (2 raters × 50) | Standard not worse than Full by > 15 pts preference |
| TR6 | bench on 4 / 6 / 8 GB phones: load time, first sentence time, tok/s, peak PSS, kills over a 3-day field use | Standard first sentence ≤ 10 s warm on the 6 GB phone; kills ↓ vs Full |
| TR7 | switching tiers keeps history, settings, timeline intact | instrumentation test |

## 4. Safety v2 (SF)
| ID | Test | Pass |
|---|---|---|
| SF1 | `redflag_v2_cases.json` (≥ 8 cases per rule R9–R15 incl. boundaries + near-misses), Python ≡ Kotlin | 100 % |
| SF2 | conditional safety questions appear whenever their cue is present (blisters, fever, swelling, new medicine, infant) | UI tests for each cue |
| SF3 | tier monotonicity property test with R9–R17 included (10,000 random inputs) | 0 violations |
| SF4 | dermatologist sign-off on R9–R17 wording and thresholds | recorded in decisions.md before release |
| SF5 | under-triage on `india_test` + `field_v1` (reference = rules ∨ true-label floor) | 0 for URGENT/HIGH references (CI reported) |
| SF6 | leprosy check: `leprosy_cases.json` (sensation test outcomes × patch × nerve symptoms) | HIGH exactly when the WHO sign pattern is met; message present in every language |
| SF7 | cream check: never outputs "safe", never names a brand, never suggests a medicine (string tests over all outputs) | 0 violations |

## 5. Features (FT)
| ID | Test | Pass |
|---|---|---|
| FT1 | cream OCR on `cream_tubes_v1`: steroid ingredient detection | recall ≥ 0.95 on readable labels; unreadable → "couldn't read" (never silent) |
| FT2 | care navigation: Maps intent opens with the query; share sheet sends the PDF; offline APK still has no INTERNET permission | instrumentation + `aapt2` check |
| FT3 | household plan + reminders fire (WorkManager test driver) | pass |
| FT4 | check-ins day 7/14 + rule T4 fixtures | Python ≡ Kotlin; tier only rises |
| FT5 | languages: lint 0 missing keys for each shipped language; core result fully localized with LLM disabled | pass |
| FT6 | health-worker mode: 50-patient synthetic camp (queue, referral slips, CSV tally) on the 4 GB phone | no crash, tally sums correct, no names required |
| FT7 | reference photos: only redistributable images bundled (licence column check), shown only for categories in the result | 100 % |
| FT8 | contribution export: consent screen required, zip contents = photo + answers + doctor label only, withdrawal deletes local copy | instrumentation + file inspection |
| FT9 | simple mode: 3-step flow, TalkBack labels, font 1.5× | UI tests |

## 6. Usability & field (UX)
| ID | Test | Pass |
|---|---|---|
| UX1 | 10 users (≥ 3 aged 55+, ≥ 3 low-literacy, HI/KN), task: photo → result → "where to go" | ≥ 8/10 complete unaided; SUS ≥ 70 |
| UX2 | comprehension: "what should you do next?" answered correctly from the result screen | ≥ 9/10 |
| UX3 | health-worker pilot (2–3 ASHAs, 4 weeks, partner PHC) | cases/day, referrals made, time per case, satisfaction; qualitative report |
| UX4 | Field Set study (IEC) endpoints: leaf top-3, group top-1, weighted κ triage, under-triage URGENT/HIGH | reported with 95 % CI; no claims before this |

## 7. Regression after every adopted change
pytest + JVM suites · safety S1–S10 + SF1–SF7 · C3/C5 for new `.tflite` · L5–L7 for new `.litertlm` · B3 timing on 4/8 GB phones · offline APK permission check · `india_val` leaf/group metrics unchanged (± 0.5 pt) for non-CV changes.
