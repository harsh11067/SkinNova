# SkinNova hazard log

Status: DRAFT by engineering, 2026-11-30. Not reviewed by a clinician. Reviewed every release (plan_v5 §5); "residual risk" is an engineering opinion until a dermatologist signs.
Control status: **tested** = an automated test exists and passes; **built** = code exists, not proven on a phone; **missing** = not built.

| ID | Hazard | Cause | Control | Status | Evidence | Residual risk | Owner |
|---|---|---|---|---|---|---|---|
| H1 | Missed melanoma / skin cancer | model gives low probability | R4 (p ≥ 0.15 → HIGH), R2 changing lesion, R3 persistent bleeding, class floor | tested (rules) | v2 recall at 0.15 on val 92.4 % (n 1,003, `reports/v4/compare_v2_base.json`): **about 1 in 13 is not flagged by the image alone** | HIGH | model |
| H2 | Suspicious lesion on Indian skin unmeasured | DermaCon-IN validation split has 0 suspicious lesions | none yet: needs partner-clinic data | missing | `compare_v2_base.json` suspicious_n = 0 | HIGH | data |
| H3 | Missed severe drug reaction (SJS/TEN, DRESS) | blisters after new medicine not asked | R9 + safety card | tested (rules), wording unsigned | `redflag_v2_cases.json` | MEDIUM | rules |
| H4 | Missed meningococcal / sepsis rash | non-fading rash + fever | R10 | tested (rules), wording unsigned | same | MEDIUM | rules |
| H5 | Missed anaphylaxis | hives + swelling / breathing | R11 (breathing trouble alone also fires) | tested (rules), wording unsigned | same | LOW-MEDIUM | rules |
| H6 | Missed eye shingles / cellulitis / eczema herpeticum / sick infant | | R12–R15 | tested (rules), wording unsigned | same | MEDIUM | rules |
| H7 | Missed leprosy sign | patch with lost feeling not tested | leprosy check | tested (rules), wording unsigned | `leprosy_cases.json` | MEDIUM | rules |
| H8 | Skin result for a non-skin photo | no real skin detector | gate v3: block / confirm / pass | tested on PC, not on a phone | test: 0.29 % of 14,951 pass, stained surfaces 3.9 % | LOW | model |
| H9 | Real skin photo blocked | detector too strict | t_block for ≤ 0.2 % on val; retake path | tested on PC | test: 0.10 % of 6,156; DermaCon-IN and SCIN 0 | LOW | model |
| H10 | False reassurance from "LOW" | tier LOW read as "safe" | tiers only rise; uncertainty shown; "see a doctor if…" | tested (monotone) / built (UI) | property tests | MEDIUM | product |
| H11 | Confident wrong answer (look-alikes) | weak ranking on phone photos | selective answers (leaf / group / can't tell) | scorecard tested; not in the app | v2 names the right condition first in 24 % of Indian photos it could name | HIGH | model |
| H12 | Worse on darker skin | training data mix | tone-weighted sampling, per-tone ladder item | tested (ladder) | v2 india_val top-3: FST III–IV 68.5 %, V–VI 58.0 % | HIGH | model |
| H13 | Automation bias: user follows a wrong result | trust in the app | never one bold diagnosis; reader study measures harm | built; study missing | none | UNKNOWN | study |
| H14 | Wrong or misleading translation | machine or unreviewed text | native-speaker review before shipping a language | missing for Kannada, partial for Hindi | none | MEDIUM | languages |
| H15 | Privacy leak through shared photos or bundles | names, EXIF location | bundle refuses identifying fields and photo metadata; offline flavor has no INTERNET | tested | `test_case_bundle.py`; APK 2026-11-30: 0 INTERNET permissions | LOW | app |
| H16 | Data used for training without consent | care consent treated as research consent | separate consent + doctor reply required | tested | `usable_for_training` | LOW | data |
| H17 | A new model silently weakens rules | rules read the old 10 class keys; 35 classes dilute probabilities | map leaves → old keys before the rules; rerun all safety fixtures at adoption | tested: mapping Python ≡ Kotlin (36 + 43 cases), wired in the app, all safety fixtures unchanged (JVM 51/51) | this log | LOW | model + rules |
| H18 | Wrong training labels teach wrong answers | folder / file-name labels | taxonomy tests, label audit | tested (one bug fixed: stock photos labelled photodermatitis) | `test_taxonomy_v3.py` | MEDIUM | data |
| H19 | Inflated accuracy claims | leakage, tuning on test, small sets | copy + patient leak checks, rules in git, patient-bootstrap CIs | tested | `docs/rules.md`, `test_scorecard.py` | LOW-MEDIUM | model |
| H20 | Outdated or tampered model pack | sideloading | manifest hash + ladder proof + rollback | missing | none | MEDIUM | app |

| H21 | Accuracy claim does not transfer to a new clinic | training and validation share sources | leave-one-source-out reported next to every accuracy number | tested | `reports/v5/loso_*.json`: top-3 falls 25–28 pts on Indian photos when DermaCon-IN is left out | HIGH | model |
| H22 | Over-triage: 26 of 35 leaves become old `other` (floor MODERATE) | old keys kept for the rules | accepted for v0.4, watched | measured | `overtriage_v4b0.json`: mild conditions rated LOW 30 → 41 % on Indian photos, 66 → 55 % on the mixed set | MEDIUM | rules |
| H23 | Cancer flag changes which lesions it misses | new model, same overall recall | R2, R3, class floor unchanged | measured | `overtriage_v4b0.json`: 92.4 → 92.5 %, but 29 lesions the old model flagged are now missed (30 the other way) | HIGH | model |
| H24 | Not-in-list conditions answered with confidence | open-set score too weak | selective answers; "conditions not on this list" class | **failed gate** | `cv56_v4b0.json`: AUROC 0.66 (needs 0.80) | HIGH | model |
| H25 | Mild fungal / eczema confusion and skindisnet-type photos got worse | data mix | ladder continuity | measured | `compare_v4b0.json`: SkinDisNet top-3 74.5 → 70.8 %; FST V–VI on the mixed val (n 56) 87.5 → 83.9 % | MEDIUM | model |

| H26 | **Skin cancer missed, independent biopsy-proven test** | training cancers come from dermoscopy and web sets | one specific notice (growth leads and no red flag yet), R2/R3/R4, class floor | **measured: poor** | `ddi_v4b0.json`: 72 % of 171 cancers flagged (old model 56 %), 58 % of benign flagged too, AUROC 0.61; Fitzpatrick V–VI 46 %, AUROC 0.51 (chance). The 92 % on `val` is in-domain only | **HIGH** | model + data |

Field incidents: `tests/fixtures/incidents.json` (empty; runner `ml/tests/test_incidents.py`). Every URGENT/HIGH case that SkinNova rated too low is added, root-caused within 7 days, and stays there forever.

Sign-off: dermatologist ______________  date ________  release ________ (none yet)
