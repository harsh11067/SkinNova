# SkinNova: Plan v5, build it real, prove it, keep making it more accurate

Base: v0.3.0 shipped (result-first, deterministic writer, capture coach, rules R1–R8 + timeline), v4 in progress (DermaCon-IN arrived, india_val/test frozen by Subject_ID, skin gate v3, taxonomy v3, teacher candidates MONET / DINOv2-B / EVA02-B).
Companion docs stay valid: `data_v4.md` (sources, taxonomy, recipe), `test_v4.md` (gates). v5 extends them; it doesn't replace them.

---

## 0. North star

**SkinNova is the offline skin-health system for people who can't easily see a dermatologist: individuals, frontline health workers and the doctors they refer to.** It gets more accurate every release on Indian skin and phone photos, and it is proven, with published numbers, to help real people make better decisions.

"Real" has a strict meaning here. v5 is done only when all four are true:
1. **Accurate:** measured on Indian phone photos that the team never trained or tuned on, with every release at least as good as the last (§2.8 release ladder).
2. **Proven useful:** a reader study shows health workers and doctors decide better *with* SkinNova than without it (§3.2).
3. **Used:** a health-worker pilot runs for at least 4 weeks at a real health centre, and the referrals it produced are tracked (§3.4).
4. **Safe:** no urgent or high-risk case rated too low in any evaluation, a hazard log, a dermatologist-signed rule set, and a way to catch and fix field errors (§5).

**Accuracy is the MVP. It's not negotiable.** No feature ships if it costs accuracy, and no release ships if it regresses any accuracy gate. Everything else in this plan exists to make the accuracy engine stronger (better data, better labels, better photos, better use of answers) or to prove what it achieves.

---

## 1. Where we stand (honest)
| Area | Status |
|---|---|
| Image model on in-distribution test | top-1 78 %, top-3 95 % (atlas-heavy data) |
| Image model on phone photos (SCIN) | top-1 ~49 %, top-3 ~83 %; per-class recall 9–34 % for eczema / contact / tinea / psoriasis |
| Taxonomy | 10 classes; 55 % of real phone photos fall outside it |
| Answers / calibration / short lists | measured: can't rescue a weak image ranking (v2.1) |
| Data | ~77 % atlas/web, ~23 % phone, 0 % Indian until DermaCon-IN (now in) |
| Product | strong offline app: result in ~1 s, rules, timeline, Hindi, voice, PDF |
| Proof | none outside our own test sets |
The gap is clear: a good product shell around an image model that isn't good enough on the photos real users take.

---

## 2. The accuracy engine (core; runs every release, forever)

Every release goes through the same loop. Each turn of the loop must leave the model measurably better on Indian phone photos.

```
 ┌────────────── 1. Error audit (what is the model getting wrong, and why?) ───────────────┐
 │                                                                                           │
 ▼                                                                                           │
2. Pick the biggest error bucket ─► 3. Fix it with data / labels / model / input / answers   │
                                     │                                                       │
                                     ▼                                                       │
                          4. Train challenger ─► 5. Scorecard on frozen sets ─► 6. Ladder gate
                                                                                   │ pass
                                                                                   ▼
                                                     7. Ship ─► 8. Field cases + doctor labels ┘
```

### 2.1 Error audit (start of every cycle)
- Take 300 errors on `india_val` (and later field cases). Tag each with **one** primary cause:
  - **L** label wrong;
  - **T** true diagnosis outside the taxonomy;
  - **Q** photo quality (blur, distance, light);
  - **A** look-alike confusion (e.g. tinea ↔ eczema ↔ psoriasis);
  - **S** skin-tone related;
  - **D** domain (atlas vs phone);
  - **M** model capacity (none of the above).
- The tags are done by a dermatologist partner when available, by Harsh + reference atlas otherwise (marked as such).
- Output: `reports/v5/error_audit_<release>.json` and a ranked bar chart. **The biggest bucket decides the next cycle's main investment** (table below). This stops guesswork.

| Biggest bucket | Main investment that cycle |
|---|---|
| L label | label review sprint (§2.3) |
| T outside taxonomy | add leaves / groups (§2.2), open-set threshold |
| Q photo quality | capture guidance, best-of-burst, crop (§2.5) |
| A look-alikes | hard-pair data + hard-pair loss + concept heads (§2.4) + follow-up questions (§2.6) |
| S tone | tone-stratified data, targeted collection |
| D domain | more phone data, domain-balanced sampling, unlabeled-phone distillation |
| M capacity | stronger teacher / student / ensemble (§2.4) |

### 2.2 Data engine
1. **Now:** DermaCon-IN (India), SCIN with soft labels, Fitzpatrick17k, PASSION (after Harsh accepts its terms), PAD-UFES-20, existing sources (`data_v4.md`).
2. **Partner clinic collection** (from month 2, IEC approved): consented phone photos from 1–2 Bengaluru dermatology OPDs.
   - Patient's own phone + a standard phone; close-up + context photo.
   - Answers to the SkinNova questionnaire.
   - Two dermatologists' diagnoses (biopsy where done), and lesion descriptors.
   - Target ≥ 1,500 patients in 6 months (est., depends on the partner).
   - Split: a fixed slice becomes `field_v1` (test only, never trained on); the rest trains.
3. **Field loop** (from the health-worker pilot): cases with consent + the doctor's confirmed diagnosis come back as labelled data. Uncertain and wrong cases are prioritised for labelling (active learning: label what the model is least sure about).
4. **Hard-case mining:** from unlabeled phone photos (SCIN unlabeled, consented field photos), pick the images where teacher models disagree most → send to dermatologist labelling first.
5. **Every image carries:** source, licence, patient id, phone/clinic flag, tone (Fitzpatrick + Monk where possible), body site, label certainty, labeller. Dedupe and the cross-dataset leakage check run on every ingest (hard fail).

### 2.3 Label quality
- Teacher out-of-fold probabilities → confident-learning flags → top 500 suspicious labels reviewed per cycle.
- Two-reader labelling for new data; a third reader adjudicates disagreement. Inter-rater agreement (κ) is reported, because it sets the ceiling.
- Soft labels where the experts disagree (SCIN weighted differentials, DermaCon-IN certainty): the model learns honest ambiguity.

### 2.4 Model
| Component | Design | Gate |
|---|---|---|
| Teachers | MONET, DINOv2-B, EVA02-B (+ DermLIP / PanDerm if their terms are accepted); fine-tuned on all train data at 448 px | each scored on india_val (CV-cmp); keep the best 2–3 |
| **Teacher ensemble** | average logits of the best teachers | ensemble ≥ best single teacher + 1 pt top-3, else the single best |
| Student | EfficientNet-B0/B2, MobileNetV4-M; 384–448 px; distilled from the ensemble on labelled + unlabelled phone photos | top-3 within 4 pts of the teacher ensemble; ≤ 1.5 s 4-view TTA on the 4 GB phone |
| On-device ensemble | 2 students of different architecture, logits averaged | ≥ +1 pt top-3 **and** better NLL vs one student, within the latency budget |
| Hierarchy | leaf + group heads, group = sum of leaves | group top-1 reported always; target ≥ 85 % |
| **Concept heads** | multi-label heads for lesion descriptors (DermaCon-IN's 47 descriptors, SCIN textures; MONET can pre-annotate, dermatologist spot-check): ring/annular, scale, papule, pustule, plaque, vesicle, hypopigmented, hyperpigmented, crust, etc. | concept AUROC ≥ 0.80 per shipped concept; leaf top-3 not lower with the concept heads attached |
| Look-alike training | hard-pair sampling + a margin loss on the main confusion pairs from the error audit | pair-confusion rate ↓ ≥ 20 % relative |
| Open-set | energy score → "not in our list" | AUROC ≥ 0.80 on held-out conditions |
| Calibration | temperature (or vector scaling) on phone-photo val | NLL/ECE ↓ on val; reported per tone |

Concept heads do three jobs at once:
- **Explain what is visible:** "ring-shaped edge, fine scale", grounded in the photo, not invented by an LLM.
- **Help with look-alikes:** they push the model to learn the features dermatologists use.
- **Feed the answers + concepts model** (§2.6).

### 2.5 Better input = better accuracy
- **Case, not photo.** Each analysis is a *case* with 1–3 photos: close-up (required), context (recommended), second site (optional). Train a small attention-pooling head over per-photo embeddings using DermaCon-IN's multiple images per patient. Gate: case-level top-3 ≥ single best photo + 2 pts on india_val.
- **Tap the spot → multi-scale crops** (1×/2×/3×) averaged with full-frame TTA.
- **Capture coach v2:** distance via apparent lesion size, glare detection, white-balance hint, a "hold steady" burst (best-of-5).
- **Macro mode** (optional clip-on lens) for moles, with its own validation before any claim.

### 2.6 Use the answers properly (this time with a strong image model)
v2.1 fusion failed because the image evidence was too weak and the SCIN answers were thin. Retry once the v4 student is adopted:
- **Inputs:** image leaf log-probabilities + concept probabilities + body site + duration + itch/pain + age + household + new exposure.
- **Training data:** DermaCon-IN body parts/descriptors/demographics, SCIN answers, then partner-clinic questionnaires (the richest source).
- **Adaptive follow-up questions:** asked only when the top two leaves are close; 1–3 questions chosen by expected information gain, using answer statistics learned from clinic data. Safety questions are always asked, never chosen by the policy.
- **Gate:** top-1 ≥ +3 pts or NLL ≤ −0.10 on the clinic val split; simulated follow-up on real answers gains ≥ +2 pts top-1 for the cases where it asks.

### 2.7 Answer only when sure enough (selective prediction)
Publish a **risk–coverage curve**: accuracy vs share of cases where SkinNova commits to a leaf.
- **Leaf mode:** committed only above a threshold that gives ≥ 85 % leaf accuracy on val (target).
- **Group mode:** below that, it answers at group level when the group is ≥ 85 % accurate.
- **Below both:** "I can't tell from this photo" + what would help + care navigation.

This is how SkinNova stays accurate on what it says, while being honest about what it can't see.

### 2.8 Scorecard and release ladder (non-negotiable)
Every model candidate gets the same scorecard on frozen sets: `india_val` (selection), `india_test` (once per release candidate), `passion_test`, `scin_holdout`, `external_bd`, and `field_v1` when it exists.
Scorecard rows:
- **Ranking:** leaf top-1/top-3, group top-1.
- **Honesty:** risk–coverage (accuracy at 50/70/90 % coverage), NLL, ECE.
- **Safety:** suspicious-lesion recall, under-triage of HIGH/URGENT.
- **Fairness and reach:** per-tone (Fitzpatrick + Monk) gap, coverage of real diagnoses.
- **Confusions and cost:** confusion-pair rates, latency and size.

**A challenger replaces the champion only if all of these hold:**
1. leaf top-3 on india_val ≥ champion + 1.0 pt, **or** ≥ champion − 0.3 pt with group top-1 or accuracy-at-70 %-coverage ≥ +2 pts;
2. suspicious recall ≥ champion − 0.5 pt, and 0 new under-triage of URGENT/HIGH;
3. per-tone top-3 gap not wider than the champion's;
4. no continuity set drops > 1 pt top-3;
5. on-device parity (PC vs phone) passes; latency within budget on the 4 GB phone.

A failed challenger keeps its report and the error audit continues; there is no "ship anyway".

### 2.9 Accuracy targets (staged, set against measured baselines)
Targets are set **after** the v4 teacher numbers exist, as deltas, never invented ahead:
- **v0.4 (v4 student):** pass CV2 (CV-cmp top-3 ≥ v2 + 5 pts on india_val).
- **v0.5:** + concept heads + case-level fusion + answers model: india_val leaf top-3 ≥ v0.4 + 5 pts, group top-1 ≥ 85 %.
- **v0.6 (first clinic data):** field_v1 measured; risk–coverage at 70 % coverage ≥ 80 % leaf accuracy (target).
- **Every later release:** ladder (§2.8); quarterly report of the accuracy trend on india_test and field.
Compare against the DermaCon-IN paper's own baselines on its split too, so the numbers can be checked against the literature.

---

## 3. Proof program (how the world knows it works)

### 3.1 SkinNova-IN benchmark
`india_test` + `passion_test` + `field_v1`, with a fixed evaluation harness (`ml/eval/scorecard.py`), fixed metrics and a public results table per release. The harness can be run **by a partner on their own data without the data leaving their computer**: they run our script, send back only the metrics JSON. That's independent validation without data sharing.

### 3.2 Reader study: does SkinNova help people decide better?
The study that turns "a model with X % accuracy" into "a tool that helps".
- **Cases:** 150 phone-photo cases from the partner clinic set (not used in training), with answers, stratified by group, tone and urgency; reference = 2–3 dermatologists, biopsy where done.
- **Readers:**
  - 10 frontline health workers (ASHA / ANM / CHO);
  - 10 GPs / MBBS doctors;
  - 5 dermatology residents (ceiling check).
- **Design:** multi-reader multi-case crossover. Each reader reads each case twice, once unaided and once with SkinNova's result (order randomised, ≥ 2-week washout).
- **Endpoints:**
  - *Primary:* correct referral decision (refer urgently / refer soon / home care), weighted against the reference.
  - *Secondary:* correct group, correct diagnosis in top-3, confidence, time per case, **harm: aided readers following a wrong SkinNova result** (automation bias).
- **Analysis:** mixed-effects logistic regression with reader and case random effects (MRMC), 95 % CIs.
- **Size check:** a 20-case × 4-reader pilot first. It estimates the effect and the variance, and the final reader/case numbers are recalculated from it (the numbers above are starting estimates).
- **Success:** aided correct-referral rate higher than unaided with the CI excluding 0 for health workers and GPs, and no increase in under-referral of urgent cases.

### 3.3 Prospective field validation
`field_v1`:
- ≥ 300–400 consecutive OPD patients, all ages and tones, own phone + standard phone, IEC approved (CTRI registration if the IEC asks).
- **Endpoints:** leaf top-3, group top-1, risk–coverage, triage agreement (weighted κ), under-triage URGENT/HIGH (target 0, CI reported), usability (SUS).
- Run on the release candidate only; results reported whatever they are.

### 3.4 Health-worker pilot (implementation)
- 3–5 health workers, 1 PHC/CHC, 6–8 weeks, SkinNova Field mode (§4.2).
- **Measured:** cases seen, referrals made, referral completion (did the person reach the doctor?), the doctor's diagnosis vs SkinNova, time per case, health-worker confidence before and after, problems found.
- **Safety:** every referral decision stays the health worker's. SkinNova is support, not an order.

### 3.5 Publication
1. **Technical paper:** a distilled phone model on Indian skin: teacher vs student vs published baselines, risk–coverage, per-tone, concept heads. Venues: ML4H, CHIL, a MICCAI workshop.
2. **Reader study paper** (§3.2). Venues: a digital-health or dermatology journal.
3. **Benchmark + harness release** (§3.1).

---

## 4. The bigger product: one engine, three surfaces

```
                        ┌──────────── SkinNova Core (shared, offline) ────────────┐
                        │ image models · concepts · rules · answers model ·       │
                        │ writer (all languages) · timeline · case format · LLM tier │
                        └──────┬──────────────────┬───────────────────┬───────────┘
                               │                  │                   │
                    SkinNova (people)    SkinNova Field (health    SkinNova Clinic (doctors)
                    Android app          workers) Android mode     tablet/laptop review app
                               └──── case bundles (consented, on tap) ───┘
                                                  │
                                     doctor-confirmed labels → data engine (§2.2)
```

### 4.1 SkinNova (individuals)
Everything in v0.3–v4 plus:
- **Cases instead of single photos** (§2.5).
- **"What SkinNova sees":** detected concepts drawn on the photo as chips, e.g. "ring-shaped edge", "fine scale".
- **Selective answers:** leaf / group / "can't tell" (§2.7).
- **Tiers:** Lite / Standard / Full (`plan_v4.md` §B1).
- **Already planned in v4:**
  - emergency rules R9–R15;
  - leprosy sign check;
  - cream check;
  - care navigation;
  - household plan;
  - check-ins;
  - Kannada and other languages;
  - simple mode;
  - Learn.
- **Body map:** spots tracked over time on a front/back body outline; SkinTimeline per spot.

### 4.2 SkinNova Field (frontline health workers)
- **Camp mode:** fast queue for 50+ people a day, patient codes instead of names, batch analysis while the health worker moves on.
- **Referral slip** (PDF / printable / share), with follow-up reminders: "Did Ramesh reach the PHC?" → referral completion tracking.
- **Village tally:** weekly counts of scabies / fungal / leprosy-sign / urgent, exported for the PHC medical officer.
- **Training:** condition cards, reference photos on brown skin, quizzes, a confidence log.
- **Supervisor view:** a PHC medical officer reviews the week's referrals on the same phone or a tablet.

### 4.3 SkinNova Clinic (dermatologists and PHC doctors), closes the loop
- **Review queue:** a Windows/Linux desktop app or tablet. It receives case bundles from Field mode (USB, local Wi-Fi, or shared via the user's own channel; no SkinNova server needed).
- **Doctor's reply:** diagnosis + advice, sent back as a bundle the health worker imports.
- **Every confirmed case** (with consent) becomes a labelled training example. This is the data engine's main long-term source (§2.2).
- **Teledermatology option:** works alongside eSanjeevani where the doctor uses it. SkinNova adds the structured case and the photos.

### 4.4 Case bundle (open format)
A zip with `case.json` (answers, rule messages, model versions, results, concepts, timeline metrics, consent record) + photos. A versioned schema, readable by any tool, and mappable to FHIR resources for future ABDM integration. No names unless the user types one.

### 4.5 On-device model updates
Model packs (`.tflite` + labels + manifest) can be updated without a new APK. They're sideloaded or, in the online flavor, downloaded on Wi-Fi. A pack is installed only if its manifest says it passed the §2.8 ladder; the app keeps the previous pack for rollback.

---

## 5. Safety and quality system
- **Hazard log** (`docs/safety/hazard_log.md`): each hazard (missed melanoma, missed drug reaction, false reassurance, wrong language, automation bias, privacy leak) with cause, control (rule / test / UI), residual risk, and owner. Reviewed every release.
- **Dermatologist-signed rule set:** R1–R17, condition cards, Learn content; the signature and date are recorded per release.
- **Monotone safety:** tiers can only rise (existing property tests extend to every new rule and model).
- **Field incident process:** any case where SkinNova was wrong on an URGENT/HIGH case (from the pilot, the clinic queue or a user report) → logged, root-caused within 7 days, fixed as a rule/data/model change, added to a permanent regression set (`tests/fixtures/incidents.json`).
- **Automation-bias guard:** the reader study measures it. The UI always shows uncertainty and "what would change this", and never a single bold diagnosis.
- **Privacy:** offline by default, no INTERNET permission in the offline flavor, consent screens for every export, data minimisation in Field mode. The DPDP Act 2023 applies to consented data the project receives.
- **Regulatory:** educational claims until §3.2–3.3 report. Before any screening/triage claim or programme rollout, get a CDSCO software-as-medical-device opinion. (Not legal advice.)

---

## 6. People and partners
| Role | Who | Needed for |
|---|---|---|
| Model + app engineering | Harsh + Opus | §2, §4 |
| Data and labelling lead | teammate 1 | §2.2–2.3, error audits |
| Product/design + languages | teammate 2 | §4, Kannada/Hindi review, usability |
| Clinical partnerships + study coordinator | teammate 3 | §3, IEC, consent, pilot |
| Dermatologist partner(s) | 1–2 Bengaluru dermatology departments | labels, rule sign-off, reader study reference, clinic collection |
| PHC / NGO partner | 1 health centre or NGO working with ASHAs | pilot, Field mode feedback |
| Biostatistics advice | faculty / partner hospital | reader study design and analysis |
Outreach starts in week 1, because IEC approval and partner agreements take longer than any engineering task.

---

## 7. Roadmap (6 months)

| Month | Accuracy engine | Proof | Product |
|---|---|---|---|
| 1 | v4 teachers → ensemble → student (CV1/CV2); first error audit on india_val; label review sprint 1 | partner outreach; reader-study protocol draft; IEC submission (clinic collection + field set) | v0.4: v4 student, Lite tier, R9–R15 (draft wording), Kannada |
| 2 | concept heads; hard-pair training; open-set; error audit 2 | 20 × 4 reader pilot (if partner ready) | case = 1–3 photos; selective answers; "what SkinNova sees" |
| 3 | case-level fusion; answers model v2 (DermaCon-IN + SCIN); first clinic data in (if IEC done) | reader study main run starts | v0.5: Field mode MVP (camp queue, referral slip, tally); leprosy check; cream check |
| 4 | retrain with clinic data; error audit 3; on-device ensemble test | field_v1 collection (prospective) | Clinic review app MVP; case bundles; model packs |
| 5 | active-learning round from field/clinic; calibration on clinic val | health-worker pilot (6–8 weeks) | Standard tier (1B); body map; check-ins |
| 6 | v0.6 champion via ladder; india_test + field_v1 scorecard | reader study + field + pilot analysis; papers drafted | v1.0 candidate: everything above, hazard log closed for v1 |

---

## 8. Risks
| Risk | Effect | Mitigation |
|---|---|---|
| No dermatologist partner in month 1–2 | no clinic data, no reader study | contact ≥ 5 departments; start with a smaller retrospective reader study on public photos labelled by one partner |
| IEC slower than planned | field set and pilot slip | submit in week 2; continue accuracy work on public data meanwhile |
| Teacher licence terms block use | weaker teacher | DINOv2/EVA02 (permissive) as fallback; measure both |
| Students can't keep teacher accuracy at phone size | smaller gain | B2 / MobileNetV4-M / on-device ensemble; case-level fusion; selective answers |
| Clinic data too small for some leaves | uneven per-class accuracy | group answers, leaf eligibility rule, targeted collection by error-audit bucket |
| Automation bias in health workers | harm when SkinNova is wrong | measured in the reader study; UI design; training module; referral stays the human's decision |
| Scope too big for the team | nothing finished | the ladder and the error audit always come first; product items are cut before accuracy items, never the reverse |

---

## 9. Beyond v1 (2–3 years)
- **A model that learns in the field without photos leaving phones:** federated fine-tuning of a small head on doctor-confirmed cases across Field-mode devices, with secure aggregation.
- **Gemma that sees again:** once fine-tuned vision export or runtime LoRA works on-device, explanations point at the concept regions the image model detected.
- **District skin-health dashboard** from anonymous Field tallies: early warning for scabies and fungal outbreaks for district NTD officers.
- **Clinic edition on low-cost dermatoscopes** for mole triage, validated separately.
- **Wound and ulcer tracking** (diabetic foot, pressure sores) using the timeline engine.
- **More countries:** the same engine retrained with PASSION-like local data, starting with regions where the WHO Skin NTDs app is already used.
- **An open Indian skin benchmark** grown from consented SkinNova Clinic cases, governed with the partner institutions.

---

## 10. First two weeks (start here)
1. Finish v4 CV1: teachers on india_val; build the teacher ensemble if it helps.
2. Distil the student → CV2 gate → error audit 1 on its mistakes.
3. Write the reader-study protocol + IEC application (clinic collection + field set) with the dermatologist partner's input.
4. Email ≥ 5 Bengaluru dermatology departments and 2 NGOs/PHCs working with ASHAs.
5. Push v4 to GitHub; keep the rules file public in git.
6. Lite tier + R9–R15 fixtures (already in v4 week 1).
