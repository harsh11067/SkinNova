# Proof and accuracy without hiring a dermatologist

Replaces the parts of `plan_v5.md` that assumed a dermatologist partner from month 1 (§2.1 error audit, §2.2 clinic collection, §3 proof). Everything else in plan_v5 stays.

**The idea.** We don't need to *hire* a dermatologist. We need dermatologist *judgment*, and three free sources of it already exist:
1. **Expert labels inside public datasets.** DermaCon-IN (board-certified dermatologists, with diagnostic certainty, image gradability, lesion descriptors, skin tone), SCIN (up to 3 dermatologists' differentials per case), PASSION, DDI (biopsy-proven), PAD-UFES-20 (largely biopsy-proven).
2. **The treating doctor's diagnosis** that a patient already paid for: the prescription or visit note.
3. **People who need a research project more than money**: MBBS students (ICMR STS), interns, PG residents and medical faculty who need publications, pharmacy and nursing students. Their currency is co-authorship, not fees.

An AI judging its own model's mistakes proves nothing, so nothing below uses one for that.

---

## 1. Error audit without a human tagger

Most of the 7 error causes in plan_v5 §2.1 can be decided **from expert metadata and measurements**, not from anyone's opinion. Script: `ml/eval/error_audit.py`, run on every model's `india_val` errors.

| Cause | How it is decided (no human, no AI judgment) |
|---|---|
| **T** outside taxonomy | the dermatologist's label maps to no shipped leaf (label map v3) |
| **Q** photo quality | DermaCon-IN `gradability` field says poor, **or** measured blur (Laplacian variance) / exposure outside the capture-coach limits |
| **U** experts unsure | DermaCon-IN diagnostic certainty below "certain", or SCIN dermatologists disagree (top weight < 0.5). These aren't model errors, so they're reported separately |
| **A** look-alike | the predicted leaf is in the same group as the true leaf, or the pair is in the fixed look-alike list (tinea / eczema / psoriasis / pityriasis rosea / seborrheic, etc.) written **before** the audit |
| **S** tone | not per case: error-rate difference by Fitzpatrick/Monk group, with a confidence interval |
| **D** domain | not per case: error-rate difference by photo source (phone vs camera) |
| **L / M** label wrong or model failure | the remainder. Can't be split without a human, so it's reported as one honest bucket: "unexplained" |

**Label errors without a tagger:**
- **Cross-source conflicts:** the same image (verified copy) with different labels in two datasets. The pipeline already found 574 of these. Measurable, no opinion needed.
- **Duplicate-patient conflicts:** two photos of one patient labelled differently.
- **Dataset errata:** anything the dataset authors have corrected.

What remains truly unknowable (was the expert wrong?) stays inside "unexplained". That's the honest answer, not a gap to fill with an AI.

**If a human ever does it:** a one-time 2-hour review of 100 "unexplained" errors by a PG dermatology resident, as a co-author (§4). Optional. Nothing in the plan waits for it.

---

## 2. Evidence ladder (each level is real evidence, and none needs a paid dermatologist)

| Level | What | Who provides the "truth" | Cost | Status |
|---|---|---|---|---|
| **E1** External validation | Score on expert-labelled test sets from institutions we never worked with: `india_test` (DermaCon-IN), `passion_test`, DDI (biopsy), SCIN (multi-dermatologist). **Leave-one-source-out:** train without a source, test on it | the datasets' dermatologists / biopsies | 0 | now |
| **E2** Human baseline comparison | Compare with published physician accuracy on photo-only diagnosis. In a 2024 Nature Medicine experiment (46 conditions, light and dark skin), dermatologists were 38 % accurate and primary-care physicians 19 %; AI support raised accuracy by 33 % and 69 % respectively. Use it as context, not as a head-to-head claim (different cases) | published study | 0 | now |
| **E3** Reader study with non-dermatologist readers | Readers: MBBS students/interns, pharmacy students and pharmacists (often the first stop for skin problems in India), nursing students, ASHAs. Each reads public expert-labelled cases with and without SkinNova. **Reference = the dataset's dermatologist/biopsy label.** Measures "does it help a non-specialist decide better", and "does it mislead them when wrong" | dataset experts | ethics review via a partner medical college; small honoraria optional | months 1–3 |
| **E4** Real-world labels from treating doctors | Users who have already seen a doctor photograph the skin + the diagnosis line of their prescription (consented, in the app). Label source = `treating_doctor`, weighted lower than dermatologist labels, **training only, never test** | the doctor the patient already paid | 0 | after v0.5 |
| **E5** Prospective clinical study | Consecutive patients, two dermatologists | dermatologists | needs a funded partner | when E1–E3 results attract one (§4) |

E1–E3 are enough for an honest paper (technical + reader study) and for any grant or competition. E5 becomes reachable *because* E1–E3 exist: people fund and join projects that already show results.

### E3 reader study, concrete design (no dermatologist needed)
- **Cases:** 120 photos + questionnaire answers, from `india_test` (60), `passion_test` (30) and DDI (30), stratified by group, tone and urgency. Cases never used to train or tune.
- **Readers:** 3 groups × 8–10 readers (medical students/interns, pharmacy, ASHA/ANM/nursing).
- **Design:** each reader reads all cases twice, unaided and with SkinNova, in random order with a ≥ 2-week washout. Tablet app, ~60–90 min per session.
- **Endpoints:**
  - *Primary:* correct action. Map the true diagnosis + red-flag status to "urgent / see a doctor soon / home care first" with a fixed table written before the study.
  - *Secondary:* correct group, true diagnosis in top-3, time, confidence.
  - *Harm:* when SkinNova was wrong, how often aided readers changed a correct answer to a wrong one.
- **Analysis:** mixed-effects logistic regression (reader and case random effects). A 20-case × 4-reader pilot sets the final numbers.
- **Ethics:** readers are the human participants (minimal risk, no patients). Run it through a partner medical college's ethics committee with a faculty co-investigator, or as an MBBS student's ICMR STS project (§4).

---

## 3. Accuracy: what moves it most, needing no doctor

Ordered by expected gain on Indian phone photos. Today's starting point on DermaCon-IN validation (505 photos): top-1 24 %, top-3 53 %, with a model never trained on Indian photos.

1. **Train on DermaCon-IN train** (patient split, frozen val/test untouched). The single largest expected jump. Every other item is measured on top of this.
2. **Use the expert metadata as training signal:**
   - diagnostic certainty → soft labels or loss weights;
   - gradability → drop or down-weight ungradable images;
   - lesion descriptors → concept heads (plan_v5 §2.4);
   - body part → the answers model.
   This uses the dermatologists' work already in the data.
3. **SCIN multi-dermatologist soft labels** instead of dropping disagreements.
4. **Teacher ensemble → phone student** (plan_v5 §2.4), with leave-one-source-out checks so gains aren't one dataset's quirks.
5. **Case-level input** (close-up + context photo). DermaCon-IN has ~1.8 images per patient to train it.
6. **Error-audit-driven cycles** (§1): the biggest automatic bucket decides the next fix.
7. **Selective answers** (plan_v5 §2.7): leaf only when reliable, otherwise group, otherwise "can't tell". Accuracy *on what the app says* rises immediately, honestly.
8. **Treating-doctor labels (E4)** as they accumulate, for training only.

Release ladder (plan_v5 §2.8) unchanged: no regression ships.

---

## 4. Who to ask instead of paid dermatologists

| Who | What they get | What we ask | Why it can work |
|---|---|---|---|
| **MBBS student (1st–3rd year) + their faculty guide** | an ICMR Short Term Studentship project (stipend, certificate, a research line on their CV) | run E3 as their STS project; their college's ethics committee reviews it; their guide is co-investigator | STS is meant for undergraduate medical students' independent projects under a faculty guide, requires ethics approval, and pays a stipend after the report is approved. Check the next call's dates on icmr.gov.in |
| **Community Medicine (PSM) department** | field-research output, publications | ethics route, access to ASHA training sessions, E3 readers | they run community studies with ASHAs routinely; more reachable than dermatology OPDs |
| **Dermatology PG resident / junior faculty** | co-authorship on 2 papers (residents and faculty need publications) | 2-hour review of R9–R17 wording; optional 100-error review | a small, bounded ask, paid in authorship |
| **Pharmacy college** (B.Pharm/Pharm.D students, faculty) | a student project, co-authorship | pharmacist readers for E3; review of the cream-check ingredient list | pharmacists see skin problems first in India and know the creams |
| **Nursing college** | student project | nurse/ANM-trainee readers | same reader pool as frontline workers |
| **NGO / PHC working with ASHAs** | a free tool shaped around their needs | 30-minute usability sessions on sample cases (no patients) | already in the outreach drafts |

**Rules for every outreach:** ask for one small, bounded thing first; offer authorship and credit, not vague "collaboration"; state current numbers honestly; never ask for patient data before ethics approval.

---

## 5. Make it feel instantaneous

The core result is already ~1 s after Analyze. Next:
1. **Live preview analysis.** The image model runs on camera preview frames (~3–5 per second, downscaled) and shows "skin detected · focus ok · light ok". Optionally the **group** guess appears before the shutter is pressed. The press then just confirms.
2. **Cold start under 1.5 s:** Android baseline profiles, lazy init of everything except the camera and the image model, `.tflite` memory-mapped from the APK (already uncompressed).
3. **No waiting on Gemma anywhere** on the main path (result, Hindi/Kannada, PDF, timeline, Field mode). Gemma only for "Explain more" and Ask.
4. **Instant symptom-only mode:** body map + answers → group-level guidance in < 100 ms, for when a photo isn't possible (scalp, private areas, poor light).
5. **Precomputed content:** condition pages, Learn lessons, reference photos load from local storage with no generation.
6. **Lite tier as default** on phones under 6 GB RAM (plan_v4 §B1).

---

## 6. Offline-first features that matter in real use

| Feature | What it solves |
|---|---|
| **QR case summary** | the health worker shows a QR code; the doctor scans it with any phone, no internet. Compact case JSON (answers, result, rule messages, model version), split over 2–3 QR codes if needed |
| **SMS summary** | the system share sheet → SMS app, for families with feature phones or no data (no SMS permission needed) |
| **Phone-to-phone model updates** | model packs shared over Nearby Share / Bluetooth / SD card between health workers; installed only if the manifest says it passed the release ladder |
| **Works on Android Go / 2–3 GB RAM** | Lite tier, APK target < 40 MB, no Google Play services required for the core path |
| **Private mode** | groin/genital/breast photos are never saved, blurred in history, excluded from contribution by default |
| **Shared family phone** | profiles with their own history; PIN per profile (exists) |
| **Voice-first navigation** | every screen readable aloud; answers by voice; for users who can't read |
| **Offline condition library** | ~30 conditions × brown-skin reference photos (licensed), in every shipped language |
| **One-tap emergency** | 112/108 call button on URGENT results (dial intent, no permission) |
| **Offline reminders** | re-photo, household treatment, follow-up visit: all local notifications |
| **Low-storage mode** | history thumbnails only; full photos auto-deleted after N days unless the spot is tracked |
| **Battery-light** | no background work except reminders; image model only while the camera is open |

---

## 7. Revised outreach drafts (replace the 2 in `docs/proof/outreach_drafts.md`, keep them honest)

### 7.1 To an MBBS student or a Community Medicine faculty member
Subject: Research project idea: does an offline skin app help health workers refer correctly? (ICMR STS-sized)

Dear [name],

We are an engineering student team at [college] building SkinNova, a free Android app that works without internet and helps people decide whether and how urgently to see a doctor about a skin problem. It is educational and does not diagnose.

We want to test it honestly and need a medical partner to lead the study. The study: 120 expert-labelled skin photos (from published Indian and African datasets), read by medical, pharmacy and nursing students and ASHAs, with and without the app. Does the app help them choose the right action, and how often does it mislead them when it is wrong? No patients are involved; the readers are the participants.

It could fit an ICMR Short Term Studentship with your college's ethics committee. We build the app and the reading tool, prepare the cases and do the analysis. You lead the clinical design, the ethics submission and the study, and you are first or senior author.

Current honest numbers: on 505 Indian outpatient photos our present model named the recorded condition first in 24 % and in its top three in 53 %. We are retraining on Indian data now, with our test sets and adoption rules fixed in advance.

Could we have 20 minutes?

[name, college, phone]

### 7.2 To a dermatology PG resident / junior faculty
Subject: 2 hours of review, in exchange for co-authorship: emergency skin warning rules

Dear Dr [name],

We are an engineering student team building SkinNova, a free offline skin-information app for people and health workers in India. It doesn't diagnose; it tells people how urgently to see a doctor.

We have written seven emergency warning rules (severe drug reaction, non-fading rash with fever, swelling with hives, eye shingles, spreading cellulitis, eczema with sudden painful sores, infants with fever and rash). We need a dermatologist to check the wording and thresholds, about 2 hours, by email. You would be a co-author on the papers that report the app's evaluation, and credited in the app.

[name, college, phone]

### 7.3 To a pharmacy college
Subject: Pharmacists as readers in a study of an offline skin app, plus a short ingredient-list review

Dear [name],

[same introduction as 7.1]. Pharmacists are often the first person people ask about a skin problem. We would like 8–10 pharmacy students or pharmacists as readers in a study (90 minutes, no patients), and one faculty member to review the list of topical steroid ingredients our app warns about when it sees a possible fungal infection. Co-authorship and credit offered.

[name, college, phone]

### 7.4 To a PHC / NGO working with ASHAs
Keep the existing draft 2 (usability on sample cases, no patients).

---

## 8. Changes to plan_v5
- §2.1 error audit → this file §1 (automatic, metadata-based; optional resident review).
- §2.2 partner clinic collection → moves to E5; the data engine starts with E1 datasets + E4 treating-doctor labels.
- §3.2 reader study → E3 design above (non-dermatologist readers, dataset reference).
- §3.3 prospective study → E5, when a funded partner exists.
- §6 people → this file §4.
- Roadmap month 1: train on DermaCon-IN (§3.1) + automatic error audit + E1 scorecard + send drafts 7.1–7.3 to ≥ 3 medical colleges, 1 pharmacy college, 1 NGO.
