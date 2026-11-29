# SkinNova: Plan v4, from a working demo to a useful product

Base: repo `0db1841` (v0.3.0, result-first, greedy, capture coach). Companion files: `data_v4.md` (data, taxonomy, training recipe), `test_v4.md` (every gate). Same working rules as before: pre-register each rule, choose on val, freeze tests, every number from a script.

---

## 0. Three decisions before any code (week 1)

| ID | Decision | Recommendation | Why |
|---|---|---|---|
| D-0 | Licence path | **Public-good (free, non-commercial) now**, keep a per-image `licence` column for a commercial retrain later | Almost all derm datasets, including the most useful new ones, are non-commercial (`data_v4.md` §1) |
| D-1 | Primary user | **Two modes**: individuals (as today) **and frontline health workers (ASHA/ANM/CHO)** | Health workers see many patients, can be trained, and refer into a free government system. That's where an offline skin tool changes outcomes most, and where the WHO Skin NTDs app already proves the use case (offline, information-only today) |
| D-2 | Claims | Keep "educational information + when to see a doctor". No "diagnosis", no "screening accuracy" claims until the clinical study (§D) | In India, software intended for diagnosis can fall under CDSCO medical-device rules. Get a regulatory opinion before changing claims. (Not legal advice.) |

---

## A. Accuracy: the real bottleneck

Details in `data_v4.md`. Summary of why, and what:
- **Why.** v2.1 showed the answers, calibration and short lists can't rescue a weak image ranking (fusion +0.7 pt top-1, conformal set of 6.7 / 10 classes). On phone photos, per-class recall is 0.09–0.34 for the common inflammatory/fungal classes, and 55 % of real phone photos are outside the taxonomy.
- **What.** (1) Indian and dark-skin phone data: DermaCon-IN, PASSION, SCIN soft labels. (2) A taxonomy that matches what people photograph: 3-level, ~30 conditions, group answers when leaves are unsure. (3) A dermatology foundation-model teacher distilled into the phone model. (4) Label cleaning, lesion-crop TTA, tone-stratified training, an open-set "not in list".
- **"Add many more diseases."** Agree, with one constraint. More classes with few images each make every class worse. Leaves ship only with ≥ 300 images (≥ 60 phone); the rest live inside their group. The hierarchy is what lets the list grow without hurting accuracy.
- **Headline metric moves** from SCIN-val (US) to `india_test` (DermaCon-IN patient split) and, once collected, `field_v1` (our own consented photos, two dermatologists).

---

## B. Product features (what makes it useful to real people)

Ordered by impact ÷ effort. Each has a test ID in `test_v4.md`.

### B1. Model tiers, including the lighter model you asked about
**Your question: will a second, lighter offline model make the app heavier, and is it worth it?**
- **App size:** no. Models are separate files the user imports or downloads, like today's Gemma file, so the APK stays ~the same. Phone **storage** grows only if the user picks that model; they choose one tier, not all.
- **Candidates (LiteRT-LM published files):** Gemma 3 1B ≈ 1.0 GB, Qwen3-0.6B ≈ 0.59 GB, Qwen2.5-0.5B ≈ 0.52 GB, vs our E2B 3.86 GB (Google's own E2B 2.58 GB). Gemma 3 1B is text-only with a 32 K context, and its multilingual scores are clearly below 4B (e.g. WMT24++ 35.9 vs 46.8), so Hindi/Kannada writing by a 1B model needs its own gate.
- **Is it worth it?** Yes, as a tier, **because of v0.3's result-first design**: the result no longer depends on the LLM. The LLM only writes the personal explanation, answers Ask SkinNova, extracts voice answers and translates free text. A smaller model doing that is acceptable if it passes the gates. It also fixes the real-world problem that 4–6 GB RAM phones (most of the Indian market) can't hold or keep E2B without being killed.
- **It won't improve accuracy at all.** Accuracy is the image model's job (§A). Don't sell the tier as "more accurate".

| Tier | What runs | Extra storage | Target phone | Default when |
|---|---|---|---|---|
| **Lite** | image model + rules + deterministic writer (EN/HI/KN…) | 0 | any Android 8+ | RAM < 4 GB, or user picks |
| **Standard** | Lite + Gemma 3 1B (or Qwen3-0.6B) LoRA for explain/Ask/voice | ~0.6–1.0 GB | 4–6 GB RAM | RAM 4–7 GB |
| **Full** | Lite + Gemma 4 E2B LoRA (today's) | 3.9 GB | ≥ 8 GB RAM | RAM ≥ 8 GB |
Device check at setup: `ActivityManager.MemoryInfo.totalMem`, free storage, Android version → recommend a tier; the user can switch in Settings. Lite must work completely (result, Hindi, timeline, PDF, health-worker mode) with **no LLM file at all**.
Standard-tier LoRA: same SFT v3 tasks (EXPLAIN, CHAT, EXTRACT, TRANSLATE), export via litert-torch (Gemma 3 / Qwen families are supported by LiteRT-LM).

### B2. Emergency red flags v2 (deterministic, highest safety value)
New rules R9–R15, asked as **fixed safety questions** that open only when a cue appears (blisters, fever, swelling, a new medicine), so the questionnaire stays short:
| Rule | Pattern | Tier | Message key |
|---|---|---|---|
| R9 | blisters or peeling skin + sores in mouth/eyes/genitals + a new medicine in the last 8 weeks | URGENT | `rf_r9` severe drug reaction: go to hospital now |
| R10 | spots that don't fade under a pressed glass + fever/unwell | URGENT | `rf_r10` |
| R11 | hives + swelling of lips/tongue/face or trouble breathing | URGENT | `rf_r11` call 112 / 108 |
| R12 | painful blistering band rash on forehead/near the eye/tip of nose | URGENT (same day) | `rf_r12` |
| R13 | red, hot, painful area spreading over hours/days + fever | URGENT | `rf_r13` |
| R14 | known eczema + sudden clusters of painful sores + fever | URGENT | `rf_r14` |
| R15 | baby < 3 months + fever + rash | URGENT | `rf_r15` |
Clinical content of each rule is reviewed and signed by a dermatologist partner before release (`docs/decisions.md`).

### B3. Leprosy sign check (India-specific, rule-based, refer-only)
Image data for leprosy is scarce, but WHO's clinical sign is checkable at home: a pale or reddish patch with **definite loss of feeling**. Guided test: the user (or a family member or health worker) touches the patch and normal skin with a cotton wisp or a pen tip, eyes closed, and compares. Plus questions about numbness/tingling or weakness in hands/feet. Positive → HIGH: "Some skin patches with reduced feeling need checking for leprosy. Diagnosis and treatment are free at government health centres." No image-based leprosy prediction in v4.

### B4. "What are you applying?" cream check
**Problem.** Over-the-counter creams combining strong steroids with antifungals/antibiotics are widely used on fungal infections in India. That can make the infection spread and harder to treat.
**Feature.** Photograph the tube → on-device text recognition (ML Kit bundled model, offline) → match the ingredient list against a curated list of topical steroids (clobetasol, betamethasone, mometasone, etc.).
- Suspected fungal infection, face, groin or a child + a steroid → MODERATE + plain explanation + "show this tube to the doctor".
- **Never** says a product is safe, never names brands, never suggests a different medicine.
- Works on what is printed; if the text can't be read, it says so.

### B5. Care navigation ("Where do I go?")
Shown for MODERATE and above:
- **Option cards:** nearest PHC/CHC/district hospital skin OPD; eSanjeevani free government teleconsultation; 112/108 for URGENT.
- **"Open Maps":** opens the phone's Maps app with "skin doctor near me" via a geo intent. SkinNova itself still needs no INTERNET permission.
- **"Share summary":** sends the Doctor Visit Summary PDF through the system share sheet (WhatsApp etc.), only on the user's tap.

### B6. Household and contagion plan
For scabies, tinea and impetigo results:
- A checklist: treat household contacts at the same time (as the doctor advises), wash bedding and clothes, don't share towels.
- Reminders, using the existing WorkManager.
- School/work note text.
All of it is deterministic content reviewed by the dermatologist partner.

### B7. "Is it getting better?" check-ins
Builds on SkinTimeline: a re-photo prompt at day 7 and day 14, with "better / same / worse" + metrics. Rule T4: same or worse after 14 days of self-care → ≥ MODERATE + care navigation.

### B8. Languages
The deterministic writer means a new language = translated phrase bank + UI strings, reviewed by a native speaker. That's ~1 week per language, with no LLM involved.
- **Order:** Kannada first (Bengaluru partners and testers), then Tamil, Telugu, Bengali, Marathi.
- **Voice:** Android `SpeechRecognizer` with offline packs where installed. The extraction validator stays the same.

### B9. Health-worker mode (ASHA/ANM/CHO)
- **Register and queue:** a patient register by code (no names required), offline, with an analysis queue for camp days (photograph many, results wait in a queue).
- **Referral slip:** PDF with the patient code, findings, rule messages, "refer to" and date.
- **Weekly tally:** counts of scabies / fungal / leprosy-sign / urgent per village, exported as CSV on tap for the PHC. This is the start of offline disease surveillance.
- **Training mode:** the condition cards + reference photos + a self-quiz.
- **Pilot:** needs an NGO/PHC partner (§E).

### B10. Similar reference photos (explanation by example)
On-device nearest-neighbour search over image-model embeddings of a **redistributable** reference library (CC BY sources + our consented set only). It shows 3 example photos per top category: "Examples of tinea on brown skin".
- Examples are labelled as examples, never as "matches".
- Shown only for categories already in the result.
- Storage: ~20 k × 256-d fp16 ≈ 10 MB + thumbnails (est.).

### B11. "What did the doctor say?" + contribution
After a visit, the user records the doctor's diagnosis on a saved result or timeline (local).
- **Optional consented export:** photo + answers + doctor label, on tap, as a zip the user sends to the project. DPDP-style consent text, can be withdrawn.
- **Why it matters:** this is how the Indian phone-photo dataset grows after the Field Set.

### B12. Simple mode and accessibility
Large text, icons + voice read-out for every screen, a 3-step flow (photo → 4 key questions → result) for elderly and low-literacy users; full TalkBack support (already A10-tested for the core screens).

### B13. Learn
Short offline lessons: steroid creams and fungal infection, fairness creams, sun protection on brown skin, when a mole needs a doctor, scabies myths. Deterministic, reviewed, in every language.

---

## C. Carry-over fixes from v0.3 (PROGRESS.md "Next")
| # | Item | Status |
|---|---|---|
| C1 | Device suite A1–A10, C5, TL3 on the phone; S8 latency bench; S11 airplane run on 2 phones | pending (needs phone) |
| C2 | S10 voice evaluation (recordings) | pending (needs recordings) |
| C3 | Timeline size error p90 31 % (fails 20 %) | keep "beta" label; revisit with coin-free scale in v5 |
| C4 | Seborrheic dermatitis dropped (69 images) | expected to return with DermaCon-IN / SCIN soft labels |
| C5 | Rules use SCIN-calibrated temperature? (item 6 not adopted) | re-run phone calibration on `india_val` after the v4 model |
| C6 | Device matrix: only one test phone (vivo, 8 GB) | add a 4 GB and a 6 GB phone (team phones) for the tier work |

---

## D. Clinical validation, privacy, regulation

- **Field Set study (needed before any usefulness claim).**
  - **Setup:** partner a dermatology department (Bengaluru medical college), get Institutional Ethics Committee approval, and register on CTRI if the IEC requires it.
  - **Sample:** ~300–400 consecutive OPD patients, all skin tones, adults and children with guardian consent.
  - **Photos:** taken by the patient with their own phone **and** by a research assistant.
  - **Reference:** two dermatologists' diagnoses, adjudicated; biopsy where clinically done.
  - **Primary endpoints:** true diagnosis in the leaf top-3; group top-1; triage agreement (weighted κ); under-triage of URGENT/HIGH (target 0, with a 95 % CI).
  - **Secondary:** usability (SUS), time per case, reasons for failure.
- **Privacy.** Everything stays on the phone by default (offline flavor has no INTERNET permission). Any data leaving the phone (contributions, health-worker tallies) is user-initiated, with explicit consent screens aligned to India's DPDP Act 2023. No names needed in health-worker mode.
- **Regulation.** Before any screening or triage claim, or a Play Store listing as a health tool: get a regulatory opinion on CDSCO software-as-medical-device classification and Play's health-app policy. Until then, keep the claims educational.

---

## E. Roadmap (12 weeks, team of 4–5)

| Weeks | Accuracy (Opus + data teammate) | Product (Opus + Harsh) | Outreach (teammate) |
|---|---|---|---|
| 1 | D-0..D-2; request DermaCon-IN + PASSION; label map v3 draft; freeze `india_val/test` on arrival | C1 device suite; tier device check; R9–R15 design | email 3 dermatology departments; NGO/PHC contacts for B9 |
| 2–3 | data pipeline v4 (dedupe across new sources, licence column); teacher fine-tune (Kaggle) | Lite tier end-to-end; R9–R15 + fixtures; B5 care navigation; Kannada strings | derm partner reviews R9–R15, B3, B6 content |
| 4–5 | distillation B0/B2/MobileNetV4; hierarchical + soft labels; crop TTA | B3 leprosy check; B4 cream check prototype; B6 household plan; B7 check-ins | IEC submission for the Field Set |
| 6–7 | label cleaning round; open-set; adoption on `india_val`; one run on `india_test` | Standard tier (1B LoRA) + gates; B10 reference photos; B9 health-worker MVP | usability round 1 (10 users incl. elderly, KN/HI) |
| 8 | v0.4 RC: regression, device matrix, report v4 | B12 simple mode; B13 learn | pilot plan with 2–3 ASHAs (after partner OK) |
| 9–12 | Field Set collection (after IEC) → `field_v1` once | v0.5 from usability + pilot findings; B11 contribution flow | pilot run 4 weeks; study analysis |

---

## F. Where this could go (v5+)

1. **A Gemma that sees the photo again.** When litert-torch can export vision (and audio) for fine-tuned checkpoints, or LiteRT-LM supports runtime LoRA on Google's QAT file, the explanation can point at what's visible ("the ring edge at the top"), grounded by the image model's group answer.
2. **NPU acceleration** on MediaTek/Qualcomm/Tensor via LiteRT NPU paths. A Full tier at Standard-tier speed.
3. **Federated improvement.** Health-worker devices fine-tune a small head locally on doctor-confirmed cases and share only weight updates, with secure aggregation. The model improves without photos leaving phones.
4. **District skin-health dashboard.** Anonymous weekly tallies from health-worker mode show a scabies or fungal outbreak in a block early, for the district NTD officer.
5. **Store-and-forward teledermatology.** A consented case bundle goes to a partner dermatologist's queue (via the online flavor or a clinic tablet), and the reply comes back to the health worker. This connects to eSanjeevani / ABDM (ABHA-linked health records) where that's allowed.
6. **Clip-on macro lens mode** (₹200–500 lenses) for mole close-ups, with its own validation, toward lesion triage that approaches dermoscopy.
7. **School and camp screening packs.** Batch mode, child consent flows, scabies/fungal/lice focus.
8. **Wound and ulcer tracking** (diabetic foot, pressure sores), using the same timeline engine. A large unmet need with the same "is it getting better?" question.

---

## G. Risks
| Risk | Mitigation |
|---|---|
| DermaCon-IN / PASSION access delayed or refused | PASSION + Fitzpatrick17k + SCIN soft labels first; the Field Set becomes the India source; plan doesn't block on one dataset |
| Non-commercial licences block a future product | D-0 + licence column; Path-B retrain on CC BY + own data |
| Teacher licence restricts use | DINOv2-B (Apache-2.0) as the fallback teacher; measure both |
| More classes → lower per-class accuracy | ≥ 300/≥ 60-phone rule; group answers; coverage metric |
| Health-worker mode used as a diagnostic device | training + referral-only language; regulatory opinion before any programme rollout |
| Cream check misses a steroid | never says "safe"; says what it read; "show the tube to the doctor" always |
| Standard tier writes poorer Hindi/Kannada | core result is deterministic; LLM text gated per language; English-only LLM text with a visible note if the gate fails |
