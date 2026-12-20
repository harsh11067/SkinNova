<div align="center">

<img src="docs/assets/landing.png" alt="SkinNova" width="260" align="right">

# SkinNova

### Offline, private, on-device skin information — in English, Hindi and Kannada (β)

A fine-tuned **Gemma 4 E2B** and a skin-image classifier running **entirely on an Android phone**: photo + symptoms in,
ranked possible conditions, a plain-language explanation, triage advice and a doctor-ready summary out.
No internet. No account. Nothing leaves the device.

![Android](https://img.shields.io/badge/Android-arm64%20%7C%20x86__64-3DDC84?logo=android&logoColor=white)
![Kotlin](https://img.shields.io/badge/Kotlin-Jetpack%20Compose-7F52FF?logo=kotlin&logoColor=white)
![Gemma](https://img.shields.io/badge/Gemma%204%20E2B-LoRA%20fine--tuned-4285F4?logo=google&logoColor=white)
![LiteRT-LM](https://img.shields.io/badge/LiteRT--LM-on--device-FF6F00)
![PyTorch](https://img.shields.io/badge/PyTorch-SkinNova_Advanced_%2B_Compact-EE4C2C?logo=pytorch&logoColor=white)
![Offline](https://img.shields.io/badge/works-in%20airplane%20mode-111827)

</div>

<br clear="right">

## Highlights

| | Achievement | Evidence |
|---|---|---|
| 🔒 | **100 % on-device.** The `offline` build ships with *no internet permission at all* (verified on the built APK) | [`reports/apk_check.json`](reports/apk_check.json) |
| 🧠 | **Fine-tuned Gemma 4 E2B beats stock Gemma** on the same frozen test cases: valid structured output **76.7 % → 99.3 %** (100 % after one self-repair), right condition in the top 3 **66 % → 93 %**, suspicious lesions surfaced **27 % → 100 %** | [`reports/llm_arms.json`](reports/llm_arms.json) |
| 🛡️ | **Safety that cannot be talked out of a referral:** 0 of 32 high-risk cases under-triaged, **30/30 prompt-injection attacks** neutralised, **60/60** red-flag rules, suspicious-lesion recall **91.9 %** | [`reports/safety.json`](reports/safety.json) |
| 📷 | **Skin-image classifier, 35 conditions:** on Indian **test** photos (766, kept out of every choice and scored once) the right condition is the first guess in **49 %** and among three in **70 %**. Optional large pack (download, then switch it on in the app): **61 %** and **81 %** (the goal set before the exam was 82 %: not met) | [`docs/accuracy.md`](docs/accuracy.md), [`reports/v7/final_exam.json`](reports/v7/final_exam.json) |
| 🎯 | **Every conversion verified:** PyTorch → TFLite max Δp **8.4e-5**; fine-tuned model → phone format within **2.5 points** of the original | [`reports/cv_parity.json`](reports/cv_parity.json), [`reports/parity_l6_skinnova_v2.json`](reports/parity_l6_skinnova_v2.json) |
| 📈 | **SkinTimeline** tracks a spot over weeks: **97 %** photo alignment, **5.6 %** median size error with a coin for scale, colour change measured to **~1 ΔE** under changing light | [`reports/timeline_eval_v8.json`](reports/timeline_eval_v8.json) |
| 🚫 | **Skin or something else:** the v3 gate lets **0.29 %** of 14,951 non-skin test photos through without a question and blocks **0.10 %** of 6,156 real skin photos | [`reports/v4/skin_gate_v3.json`](reports/v4/skin_gate_v3.json) |
| 🤷 | **Says when it cannot tell:** the built-in model names conditions on 23 % of Indian photos at 85 % right, the large pack on 51 % at 84 % right; otherwise it says the photo alone is not enough | [`scorecard_v4b0_india_val.json`](reports/v5/scorecard_v4b0_india_val.json), [`reports/v7/v7pack_app.json`](reports/v7/v7pack_app.json) |
| 📱 | **Large models on a mid-range phone:** the pack's three models look at the photo while the questions are answered; after 15 s of answering the result is there **15 s** after *Analyze* (30 s if analysed at once), with no late frames; red flags never wait for them. Too slow and too heavy (+1.5 GB) to be the default | [`reports/device/v7/`](reports/device/v7) |
| 🩺 | **Honest about skin cancer:** on biopsy-proven photos (DDI) the built-in model's cancer signal is weak (AUROC 0.61; chance on the darkest skin). The app never rules cancer out, and its rules can only raise the advice | [`reports/v5/ddi_v4b0.json`](reports/v5/ddi_v4b0.json) |
| ⚡ | **Result in about a second:** the safety-checked result (image model + rules + condition notes) appears ~1 s after *Analyze*; the fine-tuned Gemma's personalised explanation swaps in when it is written, with a pixel progress bar and an honest time-left estimate — the advice level can only go up | [`V21Tests.kt`](android/app/src/androidTest/java/com/skinnova/app/V21Tests.kt) |
| 📸 | **Capture coach + best-of-3:** the shutter turns green when light, focus and skin checks pass; each tap keeps the sharpest of 3 frames — under hand-shake blur top-1 **60.9 → 65.4 %**, top-3 back to clean-photo level | [`reports/capture_burst.json`](reports/capture_burst.json) |
| 💬 | **Ask SkinNova:** follow-up questions about a result, answered on the phone by the fine-tuned Gemma in English or Hindi, grounded in reviewed notes; danger signs always trigger a fixed "get care today" line; medicine names, doses and diagnoses are filtered out | [`reports/chat_probe_v2.json`](reports/chat_probe_v2.json) |
| 🌿 | **Home care & relief:** cited home remedies, food & lifestyle notes and common pharmacy options (EN + HI), tailored to age, pregnancy, allergies and health conditions — never self-treatment when a doctor should look first | [`assets/care/relief.json`](android/app/src/main/assets/care/relief.json) |
| 🗣️ | **Bhasha voice intake:** speak symptoms in Hindi or English; **94 %** of fields extracted correctly on held-out test transcripts, and a field is kept only if its quote is in what you said *and* about the right topic | [`reports/llm_litertlm_select_v2.json`](reports/llm_litertlm_select_v2.json) |

**Current accuracy, with its limits: [`docs/accuracy.md`](docs/accuracy.md)** (generated from the report files). Earlier milestones: [`reports/final_report.md`](reports/final_report.md). The language-model, voice and timeline rows above are from October 2026 and were not re-measured since; the photo accuracies in the 📷 row are from the final Indian test set, opened once on 2026-12-07; the other photo figures are from validation.

## What it does

1. **Capture** — guided photo with live quality checks (focus, light, skin coverage).
2. **Questions** — one card at a time, or answer by **voice** in Hindi/English; every voice-filled field is shown for confirmation.
3. **Analyze on-device** — the image model scores 35 conditions (summed into 11 categories for the rules) and deterministic safety rules set a triage
   floor: that result is on screen in about a second. When the photo points at one of the 10 named conditions the fine-tuned
   Gemma was trained on, it then writes (greedy decoding, as evaluated) ranked possible categories with reasons, uncertainty,
   what would help and self-care information, and replaces it in place; for anything else it stays quiet rather than guess,
   and the app's own analysis is the final answer at once ([`reports/v8/llm_scope.json`](reports/v8/llm_scope.json)).
   A one-time *Optimising for your phone* step after install/update builds the GPU cache up front.
4. **Result** — red-flag banner (if any) → triage card (LOW / MODERATE / HIGH / URGENT, icon + text; "Why this advice level"
   names the condition that set it) → possible conditions with likelihood, named among the 35 the photo models know (no
   longer a catch-all "Other") → an analysis of the photo (closest match, how sure, typical signs, how serious, spreads or
   not) → *About these possibilities*: precautions, how soon to see a doctor (today / days / 1–2 weeks / watch it) and
   same-day warning signs → *Early warning signs* when the photo cannot rule out something serious (skin cancer, purpura,
   a severe medicine reaction, leprosy): what to look for early, with a one-minute check that can only raise the level
   (moles: the NICE NG12 weighted 7-point checklist; nail lines and spots on palms and soles for darker skin; the glass
   test) → where to go. Read-aloud and Hindi toggle.
5. **Home care & relief** — home remedies, food & lifestyle notes and pharmacy options for the leading possibility,
   checked against your profile (age, pregnancy, allergies, conditions); read aloud in English or Hindi.
6. **Ask SkinNova** — ask follow-up questions ("Is it contagious?", "What should I avoid?") and get an on-device answer.
7. **Track & share** — save to an encrypted on-device history, re-photograph a spot with a ghost overlay, and export a
   **Doctor Visit Summary PDF** generated on the phone. A notification tells you when a result is ready.
8. **For a household or a clinic visit** — family profiles (each result keeps its own person), a one-page PDF to share or
   print, QR and SMS summaries, a then-and-now photo slider, "why this advice level", household plan, cream check,
   check-ins, care reminders, short lessons, a health-worker mode, and *Continue your check* after an interruption.
9. **Private by design** — optional profile and an app lock (PIN + fingerprint) that hides every screen; everything is
   encrypted with Android Keystore keys and never leaves the phone.

The **Skin Library** shows real example photos on different skin tones (SCIN and PAD-UFES-20, CC BY 4.0) with
signs, care and when to see a doctor for each condition.

<p align="center">
  <img src="docs/assets/panel_insights.png" alt="Insights" width="250">
  <img src="docs/assets/panel_library.png" alt="Library" width="250">
  <img src="docs/assets/panel_journey.png" alt="Journey" width="250">
</p>

## Architecture

```mermaid
flowchart LR
    P[📷 Photo] --> Q[Quality gate]
    Q --> CV[Skin classifier<br/>SkinNova Advanced or Compact · TFLite]
    V[🗣️ Voice] --> T[Gemma transcribe] --> X[Field extraction<br/>evidence + topic checks]
    A[📝 Answers] --> R
    X --> R
    CV --> R[Red-flag rules<br/>deterministic]
    R --> G[Gemma 4 E2B + LoRA<br/>LiteRT-LM on-device]
    G --> VAL[Validator · repair · fallback]
    VAL --> TR[Tier resolver<br/>can only raise urgency]
    TR --> RES[Result · Hindi · PDF]
    TL[📈 Timeline photos] --> M[Align · segment · coin scale] --> TR
```

- **Image model (default since 0.5.0): SkinNova Advanced** — two DINOv2-B models (35 and 48 classes, int8, 90 MB each, 448 px),
  bundled in the APK. India test top-3 79.9 % vs 70.1 % for SkinNova Compact (gain CI 6.6–12.8 points); on the vivo V2059
  p90 11.5 s per photo and 236 MB more memory, mostly finished while the questions are answered
  ([`docs/rules.md`](docs/rules.md), V8-PAIR, adopted 2026-12-20).
- **SkinNova Compact** — a small convolutional network at 384 px, temperature-calibrated, averaged over 4 views, exported to TFLite (16 MB,
  bundled), with a small head that points out four visible signs; under 1 s per photo, and the fallback whenever the pair
  cannot run. A separate MobileNetV3 gate decides skin / not skin.
- **SkinNova Max (optional)** — the pair plus a fine-tuned MedSigLIP (435 MB, int8), a download from Releases imported in the
  app and checked by SHA-256. The MedSigLIP file is shared under Google's Health AI Developer Foundations terms (notice and a
  copy of the terms come with it). Large models can add a cancer alert and never remove one, and any failure falls back to the
  built-in model. Max is not the default: too slow on the phone (p90 35 s, limit 14 s) and the lesion rule is missed by
  0.0003 AUROC ([`docs/rules.md`](docs/rules.md), V7-FINAL).
- **Language model** — Gemma 4 E2B, LoRA (r = 16) trained on Kaggle T4 with Unsloth on 3.8 k task records (analysis,
  disagreement, red flags, voice extraction, timeline narration, Hindi translation, injection resistance), merged and
  exported to a 3.9 GB `.litertlm` with litert-torch. On the phone it reasons over the image model's calibrated scores
  and the user's answers — identical results to sending the photo, **46 % faster** ([`reports/llm_litertlm_select_v2_noimage.json`](reports/llm_litertlm_select_v2_noimage.json)).
- **Safety** — rules, tier floors and validators are plain Kotlin with Python twins and shared JSON fixtures; the model
  can raise urgency but never lower it.
- Details: [`docs/architecture.md`](docs/architecture.md) · data contracts: [`docs/contracts.md`](docs/contracts.md).

## Engineering practices

- **Pre-registered decisions** — every model choice (CV v2, LoRA v2, the timeline segmentation) was decided by a rule
  written down *before* seeing the result, on validation data only (each adoption report in [`reports/`](reports) states its rule).
- **Frozen evaluation sets** and leakage control — perceptual-hash de-duplication before patient-grouped splits.
- **Parity at every conversion** — PyTorch ↔ TFLite ↔ Kotlin preprocessing, HF ↔ `.litertlm`, Python ↔ Kotlin timeline.
- **One source of truth** for prompts, condition cards and safety terms, shared by training and the app (tested).
- **Reproducible numbers** — each report carries the git commit, dataset revision and model hash.
- **Safety rules outrank accuracy** — in v6 and v7 more accurate photo models (two small students, the large pair and the
  large pack) were rejected as the default because they missed suspicious spots, failed the lesion or skin-tone rule, or
  were too slow on the phone.
- **Rules that said no are kept** — phone-photo recalibration, a conformal short list, symptom fusion and a smaller KV
  cache were all measured and *not* adopted by their pre-set rules ([`cv_calibration_phone.json`](reports/cv_calibration_phone.json),
  [`fusion.json`](reports/fusion.json), [`token_budget.json`](reports/token_budget.json)).

## Getting started

### Run it on a phone (no computer needed)
1. Download the APK from **[Releases](https://github.com/harsh11067/SkinNova/releases/latest)** on the phone and install it:
   `SkinNova-<version>-arm64-v8a.apk` for phones, `SkinNova-<version>-x86_64.apk` for the Android emulator on a PC.
2. Download the model `skinnova-e2b-v2.litertlm` (3.9 GB) from the public Hugging Face repo
   **[kumarharsh11067/skinnova-gemma4-e2b-litertlm](https://huggingface.co/kumarharsh11067/skinnova-gemma4-e2b-litertlm)**
   (direct link: https://huggingface.co/kumarharsh11067/skinnova-gemma4-e2b-litertlm/resolve/main/skinnova-e2b-v2.litertlm) — or Google's public stock [Gemma 4 E2B](https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm), which the app also accepts.
3. In SkinNova tap **Import model file** and pick it. The app verifies the SHA-256 and runs fully offline from then on.
4. The photo model (*Profile → Photo model*): **SkinNova Advanced (DINOv2)** is built in and the default (about 11 s per photo
   on a vivo V2059, 236 MB more memory); **SkinNova Compact** is built in too and fastest (under 1 s);
   **SkinNova Max (DINOv2 + MedSigLIP)** adds one 435 MB download (about 30 s per photo, about 1.5 GB more memory). Its card has a
   Download button (opens the browser) and an Import button (opens Downloads); the file is checked by SHA-256. Switch any time.

**Complete guide (phone, developer setup, where every file lives): [`docs/SETUP_GUIDE.md`](docs/SETUP_GUIDE.md).**

### Developers
```bash
git clone git@github.com:harsh11067/SkinNova.git && cd SkinNova
cp .env.example .env                     # HF_TOKEN, KAGGLE_*  (never commit .env)
uv venv .venv && uv pip install --python .venv -r ml/requirements.txt          # training · data · evaluation
uv venv .venv-export && uv pip install --python .venv-export -r ml/requirements-export.txt   # export · LiteRT-LM eval
.venv/bin/python -m pytest -q ml/tests   # 500+ tests: rules, validators, prompts, timeline, intake, voice, photo models
scripts/gate.sh                          # all JVM + Python tests (none skipped), offline APK without INTERNET, push scan
```
Setup guide: [`docs/SETUP_GUIDE.md`](docs/SETUP_GUIDE.md) · test plan: [`docs/test.md`](docs/test.md) · run log: [`PROGRESS.md`](PROGRESS.md).

## Repository

```
android/   Kotlin + Jetpack Compose app (flavors: offline / online), JVM + on-device tests
ml/        data pipeline · CV training · Gemma LoRA (Kaggle notebooks) · timeline · voice · evaluation
docs/      plan · architecture · contracts · test plan · decisions log
design/    design brief, tokens, HTML prototype
reports/   every metric in this project, written by a script
scripts/   device install / test / benchmark, model push, chained training pipelines
tests/     shared JSON fixtures used by both pytest and JUnit
```

## Roadmap

- **More Indian photos of the weak conditions** (with consent): the large models have reached their ceiling on today's data
  ([`docs/plan_v7.md`](docs/plan_v7.md)).
- **Explanation within 14 s**: the written explanation still takes about 80 s on a mid-range phone, most of it writing;
  a smaller KV cache and LiteRT-LM 0.20.1 were measured and did not help ([`docs/rules.md`](docs/rules.md)).
- Field study with voice recordings and two-phone airplane-mode runs.

## Responsible use & licences

SkinNova provides preliminary, educational information and clear advice on when to see a doctor; it is not a
medical device and not a substitute for a professional diagnosis.

- **Gemma 4** — [Gemma Terms of Use](https://ai.google.dev/gemma/terms) · **LiteRT / LiteRT-LM** — Apache-2.0
- **Data** — PAD-UFES-20 (CC BY 4.0), SCIN by Google Research & Stanford (CC BY 4.0), SkinDisNet (CC BY-NC 4.0),
  DermNet NZ images via a Kaggle mirror (non-commercial, educational), mgmitesh (CC BY 4.0), DermaCon-IN (CC BY-NC-SA 4.0),
  Fitzpatrick17k, SD-198 and ISIC (MILK10k) under their own terms, DDI (evaluation only), Imagenette (ImageNet
  subset, non-commercial research — skin-photo gate negatives only); details in
  [`reports/data_card.md`](reports/data_card.md). Because of the non-commercial sources, the trained models are for
  non-commercial, educational use.
- Condition notes summarised from AAD, NHS and DermNet (cited in the app).
