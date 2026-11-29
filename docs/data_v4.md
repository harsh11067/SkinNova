# SkinNova v4: data, taxonomy and the accuracy plan

Base: repo `0db1841` (v0.3.0). Numbers from `reports/` unless marked **est.** or ⚠️ (verify).

---

## 0. What v2.1 proved

The v2.1 experiments failed in an informative way:

| Experiment | Result | What it means |
|---|---|---|
| Symptom fusion (2,686 real SCIN answer sets) | top-1 +0.7, top-3 +2.6, NLL −0.03 → not adopted | The answers aren't the bottleneck. On phone photos, per-class recall is eczema 0.34, contact dermatitis 0.09, tinea 0.15, psoriasis 0.14. When the image evidence is this weak, symptoms can't rescue it. |
| Conformal short list | needs 6.7 of 10 classes for 90 % coverage → not adopted | The model barely separates classes on phone photos. A "short list" of 7 is no list. |
| Phone calibration | ECE 0.23 → 0.09 (good), but no bucket reaches 80 % accuracy → not adopted | Confidence can be made honest, but not useful, because the underlying ranking is weak. |
| SCIN-holdout composition | 169 / 307 photos are "other" | Most of what people actually photograph falls outside the 10-class taxonomy. |

**Conclusion.** The ceiling is the image model × the taxonomy × the training data mix. Of the 21.7 k train images, ~77 % (mgmitesh + pacificrm, 16.6 k) are clinical/dermoscopic web or atlas photos, mostly lighter skin. Only ~5.1 k are phone photos: SCIN 2.9 k (US), PAD-UFES-20 1.6 k (Brazil, mostly lesions), SkinDisNet 0.6 k. None are Indian (`reports/data_card.md`). Better questions, calibration or a bigger LLM can't fix that. Better data, a taxonomy that matches real cases, and a stronger teacher can.

---

## 1. Data sources to add (licence decides the product path)

| Dataset | What | Why it matters for SkinNova | Licence / access | Use |
|---|---|---|---|---|
| **DermaCon-IN** (NeurIPS 2025 D&B) | 5,450 images, 2,993 patients, South-Indian outpatient clinics, smartphone + camera, 245 diagnoses under 8 etiologic classes / 19 subclasses, Fitzpatrick + Monk tone, body part, lesion descriptors, diagnostic certainty | **The single most relevant dataset that exists for this app**: Indian skin, Indian disease mix (fungal + eczema dominate), phone photos, dermatologist labels | CC BY-NC-SA 4.0 shown on the paper ⚠️; download route / data agreement not confirmed: email the authors (IIT Hyderabad) | train + **India test set** (patient split) |
| **PASSION** (MICCAI 2024) | ~4.1–4.9 k images, sub-Saharan Africa, children, Fitzpatrick IV–VI, phone/teledermatology conditions; eczema, fungal, scabies, impetigo | Dark skin + the same infectious/eczema cluster SkinNova fails on | "PASSION data public license" (custom terms, read before use) ⚠️ | train + per-tone eval |
| **SCIN full, soft labels** | already used, but only consensus label weight ≥ 0.5 | Use `weighted_skin_condition_label` as **soft targets** (dermatologist differentials) instead of dropping ambiguous cases; more cases, honest ambiguity | CC BY 4.0 | train/val |
| **Fitzpatrick17k** | 16.6 k clinical atlas images, 114 conditions, Fitzpatrick labels | Many conditions missing today (urticaria, lichen planus, pityriasis rosea, etc.), tone labels | CC BY-NC-SA 3.0 ⚠️, some URLs dead | train (long tail) + per-tone eval |
| **DDI** (Stanford) | diverse skin tones, biopsy-proven | Lesion-class tone fairness test | access request | eval only |
| **Derm1M** | 412 k–1 M image–text pairs, ontology | Teacher pre-training / retrieval index source | CC BY-NC 4.0, research only | teacher only |
| **DermLIP / PanDerm weights** | dermatology foundation models (PanDerm: 2 M images, Nature Medicine 2025) | Strong teacher for distillation into the phone model | check each weight's licence ⚠️ | teacher only (PC/Kaggle) |
| **SkinNova Field Set** (new, ours) | consented phone photos from partner clinics/camps in Karnataka, labelled by ≥ 2 dermatologists | The only set that measures *this* app on *its* users | ours (consent + IEC approval) | **final test only**, never train in v4 |

### Licence decision you must make first (D-0)
Most derm data is **non-commercial** (DermNet via pacificrm, SkinDisNet, SkinDiseaseBD, HAM10000, Fitzpatrick17k, Derm1M, likely DermaCon-IN). A model trained on it can't be sold or used in a paid product.
- **Path A, public-good / research / NGO (recommended now):** free app, no ads, no paid tier; all datasets allowed (attribution + share-alike where required). Fits a student team, hackathons, and partnering with govt/NGO programmes.
- **Path B, commercial later:** retrain on commercial-OK data only (SCIN CC BY, PAD-UFES-20 CC BY, your own Field Set, licensed data). Keep a `licence` column per image from day 1 so a Path-B model is one filter + one retrain away.

---

## 2. Taxonomy v3: hierarchical, matched to what people photograph

Flat 10 classes + "other" sink → **3 levels**: 8 groups (etiology, aligned with DermaCon-IN's Rook-style top level) → ~30 conditions → "not in list".

| Group | Conditions (v3 leaf set, candidates) |
|---|---|
| Fungal | tinea corporis/cruris, tinea (steroid-modified / incognito)\*, pityriasis versicolor, candidal intertrigo, onychomycosis (nails) |
| Bacterial | impetigo, folliculitis/boils, cellulitis\*\* |
| Viral | herpes zoster (shingles)\*\*, varicella (chickenpox), warts, molluscum contagiosum, hand-foot-mouth\*\* |
| Parasitic / bites | scabies, insect-bite reaction, pediculosis (head lice, if data) |
| Eczema / dermatitis | atopic eczema, contact dermatitis, seborrheic dermatitis (dropped today: 69 imgs; DermaCon-IN/SCIN should lift it), diaper dermatitis, miliaria (heat rash) |
| Papulosquamous | psoriasis, lichen planus, pityriasis rosea |
| Pigmentary | vitiligo, melasma, post-inflammatory hyperpigmentation |
| Reactive | urticaria (hives)\*\*, drug eruption\*\* |
| Appendages | acne, rosacea, alopecia areata (hair) |
| Growths | benign lesion (mole, seborrheic keratosis), keloid, **suspicious lesion** (always ≥ HIGH) |

\* data-dependent (exists as a label in Indian clinic data; verify counts). \*\* urgent-capable conditions, coupled with deterministic red-flag rules (`plan_v4.md` §B2), never image-only.

Rules for the leaf set (pre-registered in `build_label_map_v3.py`):
- A leaf ships only with **≥ 300 distinct images including ≥ 60 phone photos** after dedupe; else it folds into its group as "other {group}".
- Output = leaf probabilities; group probability = sum of its leaves. The UI shows the **group** when no leaf passes the confidence bar ("Looks like a fungal infection; type unclear") and the leaf when one does. This turns "uncertain" into a useful, correct answer.
- "Not in list" is **not** trained from non-skin objects any more (the skin gate handles those). It is real skin conditions outside the leaf set, plus an energy-score open-set check.

New metric to report: **coverage**, the share of real cases (India test + Field Set) whose true diagnosis is inside the leaf set. Today's 10-class set covers ~45 % of SCIN-holdout (138/307 non-other). Target ≥ 75 % on the India test.

---

## 3. Training recipe v4 (image model), each step with its own gate

| Step | Change | Why | Gate (pre-register) |
|---|---|---|---|
| T1 | Data mix v4 (DermaCon-IN, PASSION, SCIN soft labels, Fitzpatrick17k) + **domain-balanced sampling** (phone photos ≥ 40 % of each batch) | the model sees mostly atlas photos today | India-val top-3 ↑ vs v2 model on the same leaf mapping |
| T2 | **Soft-label loss** for SCIN weighted differentials and DermaCon-IN certainty | ambiguity becomes signal, not dropped data | val NLL ↓, top-3 not lower |
| T3 | **Hierarchical loss** (leaf CE + group CE, weight 0.3) | group answers must be reliable even when leaves aren't | group top-1 on India-val ≥ 85 % (target), leaf top-3 not lower |
| T4 | **Teacher**: fine-tune a dermatology foundation model (DermLIP-PanDerm-B or PanDerm-B; DINOv2-B as a non-derm control) on Kaggle | foundation models hold far more skin knowledge than ImageNet-B0 | teacher India-val top-3 ≥ student-v2 + 8 pts (else the teacher isn't worth distilling) |
| T5 | **Distil** teacher → phone student (EfficientNet-B0 and -B2; MobileNetV4-M as a candidate), KD on all labelled + **unlabelled phone photos** (T = 2, α = 0.7) | brings teacher quality into ≤ 40 MB | student India-val top-3 ≥ teacher − 4 pts; B2 phone latency ≤ 1.5 s 4-view TTA |
| T6 | **Label cleaning**: cleanlab on teacher out-of-fold probabilities → top 500 suspected mislabels reviewed (dermatologist partner or Harsh + atlas) | labels come from folder names | ≥ 30 % of flagged reviewed images confirmed wrong → relabel/drop; retrain |
| T7 | **Lesion crop**: user taps the spot → multi-scale crops (1×, 2×, 3× zoom) averaged with full-frame TTA | phone photos are wide; the lesion is small | simulated on DermaCon-IN body-part shots: top-3 ↑ ≥ 2 pts; field check |
| T8 | **Tone robustness**: Fitzpatrick/Monk-stratified sampling + per-tone reporting | brown skin is the target user | per-tone top-3 gap (I–III vs IV–VI) ≤ 5 pts on India + PASSION test, reported always |
| T9 | Open-set "not in list": energy score threshold on val | replaces the garbage "other" class | AUROC known-vs-unknown ≥ 0.80 on held-out conditions |

Expected (est., to be replaced by measurements): the large jumps come from T1 + T4/T5 (domain + teacher), moderate ones from T2/T3/T7, and T6/T8 protect against silent failure. Don't promise a number before the India test exists. Promise the measurement.

---

## 4. Evaluation sets v4 (frozen before any v4 training)
| Set | Built from | Purpose |
|---|---|---|
| `india_val` / `india_test` | DermaCon-IN, patient-level 15/15 split | headline metric (replaces SCIN-val as the main phone-photo number) |
| `passion_test` | PASSION patient split | dark-skin generalisation |
| `scin_holdout` | existing | continuity with v0.3 numbers |
| `external_bd` | SkinDiseaseBD (existing external) | continuity |
| `field_v1` | SkinNova Field Set (≥ 300 patients, 2 dermatologists, adjudicated) | the real-world number; run once per release candidate |
Every report carries: leaf top-1/top-3, group top-1, coverage, suspicious recall, under-triage, per-tone, per-source, NLL/ECE.
