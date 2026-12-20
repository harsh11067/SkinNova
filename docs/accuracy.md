# Accuracy, as measured

Written by `ml/eval/accuracy_doc.py` from the files in `reports/`. The **final exam** is on `india_test`, photos kept out of every choice and scored once (2026-12-07). Everything else is on **validation** photos that were also used to choose models, so new photos score somewhat lower. SkinNova is not a diagnosis.

## Default photo model since 0.5.0: SkinNova Advanced (two DINOv2-B models, int8, bundled)

Adopted by the project's pre-registered rule V8-PAIR (`reports/v8/v8pair_ladder.json`: every item passed, nothing unmeasured). Indian test photos, scored once (766 photos, 415 patients):

| 35 conditions (95 % CI) | SkinNova Compact | SkinNova Advanced (DINOv2 pair) |
|---|---|---|
| First guess | 49.0 % (44.8–53.4) | 60.8 % (56.5–64.8) |
| Right one among three | 70.1 % (66.1–74.3) | 79.9 % (76.1–83.2) |
| Right family | 58.5 % (54.3–62.5) | 69.2 % (65.2–73.1) |
| Among three on Fitzpatrick III / IV / V–VI | 75.8 % / 67.9 % / 68.9 % | 84.7 % / 79.1 % / 76.7 % |

Gain among three: 9.8 points (CI 6.6 to 12.8). On the vivo V2059: photo to result median 11.2 s, p90 11.5 s over 24 runs (limit 14 s), 236 MB above the app before it (limit 1,229 MB); after 15 s of answering questions the result appears 0.2 s after Analyze. Same first guess as the PC on 20/20 photos (largest probability difference 0.040). The sections below are the earlier V7 round: "Built-in model" there is SkinNova Compact and "Large pack" is SkinNova Max.

## Final exam: Indian test photos (DermaCon-IN, 766 photos, 415 patients, run once)

| 35 conditions (95 % CI) | Built-in model (16 MB) | Large pack (optional) |
|---|---|---|
| First guess | 49.0 % (44.8–53.4) | 61.2 % (56.8–65.5) |
| Right one among three | 70.1 % (66.1–74.3) | 80.5 % (76.9–83.8) |
| Right family | 58.5 % (54.3–62.5) | 69.2 % (64.9–73.1) |
| Among three on Fitzpatrick III / IV / V–VI | 75.8 % / 67.9 % / 68.9 % | 85.8 % / 80.2 % / 76.2 % |

The goal set before the exam, large pack right among three in at least 82.0 %, was **not met**: 80.5 % (validation had shown 82.3 %). The pack is 10.4 points ahead of the built-in model (CI 7.1 to 13.5). The set holds only 4 cancers, so it says nothing about cancer alerts.

## Photo models (35 conditions) on validation: first guess / right one among three / right family

| Photos | Built-in model (16 MB) | Large pack (DINOv2-B 35 + DINOv2-B 48 + MedSigLIP, int8, 616 MB, optional) |
|---|---|---|
| Indian clinic photos (DermaCon-IN, 763 photos) | 52.4 % / 69.3 % / 61.1 % | 60.8 % / 82.3 % / 68.9 % |
| Fitzpatrick17k | 55.3 % / 74.8 % / 62.8 % | 60.5 % / 81.3 % / 68.1 % |
| Mixed set | 77.9 % / 93.3 % / 86.7 % | 80.0 % / 94.6 % / 89.2 % |

Built-in model on DermaCon-IN's own 8 groups: first guess 71.4 %, among two 90.4 %.

## Status of the large pack

Judged by the project's rules (`reports/v7/v7pack_ladder.json`): **not adopted as the default.** It passes accuracy, skin tone (top-3 gap light minus dark 0.61 -> -0.17 points) and continuity. It narrowly fails the lesion rule (cancer AUROC never below the built-in model's): 0.9428 against 0.9431 on the 1882 mixed-set lesions without a skin type, and it misses the phone limits (below). It is an optional download that each user can import and switch on or off in the app; the built-in model stays the default (owner's decision, docs/rules.md V7-PACK-PUBLIC).
With the safety guard it can add a cancer alert and never remove one: suspicious spots flagged 91.8 % -> 94.3 % of 756 (none newly missed; without the guard 15 would be), harmless ones flagged 15.3 % -> 18.9 %. Biopsied lesions (ISIC): AUROC 0.81 -> 0.87.
It names conditions on 51.1 % of Indian photos and is right on 84.4 % of those (cross-fitted by patient); for the rest it says it cannot tell.

## Where it is weak

- **Skin cancer on biopsy-proven photos (DDI, Stanford; built-in model):** 72.5 % of 171 cancers flagged, but 57.7 % of benign ones too; AUROC 0.61. On the darkest skin it is no better than chance. **Never rely on the app to rule out cancer.** The large pack was not measured on DDI.
- Leprosy, rare conditions and most `other_*` groups have few Indian training photos.
- Hindi and Kannada texts and the health content are not reviewed by a doctor or native reader.

## Skin or not skin

Gate v3 on its test photos: non-skin let through without a question 0.29 % of 14951, real skin blocked 0.10 % of 6156.

## On a real phone (vivo V2059, Helio G95, 8 GB, Android 13)

- Photo to result with the large pack: median 31.6 s, p90 34.7 s over 24 runs (limit for a default model: 14 s); highest memory 3914 MB, 1466 MB above the app before it.
- The pack works while the questions are answered: after 15 s of answering the result appears 15.3 s after Analyze; analysed at once it takes 29.8 s. Red flags never wait for it.
- With the language model loaded and 1381 MB free, the language model gives way first and the pack still answers (31.4 s).
- Smoothness: late frames 0.2 % idle, 0.0 % while the models run.
- Same answers as the PC on 20 sample photos: first guess 20/20; largest probability difference 0.045 (the project's limit for a default model is 0.02, so this check is **not** passed).

## Not used in the app

- 48-condition DINOv2 (teacher only): Indian top 3 79.8 % in the same 35 conditions. Three teachers with MedSigLIP: 81.1 %.
- 48-condition small student: Indian top 3 75.8 %, rejected because it flags fewer suspicious spots (90.4 % against 92.5 %).
- MedSigLIP: the fine-tuned file is published only inside the optional large pack, under the Health AI Developer Foundations terms (the notice, a copy of the terms and the use restrictions come with it).
