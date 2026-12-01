# Accuracy, as measured

Written by `ml/eval/accuracy_doc.py` from the files in `reports/`. Unless stated, these are **validation** photos that were also used to choose models, so new photos will score somewhat lower; `india_test` is still unopened. SkinNova is not a diagnosis.

## Photo models (35 conditions): first guess / right one among three / right family

| Photos | Built-in model (16 MB) | Large pair (DINOv2-B + MONET, int8, about 400 MB, optional) |
|---|---|---|
| Indian clinic photos (DermaCon-IN, 763 photos, 411 patients) | 52.4 % / 69.3 % / 61.1 % | 59.8 % / 79.2 % / 66.6 % |
| Phone photos (SCIN) | 28.9 % / 57.5 % / 46.4 % | 40.5 % / 71.0 % / 52.9 % |
| Fitzpatrick17k | 55.3 % / 74.8 % / 62.8 % | 65.6 % / 83.7 % / 72.7 % |
| Mixed set | 71.7 % / 88.4 % / 81.6 % | 77.2 % / 92.8 % / 85.7 % |

Built-in model on DermaCon-IN's own 8 groups: first guess 71.4 %, among two 90.4 %.

## Status of the large pair

Judged by the project's rules (`reports/v6/big_ladder.json`): **not adopted as the default.** It passes accuracy, continuity and lesion separation; it fails the skin-tone rule (top-3 gap light minus dark 0.61 -> 0.91 points; one dark-skin photo is 0.57 points). It is available only as an optional add-on on the owner's phone, by the owner's decision (docs/rules.md, V6-BIG-own), and says so on screen.
With the safety guard it can add a cancer alert and never remove one: suspicious spots flagged 92.5 % -> 95.5 % of 1003 (none newly missed), harmless ones flagged 12.9 % -> 16.2 %.
It names conditions on 48.8 % of Indian photos and is right on 85.8 % of those (cross-fitted by patient); for the rest it says it cannot tell.

## Where it is weak

- **Skin cancer on biopsy-proven photos (DDI, Stanford; built-in model):** 72.5 % of 171 cancers flagged, but 57.7 % of benign ones too; AUROC 0.61. On the darkest skin it is no better than chance. **Never rely on the app to rule out cancer.**
- The same test for the large pair with the guard: 83.0 % of cancers flagged, 72.2 % of benign; AUROC 0.64; darkest skin AUROC 0.49.
- Leprosy, rare conditions and most `other_*` groups have few Indian training photos.
- Hindi and Kannada texts and the health content are not reviewed by a doctor or native reader.

## Skin or not skin

Gate v3 on its test photos: non-skin let through without a question 0.29 % of 14951, real skin blocked 0.10 % of 6156.

## On a real phone (vivo V2059, Helio G95, 8 GB, Android 13)

- Photo to photo result with the large pair: median 13.0 s, p90 13.1 s over 24 runs; highest memory 863 MB.
- The pair works while the questions are answered: after 15 s of answering the result appears 0.1 s after Analyze; an impatient user waits 12.6 s.
- Smoothness: late frames 0.4 % idle, 0.0 % while both models run.
- Same answers as the PC on 20 sample photos: first guess 20/20; largest probability difference 0.049 (the project's limit for a default model is 0.02, so this check is **not** passed).
- 200 Indian validation photos run on the phone itself: first guess 60.0 % (PC 60.0 %), among three 80.5 % (PC 80.0 %); same first guess on 96.5 %; cancer alerts that differ: 0.

## Not used in the app

- 48-condition DINOv2 (teacher only): Indian top 3 79.8 % in the same 35 conditions. Three teachers with MedSigLIP: 81.1 %.
- 48-condition small student: Indian top 3 75.8 %, rejected because it flags fewer suspicious spots (90.4 % against 92.5 %).
- MedSigLIP: numbers only; nothing derived from it is published (Health AI Developer Foundations terms).
