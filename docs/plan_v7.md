# Plan v7: more accuracy from here (2026-12-01, proposed)

## What the measurements say
- Five large models together reach 81.4 % top 3 on Indian validation photos; DINOv2-48 alone 79.8 %; the two on the phone 79.2 %. More models of the same kind add about 1 point: **the ceiling of the present data**.
- Of 151 remaining misses (four models), 64 are in conditions with under 100 Indian training photos. The largest groups: other fungal, tinea, contact dermatitis, eczema, benign growths, psoriasis, lichen planus, viral rashes, autoimmune.
- Where the labelling doctor was less certain (4 of 5 or lower, 32 photos) top 3 is far lower than for the certain ones: part of the rest is label noise, not the model.
- Public data will not close this: a 2026 atlas of digital dermatology finds skin types V-VI in 5.8 % of images; for South Asia it lists only DermaCon-IN (already used).

## Ways forward, in this order
1. **New Indian photos with consent.** The app can already export consented case bundles with the doctor's diagnosis. 50 to 100 photos of each weak condition from one clinic would do more than any model. Needs a clinic and ethics approval (docs/proof has the drafts).
2. **PASSION** (Sub-Saharan Africa, about 4,100 to 4,900 photos: eczema, fungal, scabies, impetigo on dark skin). Request open; train locally only.
3. **SkinDiseaseBD** (Bangladesh, Mendeley 9ggd3shdr7, CC BY-NC 4.0): 1,612 files but only about 250 distinct photos; use the originals only, after duplicate and source checks (LOSO).
4. **Self-supervised pre-training** of DINOv2-B on every skin photo we hold (train + unlabelled, about 54,000), then fine-tune. Expected gain unknown (+1 to +3 pts in similar work is an assumption, not a measurement); about 20 GPU hours, after 5 Dec.
5. **Fine-tuning MedSigLIP** (frozen features already add +1.3 pts, interval -0.4 to +3.0). About 15 to 25 GPU hours; licence conditions apply to anything derived from it.
6. **A cancer-safe small student** from the 35-class pair with extra weight on suspicious spots (rule first). Makes the fast built-in model better without the 400 MB.
7. **Several photos per check** (close-up, wider, other light) averaged: averaging two photos of one case gave only +0.5 pt earlier, so low priority.
Not planned: generated (synthetic) photos. Studies that gain from them mostly test on mixed real and synthetic photos.

## Before any claim
One look at `india_test` for the release candidate, DDI once, and a new fixed skin-tone rule written before the next candidate exists (the present one can be decided by a single photo).
