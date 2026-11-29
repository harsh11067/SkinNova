# Reader study protocol: DRAFT v0.2 (2026-11-30)

> **E3 design (no-dermatologist route) overrides where different:** readers = medical, pharmacy and frontline/nursing (8–10 each); 120 cases from `india_test` after its single run (PASSION, DDI only if their terms are accepted); reference = the dataset's dermatologist label + an action table approved by the faculty co-investigator (`ml/study/action_table.json`, currently an engineering DRAFT); tone × aid is a pre-specified secondary endpoint. Tool: `ml/study/` (reading page, counterbalancing, analysis; tested). The 20-case pilot uses `india_val` and is never pooled.
>
> **Size (simulated, two-way reader × case bootstrap; optimistic, because it has no reader-specific benefit from aid):** one group of 8 readers × 120 cases detects a 10-point gain with about 70 % power and a 5-point gain with about 14 %; 10 readers 83 % / 17 %; all 24 readers together about 100 % / 54 %. **A per-group claim needs a gain of about 15 points with 8 readers.** The under-referral check has far fewer cases (about 30 urgent) and will have a wide interval.
>
> **Limit:** the reference is one hospital network's label read from a photo set; it is not biopsy or an independent clinical diagnosis.

Prepared by the engineering team. **Needs a dermatologist, a biostatistician and the IEC before use.** Items in [brackets] are decisions for the partner. No partner, site or approval exists yet.

## Question
Does seeing SkinNova's result change how often frontline health workers and general doctors make the correct referral decision for a skin case shown as phone photos plus answers, and does it cause harm when SkinNova is wrong?

## Design
Multi-reader multi-case crossover. Each reader reads every case twice, unaided and aided, in two sessions at least [2] weeks apart. Half the readers start unaided. Case order is random per reader and session. Readers are not told the disease mix or SkinNova's accuracy.

## Cases
[150] cases from consented clinic photos, **never used to train or tune SkinNova**, one per patient. Stratified by group, tone (Fitzpatrick III, IV, V–VI) and urgency; urgent/suspicious cases enriched to at least [20 %]. Each case: 1–3 phone photos, the SkinNova questionnaire answers, age band, body site.

**Case mix must include wrong SkinNova answers at their natural rate.** Harm cannot be measured if the app is always right.

## Reference standard
Referral (urgent / soon / home care) and diagnosis from [2–3] dermatologists who examined the patient or read the full record, blind to SkinNova; biopsy where done; disagreement adjudicated. Report κ.

## Readers
[10] ASHA/ANM/CHO, [10] GP/MBBS, [5] dermatology residents. Not involved in building SkinNova or its data.

## What readers see
*Unaided:* photos + answers. *Aided:* the same, plus SkinNova's screen exactly as shipped, including rules, uncertainty and "can't tell". The app version is frozen before session 1.

## Endpoints
- **Primary:** correct referral decision, per reader group, aided vs unaided.
- **Safety (co-reported, never omitted):** under-referral of urgent cases.
- **Harm:** among cases where SkinNova is wrong, the share where the aided reader changes from correct to wrong.
- **Secondary:** correct group; correct diagnosis in top 3; confidence (1–5); time per case.

## Analysis
Mixed-effects logistic regression: aid, period, sequence as fixed effects; reader and case as crossed random effects; one model per reader group. 95 % CI for the aided–unaided difference. Two co-primary groups (health workers, GPs): Holm correction. Analysed by a person who did not build the model. Every reading is analysed; missing readings are reported. **The plan's success rule:** CI excludes 0 for health workers and for GPs, and no increase in under-referral of urgent cases. "No increase" needs a margin fixed in advance: [non-inferiority margin, for example 3 points; clinician and statistician to set]. Absence of a significant difference is not evidence of no harm.

## Size
Pilot: 20 cases × 4 readers. It estimates variance only; its readings are not pooled into the main study, and the final size is computed from it. 150 × 25 are placeholders.

## Conduct
Readers consent; readings are coded, not named. Reader performance is never reported to an employer. Not used for care of any patient. Registration: [CTRI if the IEC requires]. Results are published whatever they show.

## Open questions for the partner
1. Source and consent basis of the cases. 2. Referral definitions at the local PHC/CHC. 3. Languages readers need. 4. Safety margin. 5. Compensation. 6. Who holds the key linking codes to patients (proposed: hospital only, never the engineering team).

## Feasibility finding (2026-11-30, from labels and metadata only; no model output and no photo of india_test was read)
With action table v1, DermaCon-IN `india_test` has 415 patients: 103 home, 256 routine, 70 soon and **1 urgent** (india_val: 2). Fever, "unwell" and most blister facts are not on the record; about 18 more could become urgent if a clinician knew them. **The urgent under-referral safety endpoint cannot be measured on this dataset.** Options for the co-investigator: (a) add urgent cases from another licensed source with documented fever / blisters; (b) clinician-written vignettes attached to photos, marked as constructed and analysed separately; (c) drop the claim. A study with one urgent case must not report "no under-referral".
