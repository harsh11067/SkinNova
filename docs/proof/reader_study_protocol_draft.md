# Reader study protocol: DRAFT v0.1 (2026-11-30)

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
