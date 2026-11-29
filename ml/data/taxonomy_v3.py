"""Label map v3 (data_v4.md §2): group → leaf, one ordered rule table applied to the *name* of a label from any source.

`leaf_of(name)` → leaf key, EXCLUDE (ambiguous / not a skin diagnosis) or None (no rule: caller must treat as unmapped).
Rules are case-insensitive regexes on the label text with separators normalised to spaces; FIRST match wins, so specific
rules stand above general ones. Leaves with too few images fold into `other_<group>` in make_splits_v4 (rule D-leaf).
"""
from __future__ import annotations

import re

EXCLUDE = "EXCLUDE"
# group → candidate leaves (data_v4.md §2; normal_skin and other_skin added, see decisions 2026-11-29)
GROUPS: dict[str, list[str]] = {
    "fungal": ["tinea", "tinea_incognito", "pityriasis_versicolor", "candidiasis", "onychomycosis"],
    "bacterial": ["impetigo", "folliculitis_boils", "cellulitis", "leprosy"],
    "viral": ["herpes_zoster", "herpes_simplex", "varicella", "warts", "molluscum", "hand_foot_mouth", "viral_exanthem", "mpox"],
    "parasitic": ["scabies", "insect_bite", "pediculosis", "larva_migrans"],
    "eczema": ["eczema_atopic", "contact_dermatitis", "seborrheic_dermatitis", "diaper_dermatitis", "miliaria",
               "lichen_simplex_prurigo", "photodermatitis", "stasis_dermatitis"],
    "papulosquamous": ["psoriasis", "lichen_planus", "pityriasis_rosea", "pityriasis_rubra_pilaris"],
    "pigmentary": ["vitiligo", "melasma", "post_inflammatory", "acanthosis_nigricans"],
    "reactive": ["urticaria", "drug_eruption", "erythema_multiforme", "vasculitis_purpura", "neutrophilic"],
    "autoimmune": ["lupus", "bullous", "granulomatous", "lichen_sclerosus", "scleroderma"],
    "appendages": ["acne", "rosacea", "alopecia", "hidradenitis", "nail_disorder"],
    "keratinisation": ["keratosis_xerosis", "keratoderma"],
    "growths": ["benign_lesion", "keloid", "suspicious_lesion"],
    "normal": ["normal_skin"],
    "other": ["other_skin"],          # real skin conditions outside the list ("not in list")
}
GROUP_OF = {leaf: g for g, ls in GROUPS.items() for leaf in ls}
ALWAYS_SHIP = {"suspicious_lesion"}
# v4 leaf → old 10-class taxonomy (CV-cmp in decisions.md). Everything else is the old "other".
OLD = {"tinea": "tinea", "tinea_incognito": "tinea", "onychomycosis": "tinea", "scabies": "scabies", "acne": "acne", "psoriasis": "psoriasis",
       "vitiligo": "vitiligo", "eczema_atopic": "eczema_atopic", "contact_dermatitis": "contact_dermatitis",
       "benign_lesion": "benign_lesion", "keloid": "benign_lesion", "suspicious_lesion": "suspicious_lesion"}
NO_OLD = {"seborrheic_dermatitis"}    # was dropped from the old taxonomy: no valid old answer → out of CV-cmp
# Conditions never trained on: the open-set test (CV5). Matched before every other rule.
HELD_OUT = [r"dermatomyositis", r"tungiasis", r"^myiasis", r"porphyria", r"ehlers", r"behcet", r"calcinosis", r"xanthoma(?!.*juvenile)",
            r"tuberous sclerosis", r"juvenile xanthogranuloma", r"incontinentia pigmenti", r"acrodermatitis enteropathica", r"xeroderma pigmentosum",
            r"aplasia cutis", r"langerhans", r"mucinosis", r"scleromyxedema", r"chromoblastomycosis", r"lupus vulgaris", r"pellagra"]

RULES: list[tuple[str, str]] = [
    (r"hypertrophic scar|^keloid$|^keloids", "keloid"),
    (r"keloid milium", "other_skin"),
    (r"lichenified (eczema|eczematous)", "eczema_atopic"),
    # --- wider coverage (rule V5-wide, 2026-11-30): named conditions that were buried in "other"
    (r"lepro|hansen", "leprosy"), (r"monkeypox|\bmpox", "mpox"), (r"larva migrans|nematode infection|creeping eruption", "larva_migrans"), (r"rubra pilaris", "pityriasis_rubra_pilaris"),
    (r"acanthosis nigricans", "acanthosis_nigricans"), (r"neutrophilic dermatos|pyoderma gangren|sweet'?s? s", "neutrophilic"), (r"lichen scleros", "lichen_sclerosus"), (r"scleroderma|morphea|morphoea", "scleroderma"),
    (r"paronychia|onycholysis|nail dystroph|onychogryph|onychoschiz|trachyonych|beau'?s line|koilonych|median nail|half and half nail", "nail_disorder"),
    # --- not a diagnosis / ambiguous
    (r"no definite|^na$|remove from labeling|inflicted|neurotic excor|factitial|foreign body|abrasion|scrape|wound|superficial .*injur|\bburn|frostbite"
     r"|hematoma|blood blister|traumatic|koebner|dermatitis,? nos|acute dermatitis|chronic dermatitis|acute and chronic dermatitis|resolving dermatitis"
     r"|infected eczema|infected nodule|\bscar|striae|geographic|glossitis|phimosis|haemorrhoid|varicose|dehiscence|injection site|snake|animal bite"
     r"|skin infection|infection of skin|localised skin|localized skin infection|itchy skin|inflammatory dermatosis|skin lesion in drug|o/?e |on examination"
     r"|impetiginiz|id reaction|eczemated tinea|tinea infected|infected tinea|acne scar|pitted|blister|^keratosis$|rosai|acne keloid|acne urticata|actinic comedo|lichen planus drug|drug lichenoid|psoriasis cellulitis|flushing|fissure|superficial hemorrh"
     r"|eczema.*secondary infection|with secondary|minocycline|fordyce|melanoma mimic|tinea laboratory|atypical nevi|ulcer(?!.*varic)|skin cancer$", EXCLUDE),
    # --- fungal
    (r"steroid modified tinea|tinea incognito|steroid.*tinea", "tinea_incognito"),
    (r"versicolor|pityrosporum", "pityriasis_versicolor"),
    (r"onychomyc|nail fungus", "onychomycosis"),
    (r"candid|intertrigo|perleche|erosio interdig|moniali", "candidiasis"),
    (r"\btinea|ringworm|tincorp|tinped|kerion|majocchi(?! purpura)|white piedra|fungal derm", "tinea"),
    # --- parasitic
    (r"scabies|sarcoptes", "scabies"),
    (r"pedicul|\blice\b|\blouse\b", "pediculosis"),
    (r"insect|papular urticaria|pruritic urticarial papules$|bite|biting|paederus|flea|fire ants|wasp|chigger|caterpillar|jelly|nematocyst|duck itch|sting", "insect_bite"),
    (r"larva|nematode|myiasis|demodic|lyme|erythema migrans", "other_skin"),
    # --- viral
    (r"zoster|shingles", "herpes_zoster"),
    (r"chicken ?pox|varicella", "varicella"),
    (r"herpes gestationis", "bullous"),
    (r"herpes|eczema herpeticum", "herpes_simplex"),
    (r"hand,? foot|hfmd", "hand_foot_mouth"),
    (r"mollusc", "molluscum"),
    (r"viral exanth|morbilliform|measles|unilateral laterothoracic|papular acrodermatitis of childhood|viral infection", "viral_exanthem"),
    (r"monkeypox|mpox|cowpox", "other_skin"),
    (r"keratosis pilaris", "keratosis_xerosis"),
    (r"\bwarts?\b|verruca|condyloma|epidermodysplasia verruc", "warts"),
    # --- growths (before inflammatory so 'lichenoid keratosis', 'seborrheic keratosis' are right)
    (r"lentigo maligna|melanoma|basal ?cell|\bbcc\b|squamous|\bscc\b|scc/|sq cell|keratoacanthoma|kaposi|ctcl|t cell lymph|b cell lymph|mycosis fungoides|bowen"
     r"|actinic cheilitis|actinic ?kerato|solar kerat|\back\b|akiec|arsenical|metasta|paget|sarcoma|dermatofibrosarcoma|primary cutaneous lymph|lymphomatoid"
     r"|leukemia cutis|atypical nevus|merkel|atypical fibroxanthoma|intraepidermal|malignan|^mel$", "suspicious_lesion"),
    (r"keloid(?! milium)|hypertrophic scar", "keloid"),
    (r"seborrh?e?ic[ _]?kerat|seborrh keratos|\bsk/isk|\bsebks|\bsks\b|stucco|papulosa nigra|na?ev|mongolian|lentigo|moles?\b|dermato ?fibroma|(?<!acne )cyst(?!ic)|lipoma|skin tag"
     r"|acrochordon|sebaceous hyperpl|syringoma|hydrocystoma|cherry angioma|angioma|angiokerat|hemangioma|pyogenic gran|granuloma pyogenic|venous lake|vascular lesion"
     r"|port wine|fibroma|cylindroma|leiomyo|neurofibroma|trichoepith|pilomatric|spiradenoma|\bmilia(?!ria)|chondrodermatitis|porokerat|lymphangioma|collagenoma"
     r"|fibrokerat|calcifying epith|pseudolymph|pseudo lymph|mastocytoma|benign keratosis|benign tumou?r|steatocyst|adnexal neoplasm|comedonicus|^nev$|^sek$"
     r"|knuckle|clavus|\bcorns?\b|melanotic macule", "benign_lesion"),
    # --- bacterial
    (r"impetigo|pyoderma(?! gang)|ecthyma(?! gang)", "impetigo"),
    (r"pseudofollic|folliculitis|furunc|abscess|boil|perifollic|carbunc|ingrown", "folliculitis_boils"),
    (r"cellulitis|erysipelas|fasciitis", "cellulitis"),
    (r"paronychia|erythrasma|hansen|lepro|syphilis|mycobact|tubercul|anthrax|pseudomonas|scalded|leishman|mycetoma|maduromyc|deep fungal|sporotrich|blastomyc|coccidio|actinomyc"
     r"|toe web", "other_skin"),
    # --- appendages
    (r"rosacea|rhinophyma|perioral|steroid ?perioral|steroid induced facies|topical steroid damaged", "rosacea"),
    (r"hidraden", "hidradenitis"),
    (r"alopecia|ophiasis|androgenic|traction|planopilaris|frontal fibrosing", "alopecia"),
    (r"\bacne|comedo|acneiform", "acne"),
    # --- pigmentary
    (r"vitiligo", "vitiligo"),
    (r"melasma|facial hypermelan|seborrheic melanosis", "melasma"),
    (r"post ?inflammatory|hyperpigment|pityriasis alba|lichen planus pigmentosus|hypopigment", "post_inflammatory"),
    (r"drug induced (abnormal )?pigment|ochronosis|idiopathic guttate|dyschromicum|acropigment|leukoderma|acanthosis nigricans|reticulate|papillomatosis", "other_skin"),
    # --- reactive
    (r"urticaria pigmentosa|urticarial vasc", "other_skin"),
    (r"urticaria|hives|angioedema|urticarial papules and plaques", "urticaria"),
    (r"erythema multi|stevens|epidermal necrolysis", "erythema_multiforme"),
    (r"fixed (drug|erupt)|drug ?erupt|drug rash|\bdrug|exanthematous pust", "drug_eruption"),
    (r"vasculit|purpur|petech|ecchymos|schamberg|schonlein|polyarteritis|livedo|livido|atrophie? blanche", "vasculitis_purpura"),
    # --- papulosquamous
    (r"psoria", "psoriasis"),
    (r"lichen sclero|amyloid|lichen striat|lichen spin|lichenoid myx|myxedem|lichen nitid", "other_skin"),
    (r"lichen simplex|neurodermatitis|prurigo", "lichen_simplex_prurigo"),
    (r"lichen ?planus|lichenoid|\blp\b|\blichen\b", "lichen_planus"),
    (r"pityriasis rosea", "pityriasis_rosea"),
    # --- eczema
    (r"diaper", "diaper_dermatitis"),
    (r"miliaria|heat rash|sweat dermatitis", "miliaria"),
    (r"seborrheic derm|seb ?derm", "seborrheic_dermatitis"),
    (r"stasis", "stasis_dermatitis"),
    (r"contact derm|allergic contact|irritant|rhus|textile|kumkum|cd contact", "contact_dermatitis"),
    (r"photo|polymorphous light|actinic derm|actinic retic|sun damaged|sunburn|berloque|phototoxic|chronic actinic|light erup|sun sunlight", "photodermatitis"),
    (r"hypersensitivity", EXCLUDE),
    (r"eczema|atopic|dyshidro|pompholyx|lichenified|scrotal dermatitis|eczematous", "eczema_atopic"),
    # --- autoimmune / granulomatous
    (r"lupus|\bsle\b|\bdle\b|plaque le|palmoplantar le", "lupus"),
    (r"pemphig|bullous|herpetiformis|epidermolysis|iga|hailey|bullae|bulpem|bullosis", "bullous"),
    (r"sarcoid|granuloma annulare|necrobiosis|granuloma", "granulomatous"),
    # --- keratinisation
    (r"keratoderma|keratolysis|palmoplantar kerat", "keratoderma"),
    (r"ichthy|xerosis|xeroderm|keratosis pil|phrynoderma|hyperkerat|darier", "keratosis_xerosis"),
    # --- normal
    (r"normal skin|^normal$|healthy", "normal_skin"),
]
# explicit folder tables for sources whose file names carry no diagnosis (slug rules are tried first for DermNet-style names)
FOLDERS = {
    "pacificrm": {"Acne": "acne", "Actinic_Keratosis": "suspicious_lesion", "Eczema": "eczema_atopic", "Psoriasis": "psoriasis", "SkinCancer": "suspicious_lesion",
                  "Tinea": "tinea", "Vitiligo": "vitiligo", "Seborrh_Keratoses": "benign_lesion", "Moles": "benign_lesion", "Benign_tumors": EXCLUDE,
                  "Bullous": "bullous", "DrugEruption": "drug_eruption", "Lichen": "lichen_planus", "Lupus": "lupus", "Rosacea": "rosacea",
                  "Sun_Sunlight_Damage": "photodermatitis", "Vasculitis": "vasculitis_purpura", "Warts": "warts", "Candidiasis": "candidiasis",
                  "Unknown_Normal": EXCLUDE, "Infestations_Bites": EXCLUDE, "Vascular_Tumors": "benign_lesion"},
    "mgmitesh": {"Acne": "acne", "Actinic Keratosis": "suspicious_lesion", "Basal Cell Carcinoma": "suspicious_lesion", "Chickenpox": "varicella",
                 "Dermato Fibroma": "benign_lesion", "Melanoma": "suspicious_lesion", "Nail Fungus": "onychomycosis", "Nevus": "benign_lesion",
                 "Normal Skin": "normal_skin", "Pigmented Benign Keratosis": "benign_lesion", "Ringworm": "tinea", "Seborrheic Keratosis": "benign_lesion",
                 "Squamous Cell Carcinoma": "suspicious_lesion", "Vascular Lesion": "benign_lesion", "Dyshidrotic Eczema": EXCLUDE},
}

_H = [re.compile(p, re.I) for p in HELD_OUT]
_R = [(re.compile(p, re.I), l) for p, l in RULES]
HELD = "HELD_OUT"


def norm(name: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[-_]+", " ", str(name))).strip()


def leaf_of(name: str, default: str | None = None) -> str | None:
    s = norm(name)
    if any(r.search(s) for r in _H):
        return HELD
    for rx, leaf in _R:
        if rx.search(s):
            return leaf
    return default


# stock-site names ("photo-1561…", "pexels-photo-…", "stock-photo-a-man-with-…", "…-k-view-of-human-with-dermatitis-…") are captions, not diagnoses:
# the folder label is used. Found by the gate: horses and sunsets in Unknown_Normal had become "photodermatitis" through "photo".
_STOCK = re.compile(r"photo[-_ ]|stock|pexels|unsplash|shutterstock|premium", re.I)
JUNK_FOLDERS = {"Unknown_Normal"}


def slug_leaf(slug: str, source: str, folder: str) -> str:
    """Leaf of a PacificRM / mgmitesh image: DermNet-style file name first, then the folder; junk folders are never labelled."""
    folder = folder.strip()
    if folder in JUNK_FOLDERS:
        return EXCLUDE
    named = not slug[:4].isdigit() and not slug.startswith(("image", "isic", "img")) and not _STOCK.search(slug) and len(re.split(r"[-_ ]", slug)) <= 8
    leaf = leaf_of(slug) if named else None
    return leaf if leaf is not None else FOLDERS[source].get(folder, EXCLUDE)


def all_leaves() -> list[str]:
    return [l for ls in GROUPS.values() for l in ls]


assert all(l == EXCLUDE or l in GROUP_OF for _, l in RULES)
