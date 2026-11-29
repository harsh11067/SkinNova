"""DT2: label map v3. Safety-critical names are pinned by hand, so a rule-order change cannot silently move them."""
import pytest

from ml.data.taxonomy_v3 import EXCLUDE, GROUP_OF, HELD, OLD, all_leaves, leaf_of

PINNED = {
    "Actinic Keratosis": "suspicious_lesion", "actinic keratosis": "suspicious_lesion", "melanoma": "suspicious_lesion", "SCC/SCCIS": "suspicious_lesion",
    "lentigo maligna": "suspicious_lesion", "Basal Cell Carcinoma": "suspicious_lesion", "Keratoacanthoma": "suspicious_lesion", "kaposi sarcoma": "suspicious_lesion",
    "mycosis fungoides": "suspicious_lesion", "Bowen's Metastasis": "suspicious_lesion", "Seborrheic Keratosis": "benign_lesion", "SK/ISK": "benign_lesion",
    "porokeratosis actinic": "benign_lesion", "Melanocytic Nevus": "benign_lesion", "Hypertrophic Scar / Keloid": "keloid", "Scar Condition": EXCLUDE,
    "Steroid Modified Tinea": "tinea_incognito", "Tinea Versicolor": "pityriasis_versicolor", "Tinea Cruris": "tinea", "Onychomycosis": "onychomycosis",
    "Candidal Intertrigo": "candidiasis", "Nodular Scabies": "scabies", "Lichenified eczema": "eczema_atopic", "Lichen Simplex Chronicus": "lichen_simplex_prurigo",
    "Lichen planus/lichenoid eruption": "lichen_planus", "Lichen nitidus": "other_skin", "Sunburn": "photodermatitis", "Burn of skin": EXCLUDE,
    "Acne Keloidalis": EXCLUDE, "Acne Conglobata": "acne", "acne cystic": "acne", "Pyoderma": "impetigo", "Herpes Zoster": "herpes_zoster",
    "Varicella Zoster": "herpes_zoster", "Chickenpox exanthem": "varicella", "Hand foot and mouth disease": "hand_foot_mouth",
    "Urticarial vasculitis": "other_skin", "urticaria pigmentosa": "other_skin", "Urticaria": "urticaria", "stevens johnson syndrome": "erythema_multiforme",
    "Miliaria": "miliaria", "Milia": "benign_lesion", "Infected Eczema": EXCLUDE, "dermatomyositis": HELD, "Lupus vulgaris": HELD, "Discoid Lupus Erythematosus": "lupus",
    "Hansen's disease": "leprosy", "Pityriasis rosea": "pityriasis_rosea", "Vitiligo": "vitiligo", "Melasma": "melasma", "No Definite Diagnosis": EXCLUDE,
}


@pytest.mark.parametrize("name,leaf", PINNED.items())
def test_pinned(name, leaf):
    assert leaf_of(name) == leaf


def test_every_leaf_has_a_group():
    assert set(all_leaves()) == set(GROUP_OF) and set(OLD) <= set(GROUP_OF)


def test_no_cancer_name_is_ever_outside_suspicious():
    for n in ["malignant melanoma", "superficial spreading melanoma ssm", "squamous cell carcinoma", "basal cell carcinoma morpheiform", "solid cystic basal cell carcinoma",
              "Cutaneous T Cell Lymphoma", "Kaposi's sarcoma of skin", "Cutaneous metastasis", "Angiosarcoma of skin", "Arsenical keratosis", "Paget disease"]:
        assert leaf_of(n) == "suspicious_lesion", n


def test_stock_photo_names_are_not_diagnoses():
    from ml.data.taxonomy_v3 import EXCLUDE, slug_leaf
    for s in ("photo-1561780535-118e36e56095", "pexels-photo-2295744", "premium_photo-1666361680422-dde2b34f91cb", "tinea-border-5"):
        assert slug_leaf(s, "pacificrm", "Unknown_Normal") == EXCLUDE
    assert slug_leaf("stock-photo-a-case-of-localized-epidermolysis-bullosa-simplex-in-a-young-man-1327228601", "pacificrm", "Bullous") == "bullous"
    assert slug_leaf("ack-view-of-human-with-dermatitis-problem-of-rash-allergy-rash-and-636128177", "pacificrm", "DrugEruption") == "drug_eruption"
    assert slug_leaf("photo-3a80154a459320082da96f807fd7a358fb60c81c", "mgmitesh", "Acne") == "acne"
    # real DermNet-style names still win over the folder
    assert slug_leaf("tinea-versicolor-92", "pacificrm", "Tinea") == "pityriasis_versicolor"
    assert slug_leaf("keratoacanthoma-185", "pacificrm", "Benign_tumors") == "suspicious_lesion"
    assert slug_leaf("lichen-sclerosus-skin-94", "pacificrm", "Lichen") == "lichen_sclerosus"
    assert slug_leaf("photosensitivity-12", "pacificrm", "Sun_Sunlight_Damage") == "photodermatitis"
    assert slug_leaf("rosacea-2-dr.-ben-barankin-4-e1417628132564-400x302", "mgmitesh", "Acne") == "rosacea"


def test_isic_rules():
    from ml.data.build_v4 import ISIC_KEEP, isic_leaf
    f = lambda a, b=None, c=None: isic_leaf({"diagnosis_1": a, "diagnosis_2": b, "diagnosis_3": c})
    assert f("Malignant") == f("Malignant", "x", "Basal cell carcinoma") == f("Indeterminate", "x", "Solar or actinic keratosis") == "suspicious_lesion"
    assert f("Benign", "Benign epidermal proliferations", "Lichen planus like keratosis") == f("Benign", "Benign melanocytic proliferations", "Nevus") == "benign_lesion"
    for x in (f("Benign"), f("Benign", "Benign - Other"), f(None), f("Benign", "Inflammatory or infectious diseases", "Molluscum"), f("Indeterminate", "x", "Atypical melanocytic neoplasm"), f("Benign", "Exogenous", "Tattoo")): assert x == "EXCLUDE"
    assert "Memorial Sloan Kettering Cancer Center" not in ISIC_KEEP and "Anonymous" not in ISIC_KEEP       # tone / source decides the label there


def test_wider_leaves_do_not_steal_neighbours():
    from ml.data.taxonomy_v3 import leaf_of
    for n, w in (("Leprosy Lepromatous", "leprosy"), ("Monkeypox", "mpox"), ("Cowpox", "other_skin"), ("cutaneous larva migrans", "larva_migrans"), ("pityriasis rubra pilaris", "pityriasis_rubra_pilaris"), ("acanthosis nigricans", "acanthosis_nigricans"),
                 ("neutrophilic dermatoses", "neutrophilic"), ("Lichen Sclerosis Et Atrophicus", "lichen_sclerosus"), ("scleroderma", "scleroderma"), ("chronic paronychia", "nail_disorder"), ("lichen planus", "lichen_planus"), ("pityriasis rosea", "pityriasis_rosea"),
                 ("psoriasis nail", "psoriasis"), ("onychomycosis", "onychomycosis"), ("nail fungus", "onychomycosis"), ("scleromyxedema", "HELD_OUT"), ("myiasis", "HELD_OUT"), ("lupus", "lupus"), ("morbilliform", "viral_exanthem"), ("lichen simplex", "lichen_simplex_prurigo")):
        assert leaf_of(n) == w, (n, leaf_of(n))
