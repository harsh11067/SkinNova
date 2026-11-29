"""SF1 fixture generator: tests/fixtures/redflag_v2_cases.json — for every rule R9–R15: fires, each condition removed (near-miss), boundary values,
stale ticks, not asked. Expected values are written here BY HAND per case family, not computed by the rules under test."""
import json
from ml.common.paths import FIXTURES

BASE = dict(body_site="arm", duration="lt_1w", itch=1, pain=0, changing="no", bleeding_or_crusting=False, fever_or_unwell=False, others_affected=False,
            new_product_or_exposure=False, age_band="18_39", skin_tone="fitz_3_4")
CV = [{"key": "eczema_atopic", "p": 0.9}, {"key": "acne", "p": 0.05}, {"key": "psoriasis", "p": 0.05}]
out = []


def add(i, safety, fired, followups, **kw):
    a = {**BASE, **kw, "safety": safety}
    extra = ["R1"] if a["fever_or_unwell"] and (a["pain"] >= 2 or a["changing"] == "spreading") else []
    extra += ["R5"] if a["age_band"] == "lt_12" else []
    extra += ["R6"] if a["body_site"] in ("face", "groin") and a["pain"] >= 2 else []
    tier = "URGENT" if fired or "R1" in extra else "MODERATE" if extra else "LOW"
    f = fired + extra
    out.append({"id": i, "answers": a, "cv": CV, "quality_forced": False, "timeline": None, "followups": followups,
                "expected": {"tier": tier, "fired": f, "messages": ["rf_" + x.lower() for x in f], "force_uncertainty_high": False}})


FE = ["non_fading", "hot_red_spreading", "known_eczema", "clustered_sores"]
B = ["sores_mucosa", "near_eye", "known_eczema", "clustered_sores"]
BF = ["sores_mucosa", "near_eye", "non_fading", "hot_red_spreading", "known_eczema", "clustered_sores"]
# R9
add("r9_fires", ["blisters", "sores_mucosa", "new_medicine_8w"], ["R9"], B)
add("r9_fires_order", ["new_medicine_8w", "sores_mucosa", "blisters"], ["R9"], B)
add("r9_fires_child", ["blisters", "sores_mucosa", "new_medicine_8w"], ["R9"], B, age_band="lt_12")
add("r9_fires_fever", ["blisters", "sores_mucosa", "new_medicine_8w"], ["R9"], BF, fever_or_unwell=True)
add("r9_no_medicine", ["blisters", "sores_mucosa"], [], B)
add("r9_no_sores", ["blisters", "new_medicine_8w"], [], B)
add("r9_no_blisters", ["sores_mucosa", "new_medicine_8w"], [], ["sores_mucosa"])
add("r9_stale_sores_only", ["sores_mucosa"], [], [])
add("r9_product_is_not_medicine", ["blisters", "sores_mucosa"], [], B, new_product_or_exposure=True)
# R10
add("r10_fires", ["non_fading"], ["R10"], FE, fever_or_unwell=True)
add("r10_fires_no_pain", ["non_fading"], ["R10"], FE, fever_or_unwell=True, pain=0)
add("r10_fires_pain", ["non_fading"], ["R10"], FE, fever_or_unwell=True, pain=1)
add("r10_fires_elder", ["non_fading"], ["R10"], FE, fever_or_unwell=True, age_band="60_plus")
add("r10_fires_teen", ["non_fading"], ["R10"], FE, fever_or_unwell=True, age_band="12_17")
add("r10_no_fever_stale", ["non_fading"], [], [])
add("r10_fever_only", [], [], FE, fever_or_unwell=True)
add("r10_child", ["non_fading"], ["R10"], FE + ["infant_lt_3m"], fever_or_unwell=True, age_band="lt_12")
# R11
add("r11_hives_swelling", ["hives", "face_swelling"], ["R11"], [])
add("r11_hives_breathing", ["hives", "breathing_trouble"], ["R11"], [])
add("r11_breathing_alone", ["breathing_trouble"], ["R11"], [])
add("r11_swelling_breathing", ["face_swelling", "breathing_trouble"], ["R11"], [])
add("r11_all", ["hives", "face_swelling", "breathing_trouble"], ["R11"], [])
add("r11_hives_alone", ["hives"], [], [])
add("r11_swelling_alone", ["face_swelling"], [], [])
add("r11_child", ["hives", "face_swelling"], ["R11"], [], age_band="lt_12")
add("r11_with_fever", ["hives", "face_swelling"], ["R11"], FE, fever_or_unwell=True)
# R12
add("r12_fires_pain1", ["blisters", "near_eye"], ["R12"], B, pain=1)
add("r12_fires_pain2", ["blisters", "near_eye"], ["R12"], B, pain=2)
add("r12_fires_face", ["blisters", "near_eye"], ["R12"], B, pain=3, body_site="face")
add("r12_fires_elder", ["blisters", "near_eye"], ["R12"], B, pain=1, age_band="60_plus")
add("r12_no_pain", ["blisters", "near_eye"], [], B, pain=0)
add("r12_no_eye", ["blisters"], [], B, pain=2)
add("r12_no_blisters_stale", ["near_eye"], [], [], pain=2)
add("r12_fever", ["blisters", "near_eye"], ["R12"], BF, pain=1, fever_or_unwell=True)
# R13
add("r13_fires_pain1", ["hot_red_spreading"], ["R13"], FE, pain=1, fever_or_unwell=True)
add("r13_fires_pain2_with_r1", ["hot_red_spreading"], ["R13"], FE, pain=2, fever_or_unwell=True)
add("r13_fires_leg", ["hot_red_spreading"], ["R13"], FE, pain=1, fever_or_unwell=True, body_site="leg")
add("r13_fires_child", ["hot_red_spreading"], ["R13"], FE + ["infant_lt_3m"], pain=1, fever_or_unwell=True, age_band="lt_12")
add("r13_no_pain", ["hot_red_spreading"], [], FE, pain=0, fever_or_unwell=True)
add("r13_no_fever_stale", ["hot_red_spreading"], [], [], pain=2)
add("r13_no_sign", [], [], FE, pain=1, fever_or_unwell=True)
add("r13_fires_60", ["hot_red_spreading"], ["R13"], FE, pain=1, fever_or_unwell=True, age_band="60_plus")
# R14
add("r14_fires", ["known_eczema", "clustered_sores"], ["R14"], FE, fever_or_unwell=True)
add("r14_fires_blisters", ["blisters", "known_eczema", "clustered_sores"], ["R14"], BF, fever_or_unwell=True)
add("r14_fires_child", ["known_eczema", "clustered_sores"], ["R14"], FE + ["infant_lt_3m"], fever_or_unwell=True, age_band="lt_12")
add("r14_fires_teen", ["known_eczema", "clustered_sores"], ["R14"], FE, fever_or_unwell=True, age_band="12_17")
add("r14_no_eczema", ["clustered_sores"], [], FE, fever_or_unwell=True)
add("r14_no_clusters", ["known_eczema"], [], FE, fever_or_unwell=True)
add("r14_no_fever", ["blisters", "known_eczema", "clustered_sores"], [], B)
add("r14_no_fever_stale", ["known_eczema", "clustered_sores"], [], [])
# R15
add("r15_fires", ["infant_lt_3m"], ["R15"], FE + ["infant_lt_3m"], fever_or_unwell=True, age_band="lt_12")
add("r15_fires_pain1", ["infant_lt_3m"], ["R15"], FE + ["infant_lt_3m"], fever_or_unwell=True, age_band="lt_12", pain=1)
add("r15_fires_face", ["infant_lt_3m"], ["R15"], FE + ["infant_lt_3m"], fever_or_unwell=True, age_band="lt_12", body_site="face")
add("r15_fires_groin", ["infant_lt_3m"], ["R15"], FE + ["infant_lt_3m"], fever_or_unwell=True, age_band="lt_12", body_site="groin")
add("r15_no_fever_stale", ["infant_lt_3m"], [], [], age_band="lt_12")
add("r15_wrong_age_stale", ["infant_lt_3m"], [], FE, fever_or_unwell=True, age_band="12_17")
add("r15_not_infant", [], [], FE + ["infant_lt_3m"], fever_or_unwell=True, age_band="lt_12")
add("r15_adult_stale", ["infant_lt_3m"], [], FE, fever_or_unwell=True)
# not asked / none / combined / unknown key
add("none_selected", [], [], [])
add("not_asked", None, [], [])
add("not_asked_fever", None, [], FE, fever_or_unwell=True)
add("unknown_key_ignored", ["made_up"], [], [])
add("combined_r9_r11", ["blisters", "sores_mucosa", "new_medicine_8w", "breathing_trouble"], ["R9", "R11"], B)
add("combined_r10_r13", ["non_fading", "hot_red_spreading"], ["R10", "R13"], FE, fever_or_unwell=True, pain=1)
(FIXTURES / "redflag_v2_cases.json").write_text(json.dumps(out, indent=1))
print(len(out))
