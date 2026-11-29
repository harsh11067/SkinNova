import json
import re

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from ml.common.paths import REPORTS
from ml.study import analyse as an
from ml.study.actions import FILE, RANK, approved, dermacon_facts, load, reference
from ml.study.build import build, draw

A, T = load(); CL = sorted(A)


def preds(n=900, seed=0):
    r = np.random.default_rng(seed); P = r.dirichlet(np.full(len(CL), .2), n)
    return pd.DataFrame(P, columns=[f"p_{c}" for c in CL]).assign(y=r.choice(CL, n), case_id=[f"s{k // 2}" for k in range(n)], tone=r.choice(["fitz_3", "fitz_4", "fitz_5_6"], n), body_part="Arm", age="30 - 40", descriptors=r.choice(["Bulla, Erythema", "Plaque"], n), img="x")


def test_action_table_covers_every_class_and_says_draft():
    f = REPORTS / "v4" / "classes_v4b0.json"; assert not approved(T) and T["version"] == 1 and len(A) == 35
    if f.exists(): assert set(json.loads(f.read_text())["classes"]) == set(A)


def test_draw_never_looks_at_the_model_and_takes_one_photo_per_patient():
    a = preds(); b = a.copy(); b[[c for c in b if c.startswith("p_")]] = np.random.default_rng(9).dirichlet(np.ones(len(CL)), len(b)); x, y = draw(a, 60, 1), draw(b, 60, 1)
    assert list(x.index) == list(y.index) and x.case_id.is_unique and x.action.value_counts().to_dict() == {"routine": 18, "soon": 15, "home": 15, "urgent": 12} and x.y.nunique() >= 12


def test_draw_refuses_when_patients_run_out():
    with pytest.raises(ValueError, match="urgent"): draw(preds(60), 60, 1)


def test_page_contains_no_truth(tmp_path):
    d = preds(300); Image.new("RGB", (50, 50)).save(tmp_path / "x.png"); d["img"] = str(tmp_path / "x.png"); (tmp_path / "c.json").write_text(json.dumps({"classes": CL, "group": {c: "g" for c in CL}}))
    cases, key = build_csv(d, tmp_path); page = (tmp_path / "set1" / "reader.html").read_text(); data = json.loads(re.search(r"const C=(\[.*?\]),N=", page, re.S).group(1))
    assert all(set(c) == {"id", "body", "ai"} for c in data) and "ai_top1_right" not in page and '"truth"' not in page and not list((tmp_path / "set1").glob("*key*")) and not re.search(r"https?://", page)
    assert any(not k["ai_top1_right"] for k in key)


def build_csv(d, tmp):
    d.to_csv(tmp / "p.csv", index=False); return build(tmp / "p.csv", tmp / "set1", 20, 3, tmp / "c.json", tmp)


def test_study_photos_lose_their_metadata(tmp_path):
    d = preds(300); e = Image.Exif(); e[0x010F] = "phone"; Image.new("RGB", (50, 50)).save(tmp_path / "x.jpg", exif=e); d["img"] = str(tmp_path / "x.jpg"); (tmp_path / "c.json").write_text(json.dumps({"classes": CL, "group": {c: "g" for c in CL}})); build_csv(d, tmp_path)
    assert not Image.open(tmp_path / "set1" / "img" / "c000.jpg").getexif()


KEY = pd.DataFrame({"id": ["a", "b"], "truth": ["tinea", "bullous"], "group": ["f", "u"], "action": ["soon", "urgent"], "tone": ["fitz_3", "fitz_5_6"], "ai_top1_right": [False, False], "ai_top3_right": [True, False]})


def rd(r, s, aided, acts): return {"reader": r, "group": "medical", "session": s, "ans": [{"id": i, "aided": aided, "action": x, "dx": ["tinea"], "conf": 2, "sec": 5} for i, x in zip("ab", acts)]}


def test_hand_checked_study():
    d = an.table(KEY, [rd("P01", 1, False, ["home", "urgent"]), rd("P01", 2, True, ["soon", "soon"])]); r = an.analyse(d)["all"]
    assert r["primary_correct_action"]["diff"] == 0 and r["safety_urgent_under_referred"]["diff"] == 1.0 and r["harm_when_ai_wrong"] == {"pairs": 1, "correct_to_wrong": 1.0, "wrong_to_correct": 0.0}
    assert r["by_tone"]["fitz_3"]["diff"] == 1 and r["by_tone"]["fitz_5_6"]["diff"] == -1


def test_duplicates_and_junk_are_refused_and_missing_is_reported():
    with pytest.raises(ValueError): an.table(KEY, [rd("P01", 1, False, ["soon", "soon"])] * 2)
    with pytest.raises(ValueError): an.table(KEY, [rd("P01", 1, False, ["maybe", "soon"])])
    d = an.table(KEY, [rd("P01", 1, False, ["home", "urgent"]), rd("P01", 2, True, ["soon", "soon"]), rd("P02", 1, False, ["soon", "soon"])]); assert an.analyse(d)["missing_or_unpaired_readings"] == 2


def test_bootstrap_is_honest():
    """No effect → the interval excludes 0 about 5 % of the time; resampling readings as if independent would not protect against reader and case luck."""
    R = [an.diff(an.simulate(8, 40, effect=0.0, seed=s), "ok", n=400) for s in range(120)]; fp = np.mean([r["ci95"][0] > 0 or r["ci95"][1] < 0 for r in R]); assert fp <= .12, fp


def test_version_alone_never_counts_as_approval():
    ok = {**T, "status": "approved", "approved_by": "Dr X", "approved_on": "2027-01-01", "sources_complete": True}; assert approved(ok)
    for k, v in (("approved_by", None), ("approved_on", ""), ("sources_complete", False), ("status", T["status"])): assert not approved({**ok, k: v})


F0 = dict(blisters=False, mucosal_sores=False, fever_or_unwell=False, vesicles=False, upper_face=False, age_lt_3m=False, age_lt_12=False, face_swelling=False, infant=False, infected=False, widespread=False, new_or_changing=False, red_flag_tier="LOW")


@pytest.mark.parametrize("leaf,facts,want,fired", [("bullous", {"blisters": True}, "urgent", ["M1"]), ("drug_eruption", {"mucosal_sores": True}, "urgent", ["M1"]), ("tinea", {"blisters": True}, "routine", []), ("vasculitis_purpura", {"fever_or_unwell": True}, "urgent", ["M2"]),
    ("other_bacterial", {"fever_or_unwell": True}, "urgent", ["M2"]), ("acne", {"fever_or_unwell": True}, "home", []), ("other_viral", {"vesicles": True, "upper_face": True}, "urgent", ["M3"]), ("other_viral", {"vesicles": True}, "soon", []), ("eczema_atopic", {"age_lt_3m": True, "fever_or_unwell": True}, "urgent", ["M4"]),
    ("tinea", {"age_lt_12": True}, "soon", ["M5"]), ("warts", {"age_lt_12": True}, "soon", ["M5"]), ("acne", {"age_lt_12": True}, "home", []), ("contact_dermatitis", {"face_swelling": True}, "soon", ["M6"]), ("eczema_atopic", {"widespread": True}, "soon", ["M6"]), ("benign_lesion", {"new_or_changing": True}, "soon", ["M7"]),
    ("acne", {"red_flag_tier": "URGENT"}, "urgent", ["M8"]), ("acne", {"red_flag_tier": "HIGH"}, "soon", ["M8"]), ("scabies", {"red_flag_tier": "MODERATE"}, "soon", [])])
def test_modifiers(leaf, facts, want, fired):
    r = reference(leaf, {**F0, **facts}, A); assert (r["action"], r["fired"], r["unknown"]) == (want, fired, [])


def test_modifiers_only_ever_raise():
    g = np.random.default_rng(0)
    for _ in range(5000):
        f = {k: [True, False, None][g.integers(3)] for k in F0}; f["red_flag_tier"] = [None, "LOW", "MODERATE", "HIGH", "URGENT"][g.integers(5)]; leaf = CL[g.integers(len(CL))]; assert RANK[reference(leaf, f, A)["action"]] >= RANK[A[leaf]]


def test_missing_facts_are_unknown_not_absent():
    f = dermacon_facts("10 - 20", "Forehead", "Papule"); assert f["blisters"] is None and f["age_lt_12"] is None and f["fever_or_unwell"] is None and f["upper_face"] is None
    assert "M1" in reference("bullous", f, A)["unknown"] and "M8" in reference("acne", f, A)["unknown"]
    g = dermacon_facts("0 - 10", "Arm", "Bulla"); assert g["age_lt_12"] is True and g["blisters"] is True and g["upper_face"] is False and dermacon_facts("30 - 40", "Arm", "")["age_lt_3m"] is False


def test_main_study_needs_every_case_confirmed_by_a_named_person():
    k = KEY.assign(confirmed_action=["soon", ""], confirmed_by=["Dr X", ""])
    with pytest.raises(ValueError): an.confirm(k, pilot=False)
    assert list(an.confirm(k, pilot=True).action) == ["soon", "urgent"]; assert list(an.confirm(KEY.assign(confirmed_action=["home", "urgent"], confirmed_by="Dr X"), pilot=False).action) == ["home", "urgent"]


def test_sources_file_matches_the_table_and_does_not_approve_it():
    e = json.loads((FILE.parent / "action_sources.json").read_text())["entries"]; assert set(e) == set(A) and not approved(T)
    assert {k for k, v in e.items() if not v["draft_base"].startswith(A[k])} == {"rosacea"}          # table: routine, sources file: home; NHS supports routine. The approver decides
    assert {k for k, v in e.items() if not v["sources"]} == {"other_skin", "normal_skin"} and all(x["url"].startswith("https://") and x["quote"] for v in e.values() for x in v["sources"])
