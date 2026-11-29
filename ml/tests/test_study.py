import json
import re

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from ml.common.paths import SPLITS
from ml.study import analyse as an
from ml.study.build import HERE, actions, build, draw

A, T = actions(); CL = sorted(A)


def preds(n=900, seed=0):
    r = np.random.default_rng(seed); P = r.dirichlet(np.full(len(CL), .2), n)
    return pd.DataFrame(P, columns=[f"p_{c}" for c in CL]).assign(y=r.choice(CL, n), case_id=[f"s{k // 2}" for k in range(n)], tone=r.choice(["fitz_3", "fitz_4", "fitz_5_6"], n), body_part="Arm", img="x")


def test_action_table_covers_every_class_and_says_draft():
    f = SPLITS / "v4" / "classes.json"; assert "DRAFT" in T["status"] and T["version"] == 0
    if f.exists(): assert set(json.loads(f.read_text())["classes"]) == set(A)


def test_draw_never_looks_at_the_model_and_takes_one_photo_per_patient():
    a = preds(); b = a.copy(); b[[c for c in b if c.startswith("p_")]] = np.random.default_rng(9).dirichlet(np.ones(len(CL)), len(b)); x, y = draw(a, 60, 1), draw(b, 60, 1)
    assert list(x.index) == list(y.index) and x.case_id.is_unique and x.action.value_counts().to_dict() == {"soon": 27, "home": 18, "urgent": 15} and x.y.nunique() >= 20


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
