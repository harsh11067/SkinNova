import json
import re

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from ml.eval.ddi import auroc, load, report, wilson


def make(tmp, **ch):
    n = 60; d = pd.DataFrame({"DDI_ID": range(n), "DDI_file": [f"{k:06d}.png" for k in range(n)], "skin_tone": [[12, 34, 56][k % 3] for k in range(n)], "malignant": [k % 2 == 0 for k in range(n)], "disease": "x"}).assign(**ch); d.to_csv(tmp / "ddi_metadata.csv")
    for f in d.DDI_file.unique(): Image.new("RGB", (8, 8)).save(tmp / f)
    return d


def test_loads_and_hand_count(tmp_path):
    make(tmp_path); d = load(tmp_path); s = np.where(d.malignant, .2, .1); s[0] = .14999; r = report(d, s)
    assert r["all"]["malignant"] == 30 and r["all"]["missed_malignant"] == 1 and r["all"]["flagged_benign"] == 0 and r["tone_V-VI"]["flagged_malignant"] == 1 and r["tone_gap_I-II_minus_V-VI"]["diff"] == pytest.approx(-.1)


@pytest.mark.parametrize("ch", [{"malignant": "maybe"}, {"skin_tone": 99}])
def test_incomplete_copy_is_refused(tmp_path, ch):
    make(tmp_path, **ch)
    with pytest.raises(SystemExit): load(tmp_path)


def test_missing_image_or_folder_is_refused(tmp_path):
    with pytest.raises(SystemExit): load(tmp_path)
    make(tmp_path); (tmp_path / "000003.png").unlink()
    with pytest.raises(SystemExit): load(tmp_path)


def test_report_has_no_image_names(tmp_path):
    make(tmp_path); t = json.dumps(report(load(tmp_path), np.linspace(0, 1, 60))); assert ".png" not in t and "ddi_file" not in t


def test_stats(): assert auroc(np.array([True, False]), np.array([.9, .1])) == 1 and auroc(np.array([True, True]), np.array([1, 2])) is None and wilson(0, 10)[0] == pytest.approx(0, abs=1e-9) and wilson(5, 0) is None


def test_ddi_is_never_a_training_or_study_source():
    from ml.common.paths import REPO
    for f in ("ml/data/build_v4.py", "ml/cv/train_v4.py", "ml/cv/compare_v4.py", "scripts/fetch_v4.sh"): assert not re.search(r"\bddi\b", (REPO / f).read_text().lower()), f
