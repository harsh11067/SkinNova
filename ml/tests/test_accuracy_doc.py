from ml.common.paths import REPO
from ml.eval.accuracy_doc import text


def test_accuracy_page_is_what_the_reports_say(): assert (REPO / "docs/accuracy.md").read_text() == text(), "run: .venv/bin/python -m ml.eval.accuracy_doc"


def test_readme_points_to_it_and_states_the_limits():
    r = (REPO / "README.md").read_text(); assert "docs/accuracy.md" in r and "never rules cancer out" in r and "Max is not the default" in r and "V8-PAIR" in r
