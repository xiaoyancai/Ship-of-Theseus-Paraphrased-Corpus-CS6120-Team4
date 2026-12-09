from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")


def captions(at):
    return " ".join(caption.value for caption in at.caption)


def nli_table(at):
    return next(frame.value for frame in at.dataframe if "Passes" in frame.value.columns)


def test_rq1_and_rq3_show_all_seven_settings_only():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert [control.key for control in at.segmented_control] == ["rq1_family"]
    assert "132,659 chains" in captions(at) and "n = 294" in captions(at)
    assert "Seven-way" in captions(at) and "majority baseline is about 15%" in captions(at)
    assert "canonical" not in captions(at).lower()
    table = nli_table(at)
    assert len(table) == 7 + 2  # seven settings, the pooled audit and unrelated pairs
    assert "Dipper(high)" in set(table["Setting"]) and "Canonical pool" not in set(table["Setting"])
