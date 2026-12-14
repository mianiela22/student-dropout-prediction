"""Smoke test: the Streamlit app runs and shows a prediction for both models."""
from streamlit.testing.v1 import AppTest


def run_app():
    app = AppTest.from_file("../app.py", default_timeout=120)
    app.run()
    assert not app.exception
    return app


def test_app_shows_a_prediction():
    app = run_app()
    assert any("Risk" in m.value for m in [*app.error, *app.warning, *app.success])


def test_app_switches_to_the_full_model():
    app = run_app()
    app.radio[0].set_value("Full Model (All Semesters)").run()
    assert not app.exception
    assert any("2nd Semester" in s.label for s in app.slider)
