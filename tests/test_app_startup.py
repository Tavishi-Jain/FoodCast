from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]


def test_app_starts_with_utf8_stylesheet():
    app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=30)

    assert not app.exception
