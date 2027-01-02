from streamlit.testing.v1 import AppTest
from pathlib import Path


def test_app_render_tanpa_exception():
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    app = AppTest.from_file(app_path).run(timeout=30)
    assert len(app.exception) == 0
