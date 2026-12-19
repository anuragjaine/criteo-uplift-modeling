from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def test_streamlit_synthetic_demo_renders_without_exceptions():
    app = AppTest.from_file(str(ROOT / "streamlit_app/app.py"), default_timeout=60)
    app.run()
    assert not app.exception
    assert any("Criteo Uplift Policy Lab" in item.value for item in app.title)
    assert len(app.metric) >= 8
    warnings = [item.value for item in app.warning]
    assert any("SYNTHETIC DEMO" in value for value in warnings)
