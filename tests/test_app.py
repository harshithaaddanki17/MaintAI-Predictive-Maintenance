from pathlib import Path
from streamlit.testing.v1 import AppTest

def test_app_pages():
    at=AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py",default_timeout=60).run()
    assert not at.exception
    for page in ["Machine assessment","Batch monitoring","Model evaluation","Vibration diagnosis","Project details"]:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, page
        assert not any("Vibration module not available" in i.value for i in at.info)
    at.sidebar.radio[0].set_value("Machine assessment").run()
    at.selectbox[0].select("High-score held-out example").run()
    at.button[0].click().run()
    assert not at.exception
    assert not any("SHAP explanation unavailable" in w.value for w in at.warning)
