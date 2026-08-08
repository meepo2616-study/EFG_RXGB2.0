from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]
app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
app.run()
assert not app.exception, app.exception
assert len(app.number_input) == 5
assert len(app.metric) == 2
assert len(app.get("file_uploader")) == 1
assert len(app.get("download_button")) >= 1

original = app.metric[0].value
app.number_input[0].set_value(float(app.number_input[0].value) * 1.1).run()
assert not app.exception, app.exception
assert app.metric[0].value != original or app.metric[1].value

print("streamlit app smoke tests passed")
