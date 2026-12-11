"""Exercise actual dashboard pages and prediction controls with Streamlit."""
import pandas as pd
from streamlit.testing.v1 import AppTest

from config import MODEL_PATH, SAMPLE_PATH


def app():
    return AppTest.from_file("app.py", default_timeout=60).run()


def test_all_six_pages_render_saved_model_outputs_without_retraining():
    at = app()
    assert not at.exception
    expected_rows = len(at.session_state["_view_data"])
    assert at.metric[0].value == f"{expected_rows:,}"
    model_mtime = MODEL_PATH.stat().st_mtime_ns
    for filename in ["2_Data_Explorer.py", "3_Anomaly_Detection.py", "4_Root_Cause_Investigation.py",
                     "5_Model_Performance.py", "6_New_Prediction.py"]:
        at.switch_page("pages/" + filename).run()
        assert not at.exception, filename
        assert len(at.title) == 1
    assert MODEL_PATH.stat().st_mtime_ns == model_mtime


def test_manual_and_sample_batch_forms_produce_complete_predictions():
    at = app().switch_page("pages/6_New_Prediction.py").run()
    model_mtime = MODEL_PATH.stat().st_mtime_ns
    at.number_input(key="input_temperature_c").set_value(300)
    at.button[0].click().run()
    assert not at.exception
    single = at.session_state["single_result"]
    assert single.temperature_c.iloc[0] == 300
    assert single.z_prediction.iloc[0] == 1
    assert single.z_score.iloc[0] > 3
    assert single.defect_probability.between(0, 1).all()
    at.checkbox(key="batch_sample").check().run()
    next(button for button in at.button if button.label == "Run batch prediction").click().run()
    assert not at.exception
    batch = at.session_state["batch_result"]
    assert len(batch) == len(pd.read_csv(SAMPLE_PATH))
    assert batch.anomaly_score.notna().all()
    assert batch.top_contributing_parameter.notna().all()
    assert MODEL_PATH.stat().st_mtime_ns == model_mtime


def test_empty_machine_filter_displays_a_clear_empty_state():
    at = app()
    at.sidebar.multiselect[0].set_value([]).run()
    assert not at.exception
    assert at.session_state["_view_data"].empty
    assert any("No production cycles" in info.value for info in at.info)
