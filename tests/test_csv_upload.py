"""Regression checks for uploaded CSV structure before pandas inference."""
import pytest
from config import SENSOR_COLUMNS
from src.io_utils import read_prediction_csv

HEADER = ",".join(SENSOR_COLUMNS)
VALUES = "220,85,18,1.55,16,29,120,0.12"


def test_csv_retains_every_sensor_in_a_valid_row():
    result = read_prediction_csv((HEADER + "\n" + VALUES).encode())
    assert len(result) == 1
    assert result.loc[0, "temperature_c"] == 220
    assert result.loc[0, "material_moisture_pct"] == .12


@pytest.mark.parametrize("row", ["999," + VALUES, "220,85,18"])
def test_csv_rejects_misaligned_fields_instead_of_silently_dropping_values(row):
    with pytest.raises(ValueError, match="fields; expected"):
        read_prediction_csv(HEADER + "\n" + row)


def test_csv_duplicate_header_cannot_hide_after_blank_lines():
    with pytest.raises(ValueError, match="Duplicate"):
        read_prediction_csv("\n\n" + HEADER + ",temperature_c\n" + VALUES + ",220")


def test_csv_rejects_unclosed_quote_and_bad_encoding():
    with pytest.raises(ValueError, match="parsed"):
        read_prediction_csv(HEADER + '\n"' + VALUES)
    with pytest.raises(ValueError, match="UTF-8"):
        read_prediction_csv(b"\xff\xfe\x00")


def test_csv_missing_cells_are_imputed_later_and_metadata_is_preserved():
    result = read_prediction_csv("cycle_id," + HEADER + "\ncustom-1,220,85,18,,16,29,120,0.12")
    assert result.cycle_id.iloc[0] == "custom-1"
    assert result.vibration_mm_s.isna().iloc[0]
