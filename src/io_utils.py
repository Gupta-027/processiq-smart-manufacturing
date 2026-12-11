"""Read uploaded CSVs without silently accepting duplicate sensor headers."""
import csv
from io import StringIO
import pandas as pd

from src.preprocessing import validate_prediction_input


def read_prediction_csv(source):
    """Accept CSV bytes, text or a file object; return validated sensor rows."""
    try:
        content = source.read() if hasattr(source, "read") else source
        text = content.decode("utf-8-sig") if isinstance(content, bytes) else content
        if not isinstance(text, str) or not text.strip():
            raise ValueError("The CSV is empty. Download the sample to see the required format.")
        rows = csv.reader(StringIO(text), strict=True)
        header = next((fields for fields in rows if fields), [])
        if len(set(header)) != len(header):
            raise ValueError("Duplicate CSV column names are not allowed. Use each sensor header once.")
        for fields in rows:
            if fields and len(fields) != len(header):
                raise ValueError(f"CSV line {rows.line_num} has {len(fields)} fields; expected {len(header)}. Check commas and blank cells.")
        frame = pd.read_csv(StringIO(text))
        if len(frame) > 100_000:
            raise ValueError("Upload at most 100,000 rows per prediction batch.")
        return validate_prediction_input(frame)
    except UnicodeDecodeError as exc:
        raise ValueError("Save the CSV with UTF-8 encoding and upload it again.") from exc
    except (pd.errors.ParserError, pd.errors.EmptyDataError, csv.Error) as exc:
        raise ValueError("The CSV could not be parsed. Use comma-separated columns with one header row.") from exc
