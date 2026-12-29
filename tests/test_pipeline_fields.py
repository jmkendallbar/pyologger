"""keep_pipeline_fields drops everything the pipeline does not read, without changing what it reads."""
import io
from contextlib import redirect_stdout

import numpy as np
import pandas as pd

from pyologger.load_data.metadata import PIPELINE_FIELDS, Metadata, keep_pipeline_fields

DEP = "2024-01-02_test-001"
REC = f"{DEP}_LG-01_001"


def _full_tables() -> dict[str, pd.DataFrame]:
    extra = {"page_id": ["abc123"], "icon_emoji": ["🦁"], "cover_image_url": ["https://example.org/x.png"],
             "Notes": ["field notes"]}
    return {
        "deployment_DB": pd.DataFrame({"Deployment ID": [DEP], "Recordings": [REC],
                                       "Procedures": [f"{DEP}_attachment"], "Time Zone": ["Africa/Nairobi"],
                                       **extra}),
        "recording_DB": pd.DataFrame({"Recording ID": [REC], "Logger ID": ["LG-01"], "Montage ID": ["collar"],
                                      "Time Zone": ["UTC+3"], **extra}),
        "logger_DB": pd.DataFrame({"Logger ID": ["LG-01"], "Manufacturer": ["Vectronics"], **extra}),
        "procedure_DB": pd.DataFrame({"Procedure ID": [f"{DEP}_attachment"], "Deployment ID": [DEP],
                                      "Location ID": ["Site"], "Start Datetime": ["2024-01-02T08:00:00"],
                                      "End Datetime": [np.nan], "mass_kg": [150.0], "Mass_Estimated_kg": [np.nan],
                                      "Cortisol": [12.0], **extra}),
        "location_DB": pd.DataFrame({"Location ID": ["Site"], "Latitude": [0.4], "Longitude": [36.8],
                                     "Time Zone": ["Africa/Nairobi"], "Place": ["Camp"], **extra}),
        "collaborator_DB": pd.DataFrame({"Email Address": ["someone@example.org"]}),
    }


def _metadata(tables: dict[str, pd.DataFrame]) -> Metadata:
    md = Metadata.__new__(Metadata)  # skip __init__: no Notion access in tests
    md.metadata = tables
    return md


def _essential(md: Metadata) -> tuple[dict, list]:
    with redirect_stdout(io.StringIO()):
        return md.extract_essential_metadata(DEP)


def test_only_pipeline_tables_and_columns_kept() -> None:
    kept = keep_pipeline_fields(_full_tables())
    assert set(kept) == set(PIPELINE_FIELDS)
    for name, df in kept.items():
        assert list(df.columns) == list(PIPELINE_FIELDS[name])


def test_pipeline_reads_the_same_values() -> None:
    full_info, full_loggers = _essential(_metadata(_full_tables()))
    kept_info, kept_loggers = _essential(_metadata(keep_pipeline_fields(_full_tables())))
    assert kept_loggers == full_loggers
    for key in ("Deployment Date", "Deployment Latitude", "Deployment Longitude", "Time Zone"):
        assert kept_info[key] == full_info[key]
    full_proc, kept_proc = full_info["Procedure Info"], kept_info["Procedure Info"]
    assert list(kept_proc) == list(full_proc)
    for pid, entry in kept_proc.items():
        for key, value in entry.items():  # every value the trimmed copy still carries is unchanged
            assert value == full_proc[pid][key] or (pd.isna(value) and pd.isna(full_proc[pid][key])), key
