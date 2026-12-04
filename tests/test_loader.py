import pandas as pd
import pytest

from app.services import loader
from tests.conftest import DATA, tiny_log


def test_sample_is_cleaned(p2p):
    _, quality = loader.load_log(DATA / "purchase_to_pay.csv")
    assert quality["duplicates_removed"] == 15
    assert quality["resources_filled"] == 25
    assert quality["cases"] == 2000
    assert (p2p["resource"] == "Unknown").sum() == 25
    assert not p2p.duplicated().any()
    assert (p2p.groupby("case_id")["timestamp"].diff().dropna() >= pd.Timedelta(0)).all()


def test_xes_matches_csv(p2p):
    xes, quality = loader.load_log(DATA / "purchase_to_pay.xes")
    assert quality["cases"] == 2000
    assert len(xes) == len(p2p)
    assert {"vendor", "region", "order_value"} <= set(xes.columns)


def test_guess_mapping_on_custom_names():
    assert loader.guess_mapping(tiny_log()) == {"case_id": "Order ID", "activity": "Step",
                                               "timestamp": "When", "resource": "User"}


def test_missing_timestamp_gives_friendly_error():
    with pytest.raises(loader.LogError, match="couldn't find a timestamp"):
        loader.apply_mapping(tiny_log(), {"case_id": "Order ID", "activity": "Step", "timestamp": None})


def test_non_date_column_rejected():
    with pytest.raises(loader.LogError, match="doesn't look like dates"):
        loader.apply_mapping(tiny_log(), {"case_id": "Order ID", "activity": "Step", "timestamp": "User"})


def test_same_column_twice_rejected():
    with pytest.raises(loader.LogError, match="selected twice"):
        loader.apply_mapping(tiny_log(), {"case_id": "Order ID", "activity": "Order ID", "timestamp": "When"})


def test_bad_files(tmp_path):
    (tmp_path / "log.txt").write_text("a,b\n1,2\n")
    with pytest.raises(loader.LogError, match=r"\.csv or \.xes"):
        loader.read_event_file(tmp_path / "log.txt")
    (tmp_path / "broken.xes").write_text("<log><trace>")
    with pytest.raises(loader.LogError, match="couldn't read"):
        loader.read_event_file(tmp_path / "broken.xes")


def test_semicolon_csv(tmp_path):
    tiny_log().to_csv(tmp_path / "log.csv", sep=";", index=False)
    assert list(loader.read_event_file(tmp_path / "log.csv").columns) == ["Order ID", "Step", "When", "User"]
