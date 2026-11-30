"""Tests de l'ETL raw -> curated (déduplication et typage, sans S3)."""

import pandas as pd
import pytest

from retail_forecast.etl.build_curated import clean


def _raw(rows):
    return pd.DataFrame(rows)


def test_clean_deduplicates_keeping_last_event():
    raw = _raw(
        [
            {
                "date": "2024-01-01",
                "store_id": "S01",
                "item_id": "I001",
                "category": "food",
                "unit_price": 10.0,
                "promo": 0,
                "is_holiday": 0,
                "lead_time_days": 3,
                "units": 5,
                "event_time": "2024-01-02T10:00:00Z",
            },
            {
                "date": "2024-01-01",
                "store_id": "S01",
                "item_id": "I001",
                "category": "food",
                "unit_price": 10.0,
                "promo": 0,
                "is_holiday": 0,
                "lead_time_days": 3,
                "units": 7,  # rejoué : c'est cette valeur qui doit rester
                "event_time": "2024-01-02T11:00:00Z",
            },
        ]
    )
    out = clean(raw)
    assert len(out) == 1
    assert out["units"].iloc[0] == 7


def test_clean_casts_types_and_normalises_date():
    raw = _raw(
        [
            {
                "date": "2024-03-05 14:32:00",
                "store_id": "S02",
                "item_id": "I009",
                "units": 3,
            }
        ]
    )
    out = clean(raw)
    assert out["date"].iloc[0] == pd.Timestamp("2024-03-05")
    assert out["store_id"].dtype == "string"
    assert str(out["units"].dtype) == "int32"


def test_clean_sorts_by_series_and_date():
    raw = _raw(
        [
            {"date": "2024-01-02", "store_id": "S02", "item_id": "I001", "units": 1},
            {"date": "2024-01-01", "store_id": "S02", "item_id": "I001", "units": 2},
        ]
    )
    out = clean(raw)
    assert out["date"].is_monotonic_increasing


def test_clean_rejects_missing_columns():
    with pytest.raises(ValueError, match="colonnes manquantes"):
        clean(_raw([{"date": "2024-01-01", "store_id": "S01"}]))


@pytest.mark.parametrize("event_time", [None, "invalid"])
@pytest.mark.parametrize("reverse", [False, True])
def test_timestamped_correction_wins_over_undated_history(event_time, reverse):
    """L'ordre des fichiers ne doit pas faire gagner l'historique sans date."""
    key = {"date": "2024-01-01", "store_id": "S01", "item_id": "I001"}
    rows = [{**key, "units": 9, "event_time": "2024-01-02T10:00:00Z"},
            {**key, "units": 1, "event_time": event_time}]
    assert clean(_raw(rows[::-1] if reverse else rows)).units.tolist() == [9]


def test_clean_orders_events_by_absolute_utc_time():
    key = {"date": "2024-01-01", "store_id": "S01", "item_id": "I001"}
    rows = [{**key, "units": 9, "event_time": "2024-01-02T10:00:00Z"},
            {**key, "units": 1, "event_time": "2024-01-02T11:00:00+02:00"}]
    assert clean(_raw(rows)).units.tolist() == [9]


@pytest.mark.parametrize('timestamp', [None, 'invalid', '2024-01-02T10:00:00Z'])
@pytest.mark.parametrize('reverse', [False, True])
def test_clean_rejects_conflicting_latest_versions(timestamp, reverse):
    key = {'date': '2024-01-01', 'store_id': 'S01', 'item_id': 'I001'}
    rows = [{**key, 'units': 5, 'event_time': timestamp},
            {**key, 'units': 50, 'event_time': timestamp}]
    with pytest.raises(ValueError, match='événements contradictoires'):
        clean(_raw(rows[::-1] if reverse else rows))


@pytest.mark.parametrize('timestamp', [None, 'invalid', '2024-01-02T10:00:00Z'])
@pytest.mark.parametrize('reverse', [False, True])
def test_clean_accepts_identical_latest_replays(timestamp, reverse):
    row = {'date': '2024-01-01', 'store_id': 'S01', 'item_id': 'I001',
           'units': 5, 'event_time': timestamp}
    rows = [row, dict(row)]
    assert clean(_raw(rows[::-1] if reverse else rows)).units.tolist() == [5]


@pytest.mark.parametrize('reverse', [False, True])
def test_clean_ignores_superseded_conflicts(reverse):
    key = {'date': '2024-01-01', 'store_id': 'S01', 'item_id': 'I001'}
    rows = [{**key, 'units': 5, 'event_time': '2024-01-02T10:00:00Z'},
            {**key, 'units': 50, 'event_time': '2024-01-02T10:00:00Z'},
            {**key, 'units': 9, 'event_time': '2024-01-02T11:00:00Z'}]
    assert clean(_raw(rows[::-1] if reverse else rows)).units.tolist() == [9]


def test_clean_rejects_conflicting_undated_history():
    key = {'date': '2024-01-01', 'store_id': 'S01', 'item_id': 'I001'}
    with pytest.raises(ValueError, match='événements contradictoires'):
        clean(_raw([{**key, 'units': 5}, {**key, 'units': 50}]))


def test_clean_compares_normalized_payload_and_all_business_fields():
    key = {'date': '2024-01-01', 'store_id': 'S01', 'item_id': 'I001'}
    assert clean(_raw([{**key, 'units': '5'}, {**key, 'units': 5}])).units.tolist() == [5]
    with pytest.raises(ValueError, match='événements contradictoires'):
        clean(_raw([{**key, 'units': 5, 'promo': 0}, {**key, 'units': 5, 'promo': 1}]))
