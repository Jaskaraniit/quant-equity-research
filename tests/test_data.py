import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from src import data
import pytest

# These tests read the input data, which is not redistributed (see data/README.md).
pytestmark = pytest.mark.skipif(
    not os.path.exists(os.path.join(data.RAW, "stocks_prices_from_pdf.csv")),
    reason="input data not present - see data/README.md")

def test_holdout_guard_truncates():
    assert not os.path.exists(data.HOLDOUT_LOCK)
    p = data.build_panel()
    assert p["ret"].index.max() <= data.DEV_END and p["rf"].index.max() <= data.DEV_END

def test_full_panel_for_audit_only():
    p = data.build_panel(for_audit=True)
    assert p["ret"].index.max() == pd.Timestamp("2022-12-30")
    assert len(p["calendar"]) == 3455

def test_rf_accrual_equals_total_factor_rf():
    f = data.load_factor_reconciled(); p = data.build_panel(for_audit=True)
    first = p["calendar"][0]
    expected = f.loc[f.index > first, "RF"].sum() / 100
    assert abs(p["rf"].sum() - expected) < 1e-9          # no RF accrual lost when sessions are skipped

def test_rf_special_session_goes_to_next_kept_date():
    f = data.load_factor_reconciled(); p = data.build_panel(for_audit=True)
    d = pd.Timestamp("2013-11-05")                        # next kept date after Sun 2013-11-03 session
    prev = p["calendar"][p["calendar"].get_loc(d) - 1]
    exp = f.loc[(f.index > prev) & (f.index <= d), "RF"].sum() / 100
    assert abs(p["rf"][d] - exp) < 1e-12 and (f.index[(f.index > prev) & (f.index <= d)].size == 2)

def test_no_future_information_in_returns():
    p = data.build_panel(for_audit=True)
    px = p["prices"]; d = p["calendar"][100]; q = p["calendar"][99]
    assert abs(p["ret"].loc[d, "RELIANCE"] - (px.loc[d, "RELIANCE"] / px.loc[q, "RELIANCE"] - 1)) < 1e-12
