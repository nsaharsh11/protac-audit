"""Tests for the curation rules -- the parsing and labelling the dataset rests on."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from data_prep import (  # noqa: E402
    assign_label, coerce_numeric, parse_cell_line, parse_treatment_hours,
)

LABEL_KW = dict(dc50_nm=100.0, dmax_pct=60.0, pct_deg_active=70.0, pct_deg_inactive=30.0)


class TestParseCellLine:
    @pytest.mark.parametrize("text,expected", [
        ("Degradation of BTK in NAMALWA cells after 24 h treatment", "NAMALWA"),
        ("Degradation of BTK in K562 cells after 18 h treatment", "K562"),
        ("Degradation of FAK in A549 cells after 24 h treatment", "A549"),
        # A multi-cell assay keeps the first; splitting would duplicate one measurement.
        ("Degradation of EGFR in OVCAR8/HeLa cells after 24 h treatment", "OVCAR8"),
        ("Degradation of NAMPT in A2780 cells after 24h treatment", "A2780"),
    ])
    def test_extracts(self, text, expected):
        assert parse_cell_line(text) == expected

    @pytest.mark.parametrize("value", [None, np.nan, "", "no cell line mentioned here", 42])
    def test_absent(self, value):
        assert parse_cell_line(value) is None


class TestParseTreatmentHours:
    @pytest.mark.parametrize("text,expected", [
        ("... after 24 h treatment", 24.0),
        ("... after 18 h treatment", 18.0),
        ("... after 24h treatment", 24.0),
        ("... after 2 days treatment", 48.0),
        ("... after 30 min treatment", 0.5),
    ])
    def test_extracts(self, text, expected):
        assert parse_treatment_hours(text) == pytest.approx(expected)

    def test_rejects_implausible(self):
        # A four-digit "hour" count is a parse artefact, not an assay.
        assert parse_treatment_hours("... after 2026 h treatment") is None

    @pytest.mark.parametrize("value", [None, np.nan, "", "no duration"])
    def test_absent(self, value):
        assert parse_treatment_hours(value) is None


class TestCoerceNumeric:
    def test_plain(self):
        assert coerce_numeric("12.5") == (12.5, None)
        assert coerce_numeric(7) == (7.0, None)

    def test_qualifiers_preserved(self):
        # ">100" means "did not reach 50% at the top dose" -- the qualifier carries
        # the whole meaning and must survive parsing.
        assert coerce_numeric(">100") == (100.0, ">")
        assert coerce_numeric("<5") == (5.0, "<")
        assert coerce_numeric("~5.6") == (5.6, "~")

    def test_range_midpoint(self):
        value, _ = coerce_numeric("1.2-3.4")
        assert value == pytest.approx(2.3)

    @pytest.mark.parametrize("value", [None, np.nan, "", "nan", "N/A", "ND", "-"])
    def test_missing(self, value):
        assert coerce_numeric(value) == (None, None)


class TestAssignLabel:
    def test_potent_and_deep_is_active(self):
        assert assign_label(10.0, None, 90.0, None, **LABEL_KW)[0] == 1

    def test_potent_but_shallow_is_inactive(self):
        assert assign_label(10.0, None, 20.0, None, **LABEL_KW)[0] == 0

    def test_weak_dc50_is_inactive(self):
        assert assign_label(5000.0, None, 90.0, None, **LABEL_KW)[0] == 0

    def test_greater_than_qualifier_is_inactive(self):
        label, source = assign_label(100.0, ">", None, None, **LABEL_KW)
        assert label == 0
        assert source == "dc50_greater_than"

    def test_ambiguous_percent_is_dropped_not_forced(self):
        # 50% degradation is neither active nor inactive. Forcing it to a class is
        # how you manufacture label noise and then blame the model for it.
        label, source = assign_label(None, None, None, 50.0, **LABEL_KW)
        assert label is None
        assert source == "percent_ambiguous"

    def test_no_readout_is_none(self):
        assert assign_label(None, None, None, None, **LABEL_KW) == (None, "no_readout")

    @pytest.mark.parametrize("missing", [np.nan, None, pd.NA])
    def test_nan_is_not_treated_as_a_measurement(self, missing):
        """
        Regression test for the bug that labelled all 9,380 raw rows.

        Parsed columns round-trip through a float64 Series, so a missing readout
        arrives as NaN rather than None -- and `nan is not None` is True, so a naive
        None check silently labelled every unmeasured row inactive.
        """
        label, source = assign_label(missing, None, missing, missing, **LABEL_KW)
        assert label is None
        assert source == "no_readout"

    def test_provenance_always_reported(self):
        for args in [(10.0, None, 90.0, None), (None, None, None, 85.0),
                     (None, None, 95.0, None), (None, None, None, None)]:
            _, source = assign_label(*args, **LABEL_KW)
            assert isinstance(source, str) and source
