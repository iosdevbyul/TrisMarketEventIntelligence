from datetime import date
from decimal import Decimal

import pytest

from tris_market_event_intelligence.official_archive_market_cli import probe_html
from tris_market_event_intelligence.source_grounded_forecast_research_cli import (
    ablation_decisions,
    ablation_input,
    ablation_prompt,
    compare_control,
    decode_probe,
    evaluate,
    fact,
    facts,
    repair_bls,
    repair_fed,
    validate,
)


def test_cpi_acceleration_preserves_mom_and_prior():
    rows = facts({"kind": "CPI", "body": (
        "The Consumer Price Index for All Urban Consumers (CPI-U) increased 0.9 percent "
        "on a seasonally adjusted basis in March, after rising 0.3 percent in February."
    )})
    assert len(rows) == 1
    assert rows[0]["value"] == "0.9"
    assert rows[0]["priorValue"] == "0.3"
    assert rows[0]["difference"] == "0.6"
    assert rows[0]["changeDirection"] == "UP"
    assert rows[0]["expectation"] == "UNKNOWN"


def test_signed_change_is_not_market_prediction():
    row = fact("CPI", "PERCENT_MONTH_ON_MONTH", "June", Decimal("-0.4"),
               "source", "May", Decimal("0.5"))
    assert row["difference"] == "-0.9"
    assert row["changeDirection"] == "DOWN"
    assert "prediction" not in row


def test_decode_only_declared_legacy_charset():
    raw = b'<meta charset="windows-1252"><p>A\x97B</p>'
    assert decode_probe(raw, {"contentType": "text/html"}).nodes
    with pytest.raises(ValueError, match="CHARSET"):
        decode_probe(b"<p>A\x97B</p>", {"contentType": "text/html"})


def test_bls_clock_layout_with_release_id_and_plural_title():
    raw = b"""<pre>Transmission of material in this release is embargoed until USDL-26-1
    8:30 a.m. (ET) Tuesday, November 10, 2026
    PRODUCER PRICE INDEXES - OCTOBER 2026
    The Producer Price Index for final demand rose 0.4 percent in October.
    Table A. other data</pre>"""
    _, body, stamp, _ = repair_bls(probe_html(raw), "PPI", date(2026, 11, 10))
    assert stamp.isoformat() == "2026-11-10T08:30:00-05:00"
    assert "0.4 percent" in body
    assert "other data" not in body


def test_bls_missing_embargo_clock_fails_closed():
    raw = b"""<pre>November 10, 2026 PRODUCER PRICE INDEXES - OCTOBER 2026
    The Producer Price Index rose 0.4 percent.</pre>"""
    with pytest.raises(ValueError, match="CLOCK"):
        repair_bls(probe_html(raw), "PPI", date(2026, 11, 10))


def test_fed_alternate_vote_boundary():
    raw = b"""<h2>March 18, 2026</h2><h3>Federal Reserve issues FOMC statement</h3>
    <p>For release at 2:00 p.m. EDT</p><p>Economic activity expanded.</p>
    <p>The Committee maintained the federal funds rate.</p>
    <p>Voting in favor of this action were members.</p>
    <p>Voting against the action was a member.</p>
    <p>For media inquiries contact the office.</p>"""
    _, body, stamp, _ = repair_fed(probe_html(raw), date(2026, 3, 18))
    assert stamp.isoformat() == "2026-03-18T14:00:00-04:00"
    assert "Voting against" in body
    assert "media inquiries" not in body


def sample():
    packet = {"targets": [{"id": "M1", "symbol": "SPY"}],
              "sourcePassages": [{"id": "E1", "text": "source"}],
              "verifiedFacts": [{"id": "F1"}]}
    row = {"target_id": "M1", "evidence_id": "E1", "fact_ids": ["F1"],
           "economic_effect": "MIXED", "channel": "DISCOUNT_RATE",
           "mechanism": "Rates affect valuations", "counterargument": "Demand might weaken",
           "limitations": "Expectations unknown",
           "h1": {"direction": "ABSTAIN", "basis": "INSUFFICIENT_EVIDENCE", "reason": "Unresolved effects"},
           "h5": {"direction": "DOWN", "basis": "DIRECTIONAL_PRESSURE", "reason": "Discount rate pressure"}}
    return packet, row


def test_horizons_and_abstention_are_distinct():
    packet, row = sample()
    result = validate(packet, {"targets": [row]})
    assert [d["direction"] for d in result[0]["decisions"]] == ["ABSTAIN", "DOWN"]
    row["h1"]["direction"] = "NEUTRAL"
    with pytest.raises(ValueError, match="basis"):
        validate(packet, {"targets": [row]})


def test_missing_targets_and_numeric_free_text_rejected():
    packet, row = sample()
    with pytest.raises(ValueError, match="missing"):
        validate(packet, {"targets": []})
    row["mechanism"] = "Inflation is 3 percent"
    with pytest.raises(ValueError, match="numerical"):
        validate(packet, {"targets": [row]})


def test_abstention_does_not_improve_full_denominator():
    rows = [{"articleId": "a", "symbol": "SPY", "horizon": 1, "status": "SCORED",
             "entryDay": "2026-01-02", "exitDay": "2026-01-05",
             "baselinePrediction": "UP", "prediction": "ABSTAIN",
             "actualDirection": "UP", "relativeActualDirection": "DOWN"},
            {"articleId": "b", "symbol": "SPY", "horizon": 1, "status": "SCORED",
             "entryDay": "2026-01-05", "exitDay": "2026-01-06",
             "baselinePrediction": "NEUTRAL", "prediction": "DOWN",
             "actualDirection": "DOWN", "relativeActualDirection": "UP"}]
    metric = evaluate(rows)["H1:actualDirection"]
    assert metric["eligible"] == 2
    assert metric["fullDenominatorAccuracy"] == 0.5
    assert metric["conditionalAccuracy"] == 1
    assert metric["corrected"] == metric["regressed"] == 1


def test_ablation_isolates_facts_and_horizon():
    item = {"packet": {"title": "CPI", "publishedAt": "2026-01-01",
                       "sourcePassages": [{"id": "E1", "text": "source"}],
                       "targets": [{"id": "M1", "symbol": "SPY"}],
                       "verifiedFacts": [{"id": "F1"}]}, "originalBodyTruncated": False}
    control = ablation_input(item, "A_CONTROL")
    assert ablation_input(item, "B_FACTS") == {**control, "verifiedFacts": [{"id": "F1"}]}
    for arm in ("C_TRANSMISSION", "D_HORIZON", "E_UNCERTAINTY"):
        assert ablation_input(item, arm) == control
    assert "next few trading sessions" in ablation_prompt("A_CONTROL", None)
    assert "5 trading session(s)" in ablation_prompt("D_HORIZON", 5)
    with pytest.raises(ValueError):
        ablation_prompt("A_CONTROL", 1)


def test_ablation_omission_and_failure_distinct():
    target = {"id": "M1", "symbol": "SPY"}
    market = ablation_decisions([target], {"1": {"forecasts": [], "error": None},
                                           "5": {"forecasts": [], "error": "invalid"}})
    assert [d["direction"] for d in market[0]["decisions"]] == ["ABSTAIN", "FAILED"]
    shared = {"forecasts": [{"instrument": target, "direction": "DOWN"}], "error": None}
    market = ablation_decisions([target], {"shared": shared})
    assert [d["direction"] for d in market[0]["decisions"]] == ["DOWN", "DOWN"]


def test_compare_control_counts_abstentions_in_denominator():
    row = {"articleId": "a", "symbol": "SPY", "horizon": 1, "entryDay": "2026-01-02",
           "exitDay": "2026-01-05", "actualDirection": "UP", "relativeActualDirection": "DOWN"}
    control = [{**row, "prediction": "ABSTAIN"}]
    candidate = [{**row, "prediction": "UP"}]
    metric = compare_control(candidate, control)["H1:actualDirection"]
    assert metric["corrected"] == 1
    assert metric["eventsImproved"] == 1
    assert metric["regressed"] == 0
    with pytest.raises(ValueError):
        compare_control([], control)
