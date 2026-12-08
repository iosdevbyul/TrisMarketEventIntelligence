from datetime import date

from tris_market_event_intelligence.official_archive_market_cli import (
    bls_text,
    confusion,
    discover,
    fed_text,
    probe_html,
    release_date,
)


def test_discovery_filters_dates_kind_host_and_mutable_urls():
    raw = b"""<a href="/news.release/archives/cpi_11102026.htm">CPI</a>
    <a href="/news.release/archives/cpi_12092026.htm">Later</a>
    <a href="/news.release/cpi.nr0.htm">Current</a>
    <a href="https://example.com/news.release/archives/cpi_11102026.htm">Foreign</a>
    <a href="/news.release/archives/ppi_11102026.htm">Other</a>"""
    rows = discover("CPI", raw, date(2026, 1, 2), date(2026, 11, 25))
    assert len(rows) == 1
    assert rows[0]["date"] == "2026-11-10"
    assert release_date("CPI", rows[0]["url"] + "?x=1") is None


def test_fed_statement_preserves_vote_and_excludes_following_note():
    raw = b"""<h2>March 18, 2026</h2><h3>Federal Reserve issues FOMC statement</h3>
    <p>For release at 2:00 p.m. EDT</p><p>Economic activity expanded.</p>
    <p>The Committee maintained the federal funds rate.</p>
    <p>Voting for the monetary policy action were members.</p>
    <p>For media inquiries, contact the office.</p><p>Implementation Note</p>"""
    _, body, stamp, _ = fed_text(probe_html(raw), date(2026, 3, 18))
    assert stamp.isoformat() == "2026-03-18T14:00:00-04:00"
    assert "Voting for" in body
    assert "Implementation Note" not in body


def test_bls_embargo_clock_and_lead_scope():
    raw = b"""<pre>Transmission of material in this release is embargoed until
    8:30 a.m. (ET) Tuesday, November 10, 2026 USDL-26-1000
    CONSUMER PRICE INDEX - OCTOBER 2026
    Consumer prices increased 0.4 percent. Table A. Other values.</pre>"""
    _, body, stamp, _ = bls_text(probe_html(raw), "CPI", date(2026, 11, 10))
    assert stamp.isoformat() == "2026-11-10T08:30:00-05:00"
    assert "0.4 percent" in body
    assert "Other values" not in body


def test_confusion_distinguishes_absolute_relative_and_missing():
    rows = [{"horizon": 1, "status": "SCORED", "actualDirection": "DOWN",
             "relativeActualDirection": "UP", "prediction": "UP"},
            {"horizon": 5, "status": "PENDING"}]
    result = confusion(rows)
    assert result["H1:actualDirection"]["accuracy"] == 0
    assert result["H1:relativeActualDirection"]["accuracy"] == 1
    assert result["H5:actualDirection"]["accuracy"] is None
