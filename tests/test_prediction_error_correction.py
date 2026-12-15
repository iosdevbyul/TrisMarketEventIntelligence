"""Actual P1 failure regressions and source-only candidate contract."""
import json
from contextlib import contextmanager

import pytest

from tris_market_event_intelligence import prediction_error_correction_cli as p2

# Recorded in PR339 actual case 63. The annual observation rose, while the
# monthly observation fell. These are source values, not subsequent prices.
FACTS = [
    {"evidence_id": "F5", "metric": "OUTPUT_PRICE", "subject": "총산출물가지수",
     "period": "MONTHLY", "value": "0.1", "change": "DECREASE",
     "measurement_basis": "UNSPECIFIED", "quote": "총산출물가지수는 전월대비 0.1% 하락"},
    {"evidence_id": "F6", "metric": "OUTPUT_PRICE", "subject": "총산출물가지수",
     "period": "ANNUAL", "value": "14.7", "change": "INCREASE",
     "measurement_basis": "UNSPECIFIED", "quote": "전년동월대비 14.7% 상승"},
]
OPTIONS = [
    {"id": "M5", "name": "Korean KOSPI stocks", "market": "XKRX", "symbol": "^KS11",
     "benchmark": "^KQ11", "mappingKind": "MARKET_INDEX"},
    {"id": "M6", "name": "Korean KOSDAQ stocks", "market": "XKRX", "symbol": "^KQ11",
     "benchmark": "^KS11", "mappingKind": "MARKET_INDEX"},
]


def claim(fact, transmission):
    return {key: fact[key] for key in ("period", "change", "measurement_basis")} | {
        "fact_id": fact["evidence_id"], "transmission": transmission,
    }


def proposal():
    return {
        "instrument_id": "M5",
        "upside": claim(FACTS[0], "If selling prices pass through to buyers, costs can ease."),
        "downside": claim(FACTS[1], "Sustained higher output prices can pressure purchasers."),
        "economic_direction": "UNKNOWN", "economic_basis": "UNRESOLVED",
        "economic_reason": "Net exposure is uncertain.",
        "market_direction": "UP", "market_basis": "POSITIVE_DOMINANT",
        "market_reason": "If near-term cost relief dominates, expected margins may improve.",
    }


def bind(row, options=None):
    return p2.bind_corrected_answer({"candidates": [row]}, options or OPTIONS[:1], FACTS)


def test_actual_period_and_sign_failure_is_rejected_not_rewritten():
    row = proposal()
    row["downside"]["change"] = "DECREASE"
    economic, market, _ = bind(row)
    assert economic[0]["status"] == market[0]["status"] == "VALIDATION_FAILED"
    assert market[0]["error"] == "FACT_CHANGE_MISMATCH"
    assert market[0]["direction"] == "UNCERTAIN"
    row = proposal()
    row["downside"]["period"] = "MONTHLY"
    assert bind(row)[1][0]["error"] == "FACT_PERIOD_MISMATCH"


def test_actual_f5_f6_counterargument_cannot_bypass_structured_claims():
    row = proposal()
    row["downside"]["transmission"] = (
        "Decreasing output prices (F5, F6) suggest some downward pressure on final "
        "goods prices, which might offset some PPI effects."
    )
    assert bind(row)[1][0]["error"] == "UNSTRUCTURED_FACT_REFERENCE_OR_NUMBER"


@pytest.mark.parametrize("reason", [
    "Mixed trade data points to an uncertain near-term direction.",
    (
        "The data shows mixed signals: falling prices but rising volume. "
        "Without firm-level data, the net effect is unclear."
    ),
    (
        "The overall picture is mixed within the producer price data, suggesting no "
        "strong directional signal for the broader KOSDAQ sector based solely on this data."
    ),
])
def test_actual_uncertainty_as_neutral_is_rejected(reason):
    row = proposal()
    row.update(market_direction="NEUTRAL", market_basis="UNRESOLVED", market_reason=reason)
    assert bind(row)[1][0]["error"] == "DIRECTION_BASIS_MISMATCH"
    row["market_basis"] = "BOUNDED_REACTION"
    market = bind(row)[1][0]
    assert market["error"] == "NEUTRAL_WITHOUT_AFFIRMATIVE_BOUNDED_BASIS"
    assert market["rejected_direction"] == "NEUTRAL"


def test_legitimate_neutral_hypothesis_and_separate_directions_retained():
    row = proposal()
    row.update(
        economic_direction="NEGATIVE", economic_basis="NEGATIVE_DOMINANT",
        economic_reason="Purchaser cost pressure may outweigh relief for exposed businesses.",
        market_direction="NEUTRAL", market_basis="BOUNDED_REACTION",
        market_reason="If the near-term cost relief offsets persistent cost pressure, "
                      "a small net repricing is plausible.",
    )
    economic, market, _ = bind(row)
    assert economic[0]["model_net_direction_unverified"] == "NEGATIVE"
    assert market[0]["direction"] == "NEUTRAL"
    assert market[0]["status"] == "PROPOSED"
    assert economic[0]["magnitude"] is None
    row["upside"] = None
    assert bind(row)[1][0]["error"] == "NEUTRAL_WITHOUT_AFFIRMATIVE_BOUNDED_BASIS"


def test_unknown_is_not_neutral_and_positive_not_forbidden():
    row = proposal()
    economic, market, _ = bind(row)
    assert economic[0]["model_net_direction_unverified"] == "UNKNOWN"
    assert market[0]["direction"] == "UP"
    assert market[0]["upside"]["fact"]["value"] == "0.1"
    assert market[0]["downside"]["fact"]["value"] == "14.7"
    row.update(market_direction="UNCERTAIN", market_basis="UNRESOLVED",
               market_reason="Competing channels cannot be ranked.")
    assert bind(row)[1][0]["status"] == "ABSTAINED"


def test_missing_duplicate_and_unbound_targets_remain_in_denominator():
    row = proposal()
    unknown = {**row, "instrument_id": "INVENTED"}
    economics, market, diagnostics = p2.bind_corrected_answer(
        {"candidates": [row, row, unknown]}, OPTIONS, FACTS,
    )
    assert len(economics) == len(market) == 2
    assert [m["status"] for m in market] == ["VALIDATION_FAILED", "NO_PREDICTION"]
    assert market[0]["error"] == "DUPLICATE_TARGET"
    assert diagnostics == [{"error": "UNBOUND_INSTRUMENT"}]
    assert all(m["direction"] == "UNCERTAIN" for m in market)


def test_currency_basis_claim_cannot_be_changed():
    row = proposal()
    row["upside"]["measurement_basis"] = "KRW"
    assert bind(row)[1][0]["error"] == "FACT_MEASUREMENT_BASIS_MISMATCH"


def test_candidate_single_call_uses_source_only_and_keeps_fixed_targets(monkeypatch):
    seen = []

    @contextmanager
    def capture(*_):
        yield [{"model_digest": "approved"}]

    monkeypatch.setattr(p2, "capture_inference", capture)
    monkeypatch.setattr(p2, "approved_digest", lambda _: "approved")

    class Adapter:
        def chat(self, payload):
            seen.append(payload)
            return {"done_reason": "stop", "message": {
                "content": json.dumps({"candidates": [proposal()]}),
            }}

    article = {
        "articleId": 123, "bodySha256": "a" * 64, "rawSha256": "a" * 64,
        "packet": {"title": "Output prices", "source": "bok_all",
                   "publishedAt": "2026-01-01T09:00:00+09:00",
                   "horizons": [1, 5], "window": "existing H1/H5",
                   "facts": [{**f, "futureReturn": 0.2} for f in FACTS],
                   "instruments": OPTIONS, "actualDirection": "DOWN"},
    }
    economic, market = p2.infer_corrected_instrument_pilot(
        Adapter(), "gemma4:e2b", article, "b" * 64,
    )
    assert len(seen) == market["inferenceAttempts"] == 1
    packet = json.loads(seen[0]["messages"][1]["content"])
    assert packet["facts"] == FACTS
    assert "actualDirection" not in packet
    assert len(economic["candidates"]) == len(market["forecasts"]) == 2
    assert market["forecasts"][1]["status"] == "NO_PREDICTION"
    assert market["identity"]["planSha256"] == "b" * 64


def test_incomplete_call_does_not_drop_targets(monkeypatch):
    @contextmanager
    def capture(*_):
        yield [{"model_digest": "approved"}]

    monkeypatch.setattr(p2, "capture_inference", capture)
    monkeypatch.setattr(p2, "approved_digest", lambda _: "approved")

    class Adapter:
        def chat(self, payload):
            return {"done_reason": "length"}

    article = {
        "articleId": 123, "bodySha256": "a" * 64, "rawSha256": "a" * 64,
        "packet": {"title": "Output prices", "source": "bok_all",
                   "publishedAt": "2026-01-01T09:00:00+09:00",
                   "horizons": [1, 5], "window": "existing H1/H5",
                   "facts": FACTS, "instruments": OPTIONS},
    }
    _, market = p2.infer_corrected_instrument_pilot(Adapter(), "gemma4:e2b", article, "b" * 64)
    assert market["status"] == "FAILED"
    assert len(market["forecasts"]) == 2
    assert all(row["error"] == "INCOMPLETE_INFERENCE" for row in market["forecasts"])


def test_source_packet_requires_fixed_targets_and_windows():
    packet = {"title": "Test", "source": "bok_all", "publishedAt": "date",
              "horizons": [1, 5], "window": "existing", "facts": FACTS,
              "instruments": OPTIONS}
    with pytest.raises(ValueError, match="Duplicate precommitted"):
        p2.source_packet({**packet, "instruments": [OPTIONS[0], OPTIONS[0]]})
    with pytest.raises(ValueError, match="preserve H1/H5"):
        p2.source_packet({**packet, "horizons": [1, 20]})



def test_paired_metadata_excludes_protected_and_actual_exposed_ids():
    split = {
        "schemaVersion": "news_holdout_plan_v1",
        "testSetReservedForFinalIndependentEvaluation": True,
        "stockPricesUsed": False, "humanGoldValuesExposed": False,
        "items": [
            {"articleId": 123, "split": "VALIDATION", "textSha256": "a" * 64,
             "firstObservedAt": "2026-01-01T09:00:00+09:00"},
            {"articleId": 456, "split": "TEST"},
            {"articleId": 789, "split": "TRAIN"},
        ],
    }
    exposure = {
        "schemaVersion": "p2-exposure-index-v1",
        "reviewedHistoricalExposureInventory": True, "reviewReference": "local review",
        "articleIds": [321], "storyGroupIds": [9],
        "bodySha256s": ["b" * 64], "canonicalUrls": ["https://example.com/a?utm_source=x"],
    }
    allowed, excluded, families, bodies, urls = p2.metadata_inputs(split, exposure)
    assert set(allowed) == {123}
    assert {5, 63, 100, 60155, 456, 789, 321} <= excluded
    assert families == {9}
    assert bodies == {"b" * 64}
    assert urls == {"https://example.com/a"}
    with pytest.raises(ValueError, match="Reviewed source-only"):
        p2.metadata_inputs(split, {**exposure, "reviewedHistoricalExposureInventory": False})


def test_metadata_expands_exposure_without_article_body():
    import sqlite3

    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE articles(id INTEGER,url TEXT);
        CREATE TABLE story_members(article_id INTEGER,story_id INTEGER);
        CREATE TABLE article_full_text(article_id INTEGER,body_sha256 TEXT);
        INSERT INTO articles VALUES (5,'https://example.com/a'),
            (21,'https://example.com/b'), (22,'https://example.com/c'),
            (23,'https://example.com/d');
        INSERT INTO story_members VALUES (5,8),(21,8),(22,9),(23,10);
        INSERT INTO article_full_text VALUES (5,'hash-a'),(21,'hash-b'),
            (22,'hash-b'),(23,'hash-c');
    """)
    ids = {5}
    families, bodies, urls = set(), set(), set()
    p2.metadata_groups(db, ids, families, bodies, urls)
    assert ids == {5, 21, 22}
    assert families == {8, 9}
    db.close()


def test_pair_padding_preserves_missing_baseline_target():
    article = {
        "articleId": 123, "bodySha256": "a" * 64, "rawSha256": "b" * 64,
        "packet": {"instruments": OPTIONS},
    }
    plan = {"recordSha256": "c" * 64, "modelDigest": "approved"}
    record = {
        "identity": p2.pair_identity(article, plan), "inferenceAttempts": 1,
        "inferenceProvenance": [{"model_digest": "approved"}],
        "forecasts": [{"instrument": OPTIONS[0], "direction": "DOWN"}],
    }
    completed = p2.complete_market_record(record, article, plan)
    assert len(record["forecasts"]) == 1
    assert len(completed["forecasts"]) == 2
    assert completed["forecasts"][1]["direction"] == "UNCERTAIN"
    assert completed["forecasts"][1]["status"] == "NO_PREDICTION"
    with pytest.raises(ValueError, match="provenance"):
        p2.complete_market_record({**record, "inferenceProvenance": []}, article, plan)


def paired_example(prediction, actual, symbol, horizon=1):
    return {
        "articleId": 123, "symbol": symbol, "market": "XKRX",
        "source": "bok_all", "timing": p2.TIMING, "horizon": horizon,
        "prediction": prediction, "status": "SCORED",
        "actualDirection": actual, "relativeActualDirection": actual,
        "entryDay": "2026-01-02", "exitDay": "2026-01-05",
    }


def test_pair_accuracy_gain_from_abstention_alone_is_not_success():
    baseline = [paired_example("NEUTRAL", "UP", "^KS11"),
                paired_example("DOWN", "DOWN", "^KQ11")]
    candidate = [{**baseline[0], "prediction": "UNCERTAIN"}, baseline[1]]
    report = p2.compare_rows(baseline, candidate)
    assert report["baseline"]["overall"]["absolute"]["accuracy"] == 0.5
    assert report["candidate"]["overall"]["absolute"]["accuracy"] == 1.0
    assert report["candidate"]["overall"]["decided"] == 1
    assert report["developmentImprovementGatePassed"] is False
    assert report["independentImprovementEstablished"] is False


def test_pair_correct_counts_and_coverage_improve_on_identical_rows():
    baseline = [paired_example("NEUTRAL", "UP", "^KS11"),
                paired_example("DOWN", "DOWN", "^KQ11")]
    candidate = [{**baseline[0], "prediction": "UP"}, baseline[1]]
    report = p2.compare_rows(baseline, candidate)
    assert report["candidate"]["overall"]["absolute"]["correct"] == 2
    assert report["candidate"]["overall"]["absolute"]["balancedAccuracySupportedClasses"] == 1.0
    assert report["pairedOutcomes"]["H1:absolute"]["candidateOnly"] == 1
    assert report["developmentImprovementGatePassed"] is True
    with pytest.raises(ValueError, match="outcome mismatch"):
        p2.compare_rows(baseline, [{**candidate[0], "actualDirection": "DOWN"}, candidate[1]])


def test_pair_evaluation_cannot_read_prices_before_both_arms(tmp_path, monkeypatch):
    from tris_market_event_intelligence import source_integrity_research_cli as integrity

    def forbidden(*args, **kwargs):
        pytest.fail("Price read before sealed paired forecasts")

    monkeypatch.setattr(integrity, "score_pilot", forbidden)
    plan = {
        "recordSha256": "a" * 64, "selected": [{"articleId": 123}],
    }
    monkeypatch.setattr(p2, "checked_plan", lambda _: plan)
    with pytest.raises(ValueError, match="Missing or symlink"):
        p2.evaluate_pair(tmp_path, tmp_path / "prices.csv")



# Exact observed announcement excerpts from the failed 26-item preparation
# (operator log 2026-12-15). Whitespace reflects PDF extraction, not new data.
@pytest.mark.parametrize(("source", "expected"), [
    (
        "□ 11월 중 소비자심리지수(CCSI*)는 103.1로 전월 대비 2.3p 하락",
        [("CONSUMER_SENTIMENT", "MONTHLY", "2.3", "DECREASE", "INDEX_POINT", "103.1")],
    ),
    (
        ("□ 11월 중 전산업 기업심리지수(CBSI*)는 103.5로 전월에 비해 0.7p\n"
        "하락하였으나, 다음달 전망 CBSI는 102.0으로 전월에 비해 0.2p 상승\n"
        "□ 기업경기실사지수(BSI)와 소비자동향지수(CSI)를 합성한 11월 경제심리\n"
        "지수(ESI)는 99.9로 전월에 비해 0.9p 하락"),
        [
            ("BUSINESS_SENTIMENT", "MONTHLY", "0.7", "DECREASE", "INDEX_POINT", "103.5"),
            ("BUSINESS_SENTIMENT_OUTLOOK", "MONTHLY", "0.2", "INCREASE", "INDEX_POINT", "102.0"),
            ("ECONOMIC_SENTIMENT", "MONTHLY", "0.9", "DECREASE", "INDEX_POINT", "99.9"),
        ],
    ),
    (
        ("□ 금융통화위원회는 다음 통화정책방향 결정시까지 한국은행 기준금리를 현\n"
        "재의 3.00%수준에서 3.25%로상향 조정하여 통화정책을 운용하기로 하였\n"
        "다."),
        [("POLICY_RATE", "EVENT", "0.25", "INCREASE", "PERCENTAGE_POINT", "3.25")],
    ),
    (
        ("거주자의 카드(신용 + 체크 ) 해외 사용금액은\n"
        "66.3억달러로 전분기(2026년 2/4분기, 58.5억달러)에 비해 13.3% 증가*\n"
        "비거주자 의 카드 국내 사용금액 은 47.1억달러 로 전분기"
        "(2026년 2/4분기, 48.6억달러)에 비해 3.1% 감소"),
        [
            ("RESIDENT_OVERSEAS_CARD_SPENDING", "QUARTERLY", "13.3", "INCREASE", "PERCENT", "66.3"),
            ("NONRESIDENT_DOMESTIC_CARD_SPENDING", "QUARTERLY", "3.1", "DECREASE", "PERCENT", "47.1"),
        ],
    ),
    (
        "거주자외화예금은 1,570.3억달러로 전월말 대비 23.2억달러 증가",
        [("RESIDENT_FX_DEPOSITS", "MONTHLY", "23.2", "INCREASE", "USD_100M", "1570.3")],
    ),
    (
        "외화증권투자 잔액\n(시가 기준)은 5,706.4억달러로 3/4분기중 212.2억달러 증가(+3.9%)",
        [("FOREIGN_SECURITIES_HOLDINGS", "QUARTERLY", "212.2", "INCREASE", "USD_100M", "5706.4")],
    ),
    (
        ("소비자물가 상승률은 근원 품목 상승률이 확대되었으나 석유류 ·\n"
        "농축수산물 등 비근원 품목 상승률이 다소 둔화되면서 전월2.8%보다\n"
        "소폭 낮아진 2.7%를 나타내었음\n"
        "§근원물가의 경우 내구재와 개인서비스를 중심으로 전월2.8%보다 확대된\n"
        "2.9% 상승"),
        [
            ("CONSUMER_INFLATION_RATE", "MONTHLY", "0.1", "DECREASE", "PERCENTAGE_POINT", "2.7"),
            ("CORE_INFLATION_RATE", "MONTHLY", "0.1", "INCREASE", "PERCENTAGE_POINT", "2.9"),
        ],
    ),
    (
        "외환보유액은 4,492.6억달러로 전월\n말 대비 61.0억달러 증가",
        [("FX_RESERVES", "MONTHLY", "61.0", "INCREASE", "USD_100M", "4492.6")],
    ),
    (
        "한국은행은 2026년 12월중 5.7조원* 규모의 통화안정증권을 발행할 계획",
        [("MONETARY_STABILIZATION_BOND_ISSUANCE", "EVENT", None, "UNKNOWN", "KRW_TRILLION", "5.7")],
    ),
    (
        "통화스왑 연장 계약을 체결하였음\nㅇ 계약금액은 기존과 동일한 100억달러",
        [("BILATERAL_SWAP_LIMIT", "EVENT", "0", "UNCHANGED", "USD_100M", "100")],
    ),
])
def test_actual_failed_bok_observations_recovered(source, expected):
    facts = p2.official_bok_facts(source, "bok_all", "https://www.bok.or.kr/example")
    keys = ("metric", "period", "value", "change", "unit", "level")
    assert [tuple(f[k] for k in keys) for f in facts] == expected
    assert all(source[f["source_start"]:f["source_end"]] == f["quote"] for f in facts)
    assert all(p2.project_fact(f)["observation_kind"] for f in facts)
    assert p2.official_bok_facts(source, "bok_all", "https://bok.or.kr.example.com") == []


@pytest.mark.parametrize("source", [
    "□ 총 51편의 응모작 중 총 10편의 수상작을 선정하고 상장과 상금을 수여하였음",
    "부의장(Vice-Chair)직을 맡게 되어 2027년 1월 1일부터 임기(2년)를 시작할 예정",
    ("금융통화위원회는 다음 통화정책방향 결정시까지 한국은행 기준금리를 "
    "현재의 3.25%수준에서 3.00%로상향 조정하여 통화정책을 운용하기로 하였다."),
    ("외화증권투자 잔액(시가 기준)은 5,706.4억달러로 "
    "3/4분기중 212.2억달러 증가(-3.9%)"),
])
def test_no_invented_observations_from_notices_or_inconsistent_source(source):
    assert p2.official_bok_facts(source, "bok_all", "https://www.bok.or.kr/example") == []


def test_recovered_fact_keeps_rate_and_level_semantics_in_both_arms():
    source = (
        "소비자물가 상승률은 전월2.8%보다 소폭 낮아진 2.7%를 나타내었음"
    )
    facts = p2.official_bok_facts(source, "bok_all", "https://www.bok.or.kr/example")
    fact = facts[0]
    assert fact["observation_kind"] == "CHANGE_IN_REPORTED_INFLATION_RATE"
    assert fact["previous_level"] == "2.8"
    assert fact["level"] == "2.7"
    assert fact["unit"] == "PERCENTAGE_POINT"
    packet = {
        "title": "물가상황점검", "source": "bok_all",
        "publishedAt": "2026-12-02T00:00:00+00:00",
        "facts": [p2.project_fact(fact)], "instruments": OPTIONS,
        "horizons": [1, 5], "window": p2.WINDOW,
    }
    assert p2.source_packet(packet)["facts"] == packet["facts"]
    channel = p2.Channel.model_validate(
        claim(fact, "Slower inflation may ease expected tightening.")
    )
    assert p2.bind_channel(channel, {fact["evidence_id"]: fact}, OPTIONS[0])["fact"] == packet["facts"][0]


def repaired_proposal():
    row = proposal()
    for key in ("instrument_id", "economic_direction", "market_direction"):
        row.pop(key)
    row["market_confidence"] = "LOW"
    return row


def test_repair_keeps_low_confidence_supported_direction_and_unknown_economics():
    economic, market = p2.bind_repaired_proposal(repaired_proposal(), OPTIONS[0], FACTS)
    assert economic["model_net_direction_unverified"] == "UNKNOWN"
    assert market["direction"] == "UP"
    assert market["confidence_unverified"] == "LOW"


@pytest.mark.parametrize("reason", [
    "The impact of decreased consumer sentiment on the KOSPI index direction is uncertain.",
    "The conflicting sentiment data does not provide a clear market direction.",
    "No defensible evidence for market direction.",
    "No clear directional signal from the provided spending data.",
    "No specific market direction is evident from the provided data.",
    "No specific market direction is established from the provided data.",
    "Unclear how the divergence between consumer and core inflation will affect market sentiment.",
])
def test_actual_v2_abstention_reasons_are_not_forced_into_direction(reason):
    row = repaired_proposal()
    row.update(market_basis="UNRESOLVED", market_reason=reason, market_confidence="NONE")
    _, market = p2.bind_repaired_proposal(row, OPTIONS[0], FACTS)
    assert market["direction"] == "UNCERTAIN"
    assert market["status"] == "ABSTAINED"


def test_repair_has_no_redundant_direction_or_variable_target_list():
    schema = p2.repaired_schema(FACTS)
    assert "market_direction" not in schema["properties"]
    assert "economic_direction" not in schema["properties"]
    assert "instrument_id" not in schema["properties"]
    assert "candidates" not in schema["properties"]
    assert schema["properties"]["market_confidence"]["enum"] == ["LOW", "MEDIUM", "HIGH", "NONE"]


def test_repair_still_rejects_source_sign_mismatch():
    row = repaired_proposal()
    row["downside"]["change"] = "DECREASE"
    with pytest.raises(ValueError, match="FACT_CHANGE_MISMATCH"):
        p2.bind_repaired_proposal(row, OPTIONS[0], FACTS)


def test_repair_retains_neutral_guard_and_correct_down_counterargument():
    row = repaired_proposal()
    row.update(market_basis="BOUNDED_REACTION", market_reason="Unclear net effect.")
    assert p2.bind_repaired_proposal(row, OPTIONS[0], FACTS)[1]["status"] == "VALIDATION_FAILED"
    row.update(market_basis="NEGATIVE_DOMINANT",
               market_reason="Persistent higher purchaser costs may dominate near-term relief.")
    market = p2.bind_repaired_proposal(row, OPTIONS[0], FACTS)[1]
    assert market["direction"] == "DOWN"
    assert market["counterargument"] == row["upside"]["transmission"]


def test_repair_single_target_checkpoint_avoids_missing_second_instrument(tmp_path, monkeypatch):
    seen = []

    @contextmanager
    def capture(*_):
        yield [{"model_digest": "approved"}]

    monkeypatch.setattr(p2, "capture_inference", capture)
    monkeypatch.setattr(p2, "approved_digest", lambda _: "approved")

    class Adapter:
        def chat(self, payload):
            seen.append(json.loads(payload["messages"][1]["content"]))
            return {"done_reason": "stop", "message": {"content": json.dumps(repaired_proposal())}}

    article = {
        "articleId": 123, "bodySha256": "a" * 64, "rawSha256": "b" * 64,
        "packet": {"title": "Output prices", "source": "bok_all",
                   "publishedAt": "2026-01-01T09:00:00+09:00",
                   "horizons": [1, 5], "window": p2.WINDOW,
                   "facts": FACTS, "instruments": OPTIONS},
    }
    plan = {"recordSha256": "c" * 64, "modelDigest": "approved", "model": "gemma4:e2b"}
    _, market, calls = p2.repaired_records(Adapter(), plan, article, tmp_path)
    assert calls == 2
    assert [len(packet["instruments"]) for packet in seen] == [1, 1]
    assert [f["direction"] for f in market["forecasts"]] == ["UP", "UP"]
    _, resumed, calls = p2.repaired_records(Adapter(), plan, article, tmp_path)
    assert calls == 0
    assert resumed == market



def grounded_proposal():
    row = repaired_proposal()
    row.pop("market_basis")
    row.pop("market_confidence")
    row["market_assessment"] = "UP_LOW"
    return row


def test_grounded_assessment_cannot_repeat_confidence_without_lean_failure():
    schema = p2.grounded_schema(FACTS)
    assert "market_basis" not in schema["properties"]
    assert "market_confidence" not in schema["properties"]
    row = grounded_proposal()
    _, market = p2.bind_grounded_proposal(row, OPTIONS[0], FACTS)
    assert market["direction"] == "UP"
    assert market["confidence_unverified"] == "LOW"
    row["market_assessment"] = "UNRESOLVED"
    _, market = p2.bind_grounded_proposal(row, OPTIONS[0], FACTS)
    assert market["direction"] == "UNCERTAIN"
    assert market["status"] == "ABSTAINED"


@pytest.mark.parametrize(("metric", "actual_response"), [
    ("RESIDENT_FX_DEPOSITS",
     "An increase in resident foreign currency deposits suggests a positive inflow of foreign currency into the domestic economy, which could support the value of the instrument."),
    ("FOREIGN_SECURITIES_HOLDINGS",
     "Increased foreign securities holdings suggest foreign investors are actively investing in the market, which can provide a positive inflow of capital."),
    ("FX_RESERVES",
     "An increase in foreign exchange reserves suggests a strengthening of the currency, which could positively impact the value of Korean KOSPI stocks."),
    ("MONETARY_STABILIZATION_BOND_ISSUANCE",
     "The planned issuance of a large-scale monetary stabilization bond suggests an injection of liquidity into the market, which could support asset prices. This is a direct effect of the planned issuance."),
    ("RESIDENT_OVERSEAS_CARD_SPENDING",
     "The growth in resident overseas spending is a stronger signal than the decline in non-resident domestic spending, suggesting a positive flow of funds related to domestic economic activity."),
    ("BILATERAL_SWAP_LIMIT",
     "The fact that the bilateral swap limit was not drawn upon indicates that the current financial arrangement is stable, limiting downside risk from immediate liquidity stress."),
])
def test_actual_v3_misinterpreted_observation_rejected(metric, actual_response):
    # Exact prose from the operator's sealed v3 responses. No actual return
    # labels in this regression; the old binder accepted these claims.
    facts = [{**FACTS[0], "metric": metric}, FACTS[1]]
    row = grounded_proposal()
    row["upside"]["transmission"] = actual_response
    with pytest.raises(ValueError, match="UNSUPPORTED_OBSERVATION_" + metric):
        p2.bind_grounded_proposal(row, OPTIONS[0], facts)
    assert p2.grounding_notes(facts)[0]["fact_id"] == FACTS[0]["evidence_id"]


@pytest.mark.parametrize("actual_response", [
    "A decline in consumer sentiment suggests potential future spending moderation, which could temper corporate earnings expectations, leading to a positive impact on the market index.",
    "A decline in consumer sentiment suggests potential future spending reductions, which could negatively impact the valuation of Korean KOSDAQ stocks.",
])
def test_actual_v3_adverse_earnings_path_cannot_be_upside(actual_response):
    row = grounded_proposal()
    row["upside"]["transmission"] = actual_response
    with pytest.raises(ValueError, match="UPSIDE_CONTAINS_ADVERSE_VALUATION_PATH"):
        p2.bind_grounded_proposal(row, OPTIONS[0], FACTS)


def test_grounded_conditional_channel_not_a_fixed_indicator_sign():
    facts = [{**FACTS[0], "metric": "FX_RESERVES"}, FACTS[1]]
    row = grounded_proposal()
    row["upside"]["transmission"] = (
        "If reserve adequacy eases funding stress, risk premiums may decline."
    )
    row["market_reason"] = "Reduced funding risk could support valuations."
    assert p2.bind_grounded_proposal(row, OPTIONS[0], facts)[1]["direction"] == "UP"
    row["market_assessment"] = "DOWN_LOW"
    row["market_reason"] = "Persistent price pressure could dominate the potential buffer effect."
    assert p2.bind_grounded_proposal(row, OPTIONS[0], facts)[1]["direction"] == "DOWN"
    row["market_assessment"] = "NEUTRAL_LOW"
    row["market_reason"] = "The opposing valuation effects could offset each other."
    assert p2.bind_grounded_proposal(row, OPTIONS[0], facts)[1]["direction"] == "NEUTRAL"
    row["market_reason"] = "The net effect is unclear."
    assert p2.bind_grounded_proposal(row, OPTIONS[0], facts)[1]["status"] == "VALIDATION_FAILED"


def test_grounded_retry_is_bounded_and_retains_actual_rejected_response(tmp_path, monkeypatch):
    seen = []

    @contextmanager
    def capture(*_):
        yield [{"model_digest": "approved"}]

    monkeypatch.setattr(p2, "capture_inference", capture)
    monkeypatch.setattr(p2, "approved_digest", lambda _: "approved")

    invalid = grounded_proposal()
    invalid["upside"]["transmission"] = (
        "An increase in foreign exchange reserves suggests a strengthening of the currency."
    )
    corrected = grounded_proposal()
    corrected["market_assessment"] = "UNRESOLVED"
    corrected["market_reason"] = "Neither conditional mechanism can be ranked."

    class Adapter:
        def chat(self, payload):
            packet = json.loads(payload["messages"][1]["content"])
            seen.append(packet)
            answer = corrected if "validationFeedback" in packet else invalid
            return {"done_reason": "stop", "message": {"content": json.dumps(answer)}}

    article = {
        "articleId": 123, "bodySha256": "a" * 64, "rawSha256": "b" * 64,
        "packet": {"title": "Reserves", "source": "bok_all",
                   "publishedAt": "2026-01-01T09:00:00+09:00",
                   "horizons": [1, 5], "window": p2.WINDOW,
                   "facts": [{**FACTS[0], "metric": "FX_RESERVES", "futureReturn": 1.0}, FACTS[1]],
                   "instruments": OPTIONS[:1], "actualDirection": "DOWN"},
    }
    plan = {"recordSha256": "c" * 64, "modelDigest": "approved", "model": "gemma4:e2b"}
    _, market, calls = p2.repaired_records(
        Adapter(), plan, article, tmp_path, method=p2.REPAIR_VERSION,
    )
    assert calls == 2
    assert market["forecasts"][0]["status"] == "ABSTAINED"
    assert seen[1]["validationFeedback"]["marketError"] == "UNSUPPORTED_OBSERVATION_FX_RESERVES"
    assert all("actualDirection" not in p and "futureReturn" not in p["facts"][0] for p in seen)
    checkpoint = p2.engine.read(tmp_path / "repair-targets" / "123-M5.json")
    assert json.loads(checkpoint["attempts"][0]["rawResponse"]) == invalid
    assert checkpoint["inferenceAttempts"] == 2
    _, resumed, calls = p2.repaired_records(
        Adapter(), plan, article, tmp_path, method=p2.REPAIR_VERSION,
    )
    assert calls == 0
    assert resumed == market



def actual_rate_fact():
    return {
        **FACTS[0], "metric": "POLICY_RATE", "period": "EVENT", "change": "INCREASE",
        "value": "0.25", "unit": "PERCENTAGE_POINT", "level": "3.25",
        "previous_level": "3.00", "level_unit": "PERCENT",
    }


def test_exact_rate_numbers_are_not_unsupported_source_claims():
    fact = actual_rate_fact()
    p2.check_exact_source_reference(
        "The policy rate was increased from 3.00% to 3.25%. Higher funding costs may weigh on valuations.",
        [fact],
    )
    for text in ("The rate rose to 3.50%.", "The rate rose to 0.25%.",
                 "The rate rose by 3.25 percentage points.", "F2 supports a lean."):
        with pytest.raises(ValueError):
            p2.check_exact_source_reference(text, [fact])


def test_actual_v4_missing_channel_does_not_become_prediction():
    raw = {
        "upside": None, "downside": None, "economic_basis": "NEGATIVE_DOMINANT",
        "economic_reason": "The policy rate was increased from 3.00% to 3.25% by the Monetary Policy Committee until the next policy direction decision. Higher funding costs or discount rates can depress valuations all else equal.",
        "market_assessment": "DOWN_LOW",
        "market_reason": "The primary channel is the policy rate hike, which increases funding costs and discount rates, which can depress valuations. There is no opposing channel provided to offset this effect.",
    }
    record = {"attempts": [{"doneReason": "stop", "rawResponse": json.dumps(raw)}]}
    _, market = p2.offline_rebind_target(record, OPTIONS[0], [actual_rate_fact()])
    assert market["direction"] == "UNCERTAIN"
    assert market["error"] == "NEGATIVE_WITHOUT_SOURCE_CHANNEL"


def test_actual_v4_placeholder_channel_is_not_mechanism():
    fact = actual_rate_fact()
    raw = {
        "upside": claim(fact, "POLICY_RATE_INCREASE"),
        "downside": claim(fact, "POLICY_RATE_INCREASE"),
        "economic_basis": "BOUNDED_REACTION",
        "economic_reason": "A decided change in policy rate.",
        "market_assessment": "DOWN_LOW",
        "market_reason": "The policy rate was increased to 3.25% by the Monetary Policy Committee, which can depress valuations due to higher funding costs or discount rates.",
    }
    record = {"attempts": [{"doneReason": "stop", "rawResponse": json.dumps(raw)}]}
    assert p2.offline_rebind_target(record, OPTIONS[0], [fact])[1]["error"] == "NO_ECONOMIC_TRANSMISSION"


def test_offline_rebind_accepts_only_already_selected_supported_lean():
    fact = actual_rate_fact()
    raw = {
        "upside": None, "downside": claim(fact, "Higher discount rates could depress valuations."),
        "economic_basis": "NEGATIVE_DOMINANT",
        "economic_reason": "The rate rose from 3.00% to 3.25%. Higher funding costs could pressure earnings.",
        "market_assessment": "DOWN_LOW",
        "market_reason": "The rate rose to 3.25%. Higher discount rates could depress valuations.",
    }
    record = {"attempts": [{"doneReason": "stop", "rawResponse": json.dumps(raw)}]}
    _, old_market = p2.bind_grounded_proposal(raw, OPTIONS[0], [fact])
    assert old_market["direction"] == "UNCERTAIN"
    _, market = p2.offline_rebind_target(record, OPTIONS[0], [fact])
    assert market["direction"] == "DOWN"
    assert market["status"] == "PROPOSED"
    # No picking the earlier valid answer after a genuinely unresolved final answer.
    raw.update(market_assessment="UNRESOLVED", market_reason="The market effect cannot be ranked.")
    record["attempts"].append({"doneReason": "stop", "rawResponse": json.dumps(raw)})
    assert p2.offline_rebind_target(record, OPTIONS[0], [fact])[1]["direction"] == "UNCERTAIN"


def test_exact_numeric_check_does_not_admit_wrong_currency_scale():
    fact = {**FACTS[0], "unit": "USD_100M", "value": "212.2"}
    with pytest.raises(ValueError):
        p2.check_exact_source_reference("Holdings rose by $212.2 billion.", [fact])
