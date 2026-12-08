import sqlite3

from tris_market_event_intelligence.source_integrity_research_cli import (
    census,
    compare_item,
    exact_version,
    extraction_metrics,
    indicators,
    market_exposure,
    publisher_profiles,
    sample_plan,
    sha,
    stored_html,
    structure,
    tables,
    validate_candidate,
)


def create_db():
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE articles(id INTEGER PRIMARY KEY,source TEXT,title TEXT,url TEXT);
        CREATE TABLE article_full_text(article_id INTEGER PRIMARY KEY,status TEXT,sparse_pages TEXT,
            body TEXT,body_sha256 TEXT,raw_sha256 TEXT,raw_payload BLOB,format TEXT,observed_at TEXT);
        CREATE TABLE media_body_versions(article_id INTEGER,body TEXT,body_sha256 TEXT,
            raw_sha256 TEXT,raw_payload BLOB,format TEXT,observed_at TEXT);
        CREATE TABLE automatic_news_analyses(article_id INTEGER,body_sha256 TEXT,status TEXT);
    """)
    return db


def add(db, article, body, raw, body_hash=None, raw_hash=None):
    db.execute("INSERT INTO articles VALUES (?,?,?,?)",
               (article, "publisher", "Title", "https://example.org/article"))
    body_hash = body_hash or sha(body.encode())
    raw_hash = raw_hash or sha(raw)
    db.execute("INSERT INTO article_full_text VALUES (?,?,?,?,?,?,?,?,?)",
               (article, "COMPLETE", "[]", body, body_hash, raw_hash, raw, "HTML", "2026-12-01"))
    return body_hash


def test_census_all_articles_and_hashes_without_writes():
    db = create_db()
    flagged = add(db, 1, "본문 함께 보면 좋은 기사 다른 제목", b"<article>original</article>")
    add(db, 2, "A real announcement", b"html", raw_hash="bad")
    add(db, 3, "Corrupt body", b"html", body_hash="bad")
    db.execute("INSERT INTO articles VALUES (4,'publisher','Missing','https://example.org/4')")
    db.execute("INSERT INTO automatic_news_analyses VALUES (1,?,'COMPLETED')", (flagged,))
    db.execute("INSERT INTO automatic_news_analyses VALUES (1,'archived','COMPLETED')")
    db.commit()
    before = list(db.iterdump())
    db.execute("PRAGMA query_only=ON")
    report = census(db, tables(db))
    assert report["counts"]["articles"] == 4
    assert report["counts"]["VERIFIED_BODY"] == 2
    assert report["counts"]["MARKER_FLAGGED"] == 1
    assert report["counts"]["NO_MARKER_NOT_VERIFIED"] == 1
    assert report["counts"]["RAW_HASH_MISMATCH"] == 1
    assert report["counts"]["BODY_HASH_MISMATCH"] == 1
    assert report["counts"]["capture:NO_CAPTURE"] == 1
    assert report["counts"]["flaggedWithVerifiedOriginalHTML"] == 1
    assert report["counts"]["flaggedCompletedAutomaticAnalysis"] == 1
    assert report["completedAutomaticAnalysisVersionsNotCurrent"] == 1
    assert report["markerFlaggedRateAmongVerifiedBodies"] == .5
    assert list(db.iterdump()) == before
    db.close()


def test_exact_archived_version_not_replaced_with_current():
    db = create_db()
    add(db, 1, "Clean looking newer body", b"new")
    old = "Old body 관련 뉴스"
    old_hash = sha(old.encode())
    for raw in (b"first", b"second"):
        db.execute("INSERT INTO media_body_versions VALUES (?,?,?,?,?,?,?)",
                   (1, old, old_hash, sha(raw), raw, "HTML", "2026-11-30"))
    record = exact_version(db, tables(db), 1, old_hash)
    assert record["status"] == "EXACT_BODY_FOUND"
    assert record["markerStatus"] == "MARKER_FLAGGED"
    assert record["verifiedHTMLVariants"] == 2
    assert record["rawVariantAmbiguous"] is True
    assert exact_version(db, tables(db), 1, "missing")["status"] == "EXACT_BODY_NOT_FOUND"
    db.close()


def test_marker_screen_not_general_economic_keyword_filter():
    assert not indicators("The advertising sector and interest rates rose.")
    assert not indicators("광고 매출과 소비자물가가 상승했다.")
    assert set(indicators("본문 ADVERTISEMENT 관련 뉴스 1 기사 스크랩")) == {
        "ADVERTISEMENT", "RELATED_CONTENT", "SUBSCRIPTION_UI",
    }


def test_market_exposure_keeps_original_pairs_and_unscored_horizons():
    db = create_db()
    body = "본문 함께 보면 좋은 기사"
    body_hash = add(db, 1, body, b"html")
    binding = {"articleId": 1, "bodySha256": body_hash, "forecastSha256": "forecast",
               "source": "publisher", "packetFlaggedPassages": {"E1": indicators(body)}}
    rows = []
    for h in (1, 5):
        for label in ("actualDirection", "relativeActualDirection"):
            rows.append({"forecastSha256": "forecast", "articleId": 1, "instrumentId": "M1",
                         "horizon": h, "label": label, "market": "XNYS", "symbol": "ABC",
                         "mappingKind": "MARKET_INDEX", "gate": "ABSTAIN",
                         "A": {"prediction": "UP", "probabilities": {"UP": 1}},
                         "observation": {"actualDirection": "DOWN", "relativeActualDirection": "UP",
                                         "entryDay": "2026-12-01", "exitDay": "2026-12-02"}
                         if h == 1 else None, "baselineScored": h == 1})
    inputs = {"bindings": {("forecast", 1): binding}, "rows": rows, "reviews": [],
              "p1ReportSha256": "p1", "p2ReportSha256": "p2"}
    result = market_exposure(db, tables(db), inputs)
    absolute = result["metrics"]["1:actualDirection"]["all"]
    relative = result["metrics"]["1:relativeActualDirection"]["all"]
    assert absolute["baselineScored"] == 1 and absolute["withheldWrong"] == 1
    assert relative["baselineCorrect"] == 1 and relative["withheldCorrect"] == 1
    assert result["metrics"]["5:actualDirection"]["all"]["baselineUnscored"] == 1
    assert result["packetFlaggedArticles"] == 1
    assert result["exactVersionCounts"] == {"EXACT_BODY_FOUND": 1}
    db.close()


def test_offline_extraction_exact_raw_and_no_text_counted():
    db = create_db()
    raw = b"<html><article><p>Revenue rose 10%.</p></article></html>"
    original = "Revenue rose 10%. Related news 20%"
    body_hash = add(db, 1, original, raw)
    item = {"articleId": 1, "bodySha256": body_hash, "rawSha256": sha(raw),
            "observedAt": "2026-12-01", "source": "publisher",
            "markerStatus": "MARKER_FLAGGED", "ineligibleReason": None}
    calls = []

    def extractor(payload, **kwargs):
        assert payload == raw
        assert kwargs["include_comments"] is False and kwargs["include_tables"] is True
        calls.append(kwargs["favor_precision"])
        return None if kwargs["favor_precision"] else "Revenue rose 10%."

    result = compare_item(db, tables(db), item, extractor)
    assert calls == [False, True]
    assert result["arms"]["stored"]["bodySha256"] == body_hash
    assert result["arms"]["trafilatura_default"]["markerStatus"] == "NO_MARKER_NOT_VERIFIED"
    assert result["arms"]["trafilatura_precision"]["status"] == "NO_TEXT"
    assert result["semanticCompletenessVerified"] is False
    metrics = extraction_metrics([result])
    assert metrics["arms"]["trafilatura_default"]["flaggedToNoMarker"] == 1
    assert metrics["arms"]["trafilatura_precision"]["noTextOrError"] == 1
    assert stored_html(db, tables(db), {**item, "rawSha256": "wrong"}) is None
    db.close()


def test_sample_prefers_original_forecast_version_and_never_guesses_ambiguous_raw():
    db = create_db()
    original = "Old body 관련 뉴스"
    raw = b"<article>old</article>"
    old_hash = add(db, 1, original, raw)
    snapshot = census(db, tables(db))
    version = exact_version(db, tables(db), 1, old_hash)
    binding = {"articleId": 1, "bodySha256": old_hash, "forecastSha256": "forecast"}
    report = {"collection": snapshot, "marketExposure": {
        "versions": [version], "bindings": [binding]}}
    plan = sample_plan(report)
    assert len(plan) == 1
    assert plan[0]["selection"] == "EXACT_FORECAST_VERSION"
    assert plan[0]["rawSha256"] == sha(raw)
    version["rawVariantAmbiguous"] = True
    assert sample_plan(report)[0]["ineligibleReason"] == "AMBIGUOUS_RAW_VARIANTS"
    assert sample_plan(report)[0]["rawSha256"] is None
    db.close()


def test_offline_extraction_recovers_archive_after_current_body_changes():
    db = create_db()
    old = "Old source related news"
    raw = b"<article>Old source</article>"
    old_hash = sha(old.encode())
    add(db, 1, "New current body", b"new")
    db.execute("INSERT INTO media_body_versions VALUES (?,?,?,?,?,?,?)",
               (1, old, old_hash, sha(raw), raw, "HTML", "2026-11-30"))
    item = {"articleId": 1, "bodySha256": old_hash, "rawSha256": sha(raw),
            "observedAt": "2026-11-30", "ineligibleReason": None}
    recovered = stored_html(db, tables(db), item)
    assert recovered is not None
    assert recovered[0] == old and recovered[1] == raw and recovered[3] == "media_body_versions"
    db.close()


def test_structure_uses_title_matched_article_body_not_unrelated_jsonld():
    raw = b"""<html><head><meta property="og:title" content="Quarterly results">
      <script type="application/ld+json">
        {"@graph":[
          {"@type":"NewsArticle","headline":"Other article","articleBody":"Other 90%"},
          {"@type":"NewsArticle","headline":"Quarterly results","articleBody":"Revenue rose 10%."}
        ]}
      </script></head><body><article><div itemprop="articleBody">
      <p>Revenue rose 10%.</p><aside>Related news 90%</aside>
      <div class="related-news">Other 90%</div></div></article></body></html>"""
    probe = structure(raw, "Quarterly results", "publisher", "https://example.org/a")
    assert probe["titleMatchedInHTML"] is True
    assert len(probe["references"]) == 1
    assert probe["references"][0]["body"] == "Revenue rose 10%."
    region = next(r for r in probe["regions"] if "itemprop=articleBody" in r["selectors"])
    assert region["body"] == "Revenue rose 10%."
    valid = validate_candidate(region["body"], probe)
    assert valid["status"] == "STRUCTURAL_AGREEMENT_REVIEW_REQUIRED"
    assert valid["referenceNumericRecall"] == 1
    assert valid["approvedForTraining"] is False
    wrong = validate_candidate("Revenue rose 90%.", probe)
    assert wrong["status"] == "REVIEW_REQUIRED"
    assert wrong["missingReferenceNumbers"] == {"10%": 1}
    assert wrong["extraCandidateNumbers"] == {"90%": 1}


def test_structure_rejects_ambiguous_references_and_no_title_match():
    raw = b"""<html><head><script type="application/ld+json">
      [{"@type":"NewsArticle","headline":"Title","articleBody":"Revenue 10%."},
       {"@type":"NewsArticle","headline":"Title","articleBody":"Revenue 20%."}]
      </script></head><body><article>Revenue 10%.</article></body></html>"""
    probe = structure(raw, "Title", "publisher", "https://example.org/a")
    assert len(probe["references"]) == 2
    result = validate_candidate("Revenue 10%.", probe)
    assert "NO_UNIQUE_TITLE_MATCHED_BODY_REFERENCE" in result["issues"]
    assert result["approvedForTraining"] is False
    other = structure(raw, "Different", "publisher", "https://example.org/a")
    assert "TITLE_IDENTITY_UNCONFIRMED" in validate_candidate("Revenue 10%.", other)["issues"]


def test_structure_keeps_table_and_unrelated_advertising_business_text():
    raw = b"""<article><div class="article-body"><p>Advertising revenue rose.</p>
      <table><tr><td>Revenue</td><td>10%</td></tr></table>
      <div class="ad-banner">Advertisement</div></div></article>"""
    probe = structure(raw, "Title", "publisher", "https://example.org/a")
    region = next(r for r in probe["regions"] if "class=article-body" in r["selectors"])
    assert "Advertising revenue rose." in region["body"]
    assert "Revenue 10%" in region["body"]
    assert "Advertisement" not in region["body"]
    assert validate_candidate(region["body"], probe)["status"] == "REVIEW_REQUIRED"


def test_publisher_profiles_count_selector_once_per_article_not_region():
    raw = b"""<h1>Title</h1><script type="application/ld+json">
      {"@type":"NewsArticle","headline":"Title","articleBody":"Revenue 10%."}
      </script><article><div class="article-body">Revenue 10%.</div></article>
      <div class="article-body">Revenue 10%.</div>"""
    probe = structure(raw, "Title", "publisher", "https://example.org/a")
    candidates = [{"arm": "dom_region", "regionIndex": i,
                   "validation": validate_candidate(r["body"], probe)}
                  for i, r in enumerate(probe["regions"])]
    profile = publisher_profiles([{"source": "publisher", "status": "STRUCTURE_INSPECTED",
                                   "probe": probe, "candidates": candidates}])["publisher"]
    assert profile["observedSelectors"]["class=article-body"]["articlesObserved"] == 1
    assert profile["observedSelectors"]["class=article-body"]["articlesWithStructuralAgreement"] == 1
    assert profile["approvedSelector"] is None
