"""Conservative content screening. Admission is not semantic verification."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

POLICY = "content_quality_v2"
_BLOCK = re.compile(
    r"^(?:close|loading|advertisement|subscribe|sign in|log in|"
    r"not enough text|summary only|only a title|read more|watch the video|"
    r"click here|access denied|page not found|enable javascript|"
    r"로그인|광고|자세히 보기|영상에서 확인하세요)[.!\s]*$", re.IGNORECASE,
)
_ACCESS = re.compile(
    r"^(?:please (?:sign in|log in|subscribe|enable javascript)|"
    r"subscribe to (?:read|continue)|sign in to (?:read|continue)|"
    r"access to this (?:page|article) is denied|로그인 후|구독 후)", re.IGNORECASE,
)


# ZDNet's flattened article view has a dedicated heading and four consecutive
# headline + YYYY.MM.DD entries. A bare "related article" mention is not a rail.
_ZDNET_RAIL = re.compile(r"(?<!\S)관련기사(?=\s)")
_ZDNET_DATE = re.compile(r"(?<!\S)((?:19|20)[0-9]{2}\.[0-9]{2}\.[0-9]{2})(?=\s|$)")
_PROSE_BREAK = re.compile(r"\n\s*\n|(?<!\.)\.(?!\.)\s+\S")


def _zdnet_rail_end(body: str, start: int) -> int | None:
    position = start
    for _ in range(4):
        stamp = _ZDNET_DATE.search(body, position, position + 180)
        if stamp is None or (stamp.end() < len(body) and not body[stamp.end()].isspace()):
            return None
        headline = body[position:stamp.start()].strip()
        if (not any(char.isalpha() for char in headline)
                or _PROSE_BREAK.search(headline) or _ZDNET_RAIL.search(headline)):
            return None
        try:
            date.fromisoformat(stamp[1].replace(".", "-"))
        except ValueError:
            return None
        position = stamp.end()
    return position


# Hankyung's flattened footer is a numbered card rail, bounded by ad labels.
# Each observed card has a clipped blurb and a separate publication timestamp.
_HANKYUNG_ARTICLE = re.compile(r"/article/[0-9]+/?")
_HANKYUNG_HEADING = re.compile(r"(?<!\S)ADVERTISEMENT 관련 뉴스(?=\s)")
_HANKYUNG_CARD = re.compile(
    r"\s+(?P<number>[123])\s+(?P<blurb>[^\n]{1,600}?)\.\.\.\s+"
    r"(?P<stamp>(?:19|20)[0-9]{2}\.[0-9]{2}\.[0-9]{2}) "
    r"(?:[01][0-9]|2[0-3]):[0-5][0-9](?=\s)"
)


def _without_hankyung_footer(body: str) -> str:
    heading = list(_HANKYUNG_HEADING.finditer(body))
    if len(heading) != 1:
        return body
    start, position = heading[0].span()
    for number in ("1", "2", "3"):
        card = _HANKYUNG_CARD.match(body, position)
        if card is None or card["number"] != number or "ADVERTISEMENT" in card["blurb"]:
            return body
        try:
            date.fromisoformat(card["stamp"].replace(".", "-"))
        except ValueError:
            return body
        position = card.end()
    # A complete footer ends the saved article. Never delete what could be a
    # later substantive paragraph merely because it follows a related-news label.
    end = re.fullmatch(r"\s+ADVERTISEMENT(?P<tail>\s*)", body[position:])
    if end is None:
        return body
    stop = position + end.start("tail")
    return body[:start] + "\n" * (stop - start) + body[stop:]


def without_related_article_rails(body: str, *, url: str) -> str:
    """Mask only an observed, dated widget, preserving all other source offsets."""
    if "관련기사" not in body and "ADVERTISEMENT 관련 뉴스" not in body:
        return body
    page = urlsplit(url)
    if (page.scheme == "https" and page.hostname in {"hankyung.com", "www.hankyung.com"}
            and _HANKYUNG_ARTICLE.fullmatch(page.path)):
        return _without_hankyung_footer(body)
    if (page.scheme != "https" or page.hostname not in {"zdnet.co.kr", "www.zdnet.co.kr"}
            or page.path.rstrip("/") != "/view"):
        return body
    parts = []
    cursor = 0
    for heading in _ZDNET_RAIL.finditer(body):
        first = heading.start()
        if first < cursor:
            continue
        # Require a section break. A mention in running prose or a quoted noun
        # is not a heading even if the article later contains dotted dates.
        prefix = body[:first].rstrip(" \t\"”’")
        if prefix and not prefix.endswith((".", "!", "?", "。", "\n")):
            continue
        stop = _zdnet_rail_end(body, heading.end())
        if stop is not None:
            parts.extend((body[cursor:first], "\n" * (stop - first)))
            cursor = stop
    return "".join((*parts, body[cursor:])) if parts else body


def media_page(url: str) -> bool:
    path = urlsplit(url).path.lower()
    return path.startswith(("/iplayer/", "/sounds/", "/news/videos/", "/news/av/",
                            "/video/", "/videos/", "/audio/", "/podcasts/"))


def classify(body: object, *, url: str = "", title: str = "",
             digest: str | None = None, sparse: object = None) -> str:
    """No minimum character count. Unknown completeness is not verified."""
    if not isinstance(body, str) or not body.strip():
        return "EMPTY_CONTENT"
    if digest is not None and hashlib.sha256(body.encode()).hexdigest() != digest:
        return "DIGEST_MISMATCH"
    if sparse not in (None, "[]"):
        return "PARTIAL_CONTENT"
    view = without_related_article_rails(body, url=url)
    normalized = " ".join(view.split())
    if not normalized and view != body:
        return "RELATED_ARTICLES_ONLY"
    if not any(char.isalnum() for char in normalized):
        return "EMPTY_CONTENT"
    if _BLOCK.fullmatch(normalized) or _ACCESS.match(normalized):
        return "NO_INFORMATION"
    # This publisher's recommendation rail was captured as an entire body.
    # Require both shell markers and the known article page. Do not impose a
    # minimum length, strip the original, or reject a story followed by a rail.
    if (normalized.startswith("함께 보면 좋은 기사 ")
            and normalized.endswith(" 새로보기")
            and normalized.count("함께 보면 좋은 기사") == 1
            and normalized.count("새로보기") == 1):
        page = urlsplit(url)
        if page.hostname == "view.asiae.co.kr" and page.path.startswith("/article/"):
            return "RELATED_ARTICLES_ONLY"
    # Video descriptions are not transcripts. Do not infer completeness from
    # text volume; keep them for source review, including potential short alerts.
    if media_page(url):
        return "MEDIA_REVIEW_REQUIRED"
    if normalized.endswith(("?", "？")) and (
        normalized == " ".join(title.split()) or "\n" not in body
    ):
        return "QUESTION_ONLY_REVIEW"
    return "TEXT_CANDIDATE"


def admissible(body: object, **kwargs) -> bool:
    return classify(body, **kwargs) == "TEXT_CANDIDATE"


def audit(path: Path) -> dict:
    if not path.is_file():
        raise ValueError("Existing news DB required")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        tables = {row[0] for row in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )}
        completed = set()
        if "automatic_news_analyses" in tables:
            completed = set(db.execute(
                "SELECT DISTINCT article_id,body_sha256 FROM automatic_news_analyses "
                "WHERE status='COMPLETED'"
            ))
        counts: Counter[str] = Counter()
        impacted: Counter[str] = Counter()
        by_source: dict[str, Counter[str]] = {}
        excluded = []
        for article_id, source, title, url, status, body, digest, sparse in db.execute(
            """SELECT a.id,a.source,a.title,a.url,f.status,f.body,f.body_sha256,f.sparse_pages
               FROM articles a LEFT JOIN article_full_text f ON a.id=f.article_id
               ORDER BY a.id"""
        ):
            quality = classify(body, url=url, title=title, digest=digest, sparse=sparse)
            if status != "COMPLETE" and quality == "TEXT_CANDIDATE":
                quality = "CAPTURE_NOT_COMPLETE"
            if status == "COMPLETE" and not digest:
                quality = "DIGEST_MISSING"
            counts[quality] += 1
            by_source.setdefault(source, Counter())[quality] += 1
            if quality != "TEXT_CANDIDATE":
                analyzed = (article_id, digest) in completed
                if analyzed:
                    impacted[quality] += 1
                excluded.append({
                    "articleId": article_id, "source": source, "quality": quality,
                    "bodySha256": digest, "existingCompletedAnalysis": analyzed,
                })
    return {
        "policy": POLICY, "discovered": sum(counts.values()),
        "counts": dict(counts), "bySource": by_source,
        "existingCompletedAnalysesExcluded": dict(impacted),
        "excluded": excluded, "databaseModified": False,
        "semanticCompletenessVerified": False,
        "marketReturnsAnalyzed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = audit(args.db)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "excluded"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
