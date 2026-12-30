"""Capture article bodies for every supported operational RSS source.

RSS titles and summaries are discovery evidence, not completed article collection.
Original RSS rows remain immutable; publisher text and retrieval failures are
durably recorded in a separate table.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import sqlite3
import time
from datetime import UTC, datetime, timedelta
from html.parser import HTMLParser
from pathlib import Path
from typing import Protocol
from urllib.parse import urljoin, urlsplit

import httpx
from pypdf import PdfReader

from tris_market_event_intelligence.collector import NewsStore
from tris_market_event_intelligence.news_content_quality import classify, media_page
from tris_market_event_intelligence.news_source_provider import MEDIA_SQL, PUBLISHERS, accepts
from tris_market_event_intelligence.sec_operational_content import (
    canonical_index,
    documents,
    index_identity,
    primary_from_submissions,
    visible_text,
)

# Only publishers configured for operational RSS. Never fetch arbitrary hosts
# advertised inside RSS, attachments or redirects.
PUBLISHER_HOSTS = frozenset({
    "www.federalreserve.gov", "federalreserve.gov",
    "www.bok.or.kr", "bok.or.kr", "file-cdn.bok.or.kr",
    "www.bbc.com", "bbc.com", "www.bbc.co.uk", "bbc.co.uk",
    "feeds.bbci.co.uk", "www.sec.gov", "www.bls.gov",
}) | frozenset(host for publisher in PUBLISHERS.values() for host in publisher.hosts)
MAX_HTML_BYTES = 2_000_000
MAX_PDF_BYTES = 20_000_000
MAX_PAGES = 250
MAX_PER_CYCLE = 12
RETRY_HOURS = 6
USER_AGENT = "TrisMarketEventIntelligence/0.1 (+local research)"

# Permanent or policy-blocked publisher failures remain visible as incomplete,
# but are not consumed repeatedly by the automatic retry lane.
PUBLISHER_NONRETRYABLE = frozenset({
    "ACCESS_RESTRICTED_HTTP_401", "ACCESS_RESTRICTED_HTTP_403",
    "ACCESS_RESTRICTED_HTTP_451", "HTTP_NOT_FOUND_404", "HTTP_GONE_410",
    "UNTRUSTED_URL",
})


def _capture_error(exc: Exception, source: str) -> str:
    if isinstance(exc, ContentError):
        return str(exc)
    if source in PUBLISHERS and isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        if status in (401, 403, 451):
            return f"ACCESS_RESTRICTED_HTTP_{status}"
        if status == 404:
            return "HTTP_NOT_FOUND_404"
        if status == 410:
            return "HTTP_GONE_410"
        return f"HTTP_STATUS_{status}"
    return type(exc).__name__


class ContentError(ValueError):
    pass


class PublisherBodyError(ContentError):
    """An acquired original is retained even when its article body is unverified."""

    def __init__(self, payload: bytes, url: str, *, review_required: bool) -> None:
        super().__init__("INSUFFICIENT_ARTICLE_TEXT: PUBLISHER_BODY_REVIEW_REQUIRED"
                         if review_required else "INSUFFICIENT_ARTICLE_TEXT")
        self.review_required = review_required
        self.payload = payload
        self.url = url


class ArticleFetcher(Protocol):
    def __call__(
        self, client: httpx.Client, url: str, limit: int, *, source: str | None = None,
    ) -> tuple[bytes, str, str]: ...


# Observed inner publisher body regions, not outer page/article wrappers.
# A missing/ambiguous region may never fall back to main/content page furniture.
PUBLISHER_BODY_IDS = {"etnews_economy": "articleBody", "sedaily_all": "article-body"}
PUBLISHER_BODY_CLASSES = {
    "hankyung_all": "article-body", "yna_economy": "story-news",
    "techcrunch_all": "entry-content", "cnbc_top": "ArticleBody-articleBody",
}
PUBLISHER_UI_CLASSES = {
    "asiaeconomy_all": {"mainnews_add", "article_ad", "btn-otherLang__bx", "ad-area"},
    "cnbc_top": {"ArticleBody-googlePreferredSourceContainer", "MobileAdhesion-container"},
    "techcrunch_all": {"ad-unit"},
    "yna_economy": {"related-zone"},
}
# An unambiguous, structurally plain semantic article is valid without a
# publisher-specific class. Nested generic containers are not such evidence.
PLAIN_ARTICLE_TAGS = frozenset({
    "p", "br", "span", "b", "strong", "em", "i", "u", "sup", "sub", "a", "h1",
    "h2", "h3", "h4", "h5", "h6", "blockquote", "ol", "ul", "li", "dl", "dt", "dd",
    "figure", "figcaption", "img", "time", "table", "thead", "tbody", "tr", "th", "td",
    "caption", "small", "mark", "code", "pre", "hr", "abbr", "cite", "q",
})
PUBLISHER_MENU = re.compile(
    r"전자신문을\s*선호\s*매체로\s*추가\s*공유하기|글자크기\s*설정\s*가\s*작게|"
    r"꼭\s*봐야\s*할\s*주요\s*뉴스|오늘의\s*주요\s*뉴스,\s*모닝콜|"
    r"Choose CNBC as your preferred source on Google", re.IGNORECASE,
)


def allowed(url: str) -> bool:
    try:
        parsed = urlsplit(url)
        return (parsed.scheme == "https" and parsed.hostname in PUBLISHER_HOSTS
                and parsed.port in (None, 443) and parsed.username is None
                and parsed.password is None and len(url) <= 2048)
    except ValueError:
        return False


def fetch(client: httpx.Client, url: str, limit: int, *, source: str | None = None) -> tuple[bytes, str, str]:
    for _ in range(4):
        if not allowed(url) or (source is not None and not accepts(source, url)):
            raise ContentError("UNTRUSTED_URL")
        with client.stream("GET", url, follow_redirects=False, timeout=20) as response:
            if response.is_redirect:
                location = response.headers.get("location")
                if not location:
                    raise ContentError("MISSING_REDIRECT_LOCATION")
                url = urljoin(url, location)
                continue
            if source == "marketwatch_top" and response.status_code in (401, 403, 451):
                raise ContentError(f"ACCESS_RESTRICTED_HTTP_{response.status_code}")
            response.raise_for_status()
            payload = bytearray()
            for chunk in response.iter_bytes():
                payload.extend(chunk)
                if len(payload) > limit:
                    raise ContentError("SOURCE_TOO_LARGE")
            return bytes(payload), response.headers.get("content-type", "").lower(), url
    raise ContentError("REDIRECT_LIMIT")


def _fetch_adapted(
    adapter: ArticleFetcher, client: httpx.Client, url: str, limit: int, *, source: str | None,
) -> tuple[bytes, str, str]:
    if not allowed(url) or (source is not None and not accepts(source, url)):
        raise ContentError("UNTRUSTED_URL")
    original = adapter(client, url, limit, source=source)
    if not isinstance(original, tuple) or len(original) != 3:
        raise ContentError("INVALID_ORIGINAL_RESPONSE")
    payload, media_type, final_url = original
    if not isinstance(payload, bytes) or len(payload) > limit:
        raise ContentError("INVALID_ORIGINAL_PAYLOAD")
    if not isinstance(final_url, str) or not allowed(final_url) or (
        source is not None and not accepts(source, final_url)
    ):
        raise ContentError("UNTRUSTED_URL")
    if not isinstance(media_type, str):
        raise ContentError("UNSUPPORTED_MEDIA_TYPE")
    return payload, media_type, final_url


class ArticleParser(HTMLParser):
    """Capture semantic article regions without confusing nested closing tags.

    Multiple candidates are retained because sites often put the story inside
    a generic <main> element or a publisher-specific content container.
    """

    BODY_IDS = frozenset({
        "article-body", "articleBodyContents", "article-content", "dic_area",
        "bodyContent", "article_view", "main-content", "harmonyContainer",
        "content", "article", "story", "main", "news-article",
    })
    BODY_CLASSES = frozenset({
        "article-body", "article__body", "article-content", "story-body",
        "news-article", "article_view", "articleCont", "story",
        "article__content", "articleBody", "article", "body",
        "ssrcss-11r1m41-RichTextComponentWrapper",
    })
    VOID_TAGS = frozenset({
        "area", "base", "br", "col", "embed", "hr", "img", "input",
        "link", "meta", "param", "source", "track", "wbr",
    })
    IGNORED_TAGS = frozenset({
        "script", "style", "noscript", "nav", "footer", "aside",
    })

    def __init__(self, *, source: str | None = None, page_url: str = "") -> None:
        super().__init__(convert_charrefs=True)
        self.source = source
        self.page_url = page_url
        self.frames: list[tuple[str, int | None, bool]] = []
        self.regions: list[tuple[int, list[str]]] = []
        self.links: list[tuple[str, str]] = []
        self.anchors: list[tuple[str | None, list[str]]] = []
        self.ignored = 0
        self.plain_articles: set[int] = set()
        self.bbc_rich_regions: set[int] = set()
        self.bbc_topic_regions: set[int] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        classes = set((attributes.get("class") or "").split())
        identifier = attributes.get("id") or ""
        is_publisher = self.source in PUBLISHERS
        bbc = bool(self.source and self.source.startswith("bbc_"))
        test_id = attributes.get("data-testid") or ""
        active = {region for _, region, _ in self.frames if region is not None}
        if bbc and test_id == "rich-text" and not self.ignored:
            self.bbc_rich_regions.update(active)
        if bbc and test_id == "topic-list":
            self.bbc_topic_regions.update(active)
        # Preserve attributed quotations: a blockquote footer can be its speaker.
        quote_footer = tag == "footer" and any(frame[0] == "blockquote" for frame in self.frames)
        if is_publisher and tag not in PLAIN_ARTICLE_TAGS:
            # A generic semantic article is only a fallback when it contains
            # prose markup, not anonymous layout containers or navigation.
            self.plain_articles.difference_update(
                region for _, region, _ in self.frames if region is not None
            )
        if tag == "a":
            href = (attributes.get("href") or attributes.get("data-url")
                    or attributes.get("data-href")
                    or attributes.get("data-download-url"))
            if not href:
                matches = re.findall(
                    r"""['"]((?:https://|/)[^'"]+)['"]""",
                    attributes.get("onclick") or "",
                )
                href = matches[0] if matches else None
            self.anchors.append((href, []))
        excluded = (tag in self.IGNORED_TAGS and not quote_footer) or (
            bbc and tag not in self.VOID_TAGS and (
                test_id in {"headline", "metadata", "topic-list", "promo"}
                or any(c.endswith("-LinkItem") for c in classes)
                or "ssrcss-gcpv13-MessageWrapper" in classes
                or (tag == "h2" and bool(active & self.bbc_topic_regions)
                    and "ssrcss-89o2pv-Heading" in classes)
            )
        ) or (
            is_publisher and tag not in self.VOID_TAGS and (
                (tag in {"nav", "footer", "aside", "button", "form"} and not quote_footer)
                or (attributes.get("role") or "") in {"navigation", "complementary"}
                or "hidden" in attributes
                or bool(classes & PUBLISHER_UI_CLASSES.get(self.source or "", set()))
                or (self.source == "zdnet_kr" and {"news_box", "connect"} <= classes)
                or (self.source == "yna_economy" and {"label-box03", "display-none"} <= classes)
                or (self.source == "asiaeconomy_all" and tag == "span"
                    and "blind" in classes)
            )
        ) or (
            self.source == "edaily_all" and tag not in self.VOID_TAGS and (
                bool(set((attributes.get("class") or "").split()) & {
                    "gg_textshow", "view_ad02", "news_domino", "copyright_s",
                    "article_newsetc", "aibanner_sm_text", "aibanner_sm_aniimg",
                }) or (attributes.get("id") or "") in {
                    "view_ad01", "view_ad02", "AnyMindAvs", "sfBottomArea",
                    "voteTarget", "read_random_gg",
                } or (attributes.get("id") or "").startswith("dablewidget_")
            )
        )
        if excluded:
            self.ignored += 1
        region: int | None = None
        if not self.ignored:
            classes = set((attributes.get("class") or "").split())
            identifier = attributes.get("id") or ""
            role = attributes.get("role") or ""
            if is_publisher:
                explicit = (
                    identifier == PUBLISHER_BODY_IDS.get(self.source or "")
                    and bool(identifier)
                ) or (
                    PUBLISHER_BODY_CLASSES.get(self.source or "") in classes
                ) or (
                    bbc and tag == "article" and any(c.endswith("-ArticleWrapper") for c in classes)
                ) or (
                    self.source == "cnbc_top" and any(
                        c.startswith("ArticleBody-styles-makeit-articleBody--") for c in classes
                    )
                )
                if self.source == "zdnet_kr" and re.fullmatch(r"content-[0-9]+", identifier) and (
                    "no=" + identifier.removeprefix("content-")
                    in self.page_url.split("?")[-1].split("&")
                ):
                    priority = 8
                elif explicit or (self.source == "zdnet_kr" and identifier == "articleBody"):
                    priority = 7
                elif "articleBody" in (attributes.get("itemprop") or "").split():
                    priority = 6
                elif tag == "article" and not classes and not identifier:
                    priority = 4
                else:
                    priority = 0
            elif tag == "article":
                priority = 4
            elif identifier in self.BODY_IDS or bool(classes & self.BODY_CLASSES):
                priority = 3
            elif tag == "main" or role == "main":
                priority = 2
            else:
                priority = 0
            if priority:
                region = len(self.regions)
                self.regions.append((priority, []))
                if is_publisher and priority == 4:
                    self.plain_articles.add(region)
        if tag not in self.VOID_TAGS:
            self.frames.append((tag, region, excluded))

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag not in self.VOID_TAGS:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        # Close through the matching element (HTML often omits optional closes).
        match = next(
            (idx for idx in range(len(self.frames) - 1, -1, -1)
             if self.frames[idx][0] == tag),
            None,
        )
        if match is not None:
            removed = self.frames[match:]
            del self.frames[match:]
            self.ignored = max(
                0, self.ignored - sum(int(frame[2]) for frame in removed)
            )
        if tag == "a" and self.anchors:
            href, words = self.anchors.pop()
            label = " ".join(words)
            if href and (
                ".pdf" in (label + href).lower()
                or re.search(r"\bpdf\b", label, re.IGNORECASE)
            ):
                self.links.append((href, label))

    def handle_data(self, data: str) -> None:
        if self.anchors:
            self.anchors[-1][1].append(data)
        if self.ignored or not data.strip():
            return
        # Exact publisher heading for an inline recommendations module. Never
        # truncate subsequent siblings; only the standalone heading is UI.
        if (self.source == "zdnet_kr" and data.strip() == "관련기사"
                and any(tag == "h2" for tag, _, _ in self.frames)):
            return
        active = {region for _, region, _ in self.frames if region is not None}
        for region in active:
            self.regions[region][1].append(data.strip())


def extract_html(payload: bytes, page_url: str, *, source: str | None = None) -> tuple[str, tuple[str, ...]]:
    if len(payload) > MAX_HTML_BYTES:
        raise ContentError("HTML_TOO_LARGE")
    parser = ArticleParser(source=source, page_url=page_url)
    parser.feed(payload.decode("utf-8-sig", errors="replace"))
    candidates = [
        (priority, re.sub(r"\s+", " ", " ".join(parts)).strip())
        for priority, parts in parser.regions
    ]
    if source in PUBLISHERS:
        # Highest publisher-specific level must be unique. Explicit body tags
        # may be an alternate template, but ambiguous or empty bodies fail closed.
        explicit = [
            (priority, text if not (source and source.startswith("bbc_") and priority == 7
                                   and index not in parser.bbc_rich_regions) else "")
            for index, (priority, text) in enumerate(candidates) if priority >= 6
        ]
        if explicit:
            highest = max(priority for priority, _ in explicit)
            selected = [text for priority, text in explicit if priority == highest]
        elif source != "edaily_all":
            selected = [text for index, (_, text) in enumerate(candidates)
                        if index in parser.plain_articles]
        else:
            selected = []
        body = selected[0] if len(selected) == 1 else ""
        if classify(body) != "TEXT_CANDIDATE" or PUBLISHER_MENU.search(body):
            body = ""
    else:
        candidates.sort(key=lambda item: (item[0], len(item[1])), reverse=True)
        body = next(
            (text for _, text in candidates if classify(text) == "TEXT_CANDIDATE"),
            candidates[0][1] if candidates else "",
        )
    links = tuple(dict.fromkeys(
        target for href, _ in parser.links
        if allowed(target := urljoin(page_url, href))
    ))
    return body, links[:8]


def extract_pdf(payload: bytes) -> tuple[str, tuple[int, ...]]:
    if not payload.startswith(b"%PDF-") or len(payload) > MAX_PDF_BYTES:
        raise ContentError("INVALID_PDF")
    try:
        reader = PdfReader(io.BytesIO(payload), strict=True)
        if reader.is_encrypted or not 1 <= len(reader.pages) <= MAX_PAGES:
            raise ContentError("UNSUPPORTED_PDF")
        parts: list[str] = []
        sparse: list[int] = []
        for number, page in enumerate(reader.pages, 1):
            page_text = page.extract_text(extraction_mode="layout") or ""
            if not page_text.strip():
                sparse.append(number)
            parts.append(f"[PDF PAGE {number}]\n{page_text.rstrip()}")
    except ContentError:
        raise
    except Exception as exc:
        raise ContentError("PDF_EXTRACTION_FAILED") from exc
    return "\n\n".join(parts), tuple(sparse)


def capture_sec(client: httpx.Client, url: str, *, store: NewsStore | None = None,
                primary_name: str | None = None) -> dict[str, object]:
    if index_identity(url) is None:
        raise ContentError("SEC_INDEX_IDENTITY_INVALID")
    def original(target: str, limit: int) -> bytes:
        if store is not None:
            with store.transaction() as db:
                saved = db.execute(
                    "SELECT payload,sha256 FROM sec_document_originals WHERE url=?", (target,),
                ).fetchone()
            if saved:
                if hashlib.sha256(saved[0]).hexdigest() != saved[1]:
                    raise ContentError("SEC_STORED_ORIGINAL_DIGEST_MISMATCH")
                return bytes(saved[0])
        time.sleep(0.25)
        raw, _, resolved = fetch(client, target, limit)
        if resolved != target:
            raise ContentError("SEC_DOCUMENT_REDIRECT")
        if store is not None:
            with store.transaction() as db:
                db.execute(
                    """INSERT OR IGNORE INTO sec_document_originals
                       (url,sha256,payload,observed_at) VALUES (?,?,?,?)""",
                    (target, hashlib.sha256(raw).hexdigest(), raw,
                     datetime.now(UTC).isoformat()),
                )
        return raw

    try:
        raw_index = original(url, MAX_HTML_BYTES)
    except httpx.HTTPStatusError as exc:
        raise ContentError(f"SEC_INDEX_HTTP_{exc.response.status_code}") from exc
    try:
        primary, exhibits = documents(raw_index, url, primary_name=primary_name)
    except ValueError as exc:
        raise ContentError(str(exc)) from exc
    originals = []
    texts = []
    issues: list[str] = []
    primary_ready = False
    for target in (primary, *exhibits):
        role = "PRIMARY" if target == primary else "EXHIBIT"
        try:
            raw = original(target, 8_000_000)
        except httpx.HTTPStatusError as exc:
            code = f"SEC_{role}_HTTP_{exc.response.status_code}"
            issues.append(code)
            if exc.response.status_code in (403, 429, 503) or target == primary:
                break
            continue
        try:
            if raw.startswith(b"%PDF-"):
                body, sparse = extract_pdf(raw)
                quality = "PARTIAL_CONTENT" if sparse else classify(body)
            else:
                body = visible_text(raw, target)
                quality = classify(body)
        except (ValueError, ContentError):
            body, quality = "", "EXTRACTION_FAILED"
        originals.append({
            "url": target, "sha256": hashlib.sha256(raw).hexdigest(),
            "rawBase64": base64.b64encode(raw).decode("ascii"),
            "role": role, "quality": quality,
        })
        if quality == "TEXT_CANDIDATE":
            texts.append(body)
            if target == primary:
                primary_ready = True
        else:
            issues.append(f"SEC_{role}_{quality}")
    bundle = json.dumps({
        "schema": "sec_original_bundle_v1", "indexUrl": url,
        "indexSha256": hashlib.sha256(raw_index).hexdigest(),
        "indexRawBase64": base64.b64encode(raw_index).decode("ascii"),
        "documents": originals, "issues": issues,
    }, sort_keys=True, separators=(",", ":")).encode()
    body = "\n\n".join(texts)
    return {
        "status": "COMPLETE" if primary_ready else "REVIEW_REQUIRED", "body": body,
        "body_sha256": hashlib.sha256(body.encode()).hexdigest(),
        "raw_sha256": hashlib.sha256(bundle).hexdigest(), "raw_payload": bundle,
        "source_url": url, "format": "SEC_BUNDLE_PARTIAL" if issues else "SEC_BUNDLE",
        "sparse_pages": "[]",
        "error_code": ";".join(issues) if issues else None,
    }



def publisher_html_capture(payload: bytes, url: str, source: str) -> dict[str, object]:
    body, _ = extract_html(payload, url, source=source)
    if classify(body, url=url) != "TEXT_CANDIDATE":
        # The generic candidate is diagnostic only, never admitted as text.
        diagnostic, _ = extract_html(payload, url)
        raise PublisherBodyError(
            payload, url, review_required=classify(diagnostic, url=url) == "TEXT_CANDIDATE",
        )
    return {
        "status": "COMPLETE", "body": body,
        "body_sha256": hashlib.sha256(body.encode()).hexdigest(),
        "raw_sha256": hashlib.sha256(payload).hexdigest(), "raw_payload": payload,
        "source_url": url, "format": "HTML", "sparse_pages": "[]",
    }

def capture(
    client: httpx.Client, url: str, *, source: str | None = None,
    fetch_original: ArticleFetcher | None = None,
) -> dict[str, object]:
    # RSS can link to programmes, galleries and index pages rather than a
    # written article. Do not mislabel their template text as article content.
    if index_identity(url) is not None:
        if fetch_original is not None:
            raise ContentError("SEC_CAPTURE_REQUIRES_SEC_JOB")
        return capture_sec(client, url)
    if media_page(url):
        raise ContentError("NON_ARTICLE_MEDIA_PAGE")
    if fetch_original is not None:
        payload, media_type, final_url = _fetch_adapted(
            fetch_original, client, url, MAX_PDF_BYTES, source=source,
        )
    else:
        payload, media_type, final_url = (fetch(client, url, MAX_PDF_BYTES, source=source)
                                          if source is not None else fetch(client, url, MAX_PDF_BYTES))
    if media_page(final_url):
        raise ContentError("NON_ARTICLE_MEDIA_PAGE")
    if payload.startswith(b"%PDF-"):
        body, sparse = extract_pdf(payload)
        source_data = payload
        source_url = final_url
        kind = "PDF"
    elif ("html" in media_type or payload.lstrip().lower().startswith(
        (b"<html", b"<!doctype html")
    )):
        if source in PUBLISHERS:
            assert source is not None
            return publisher_html_capture(payload, final_url, source)
        body, pdf_links = extract_html(payload, final_url)
        source_data, source_url, kind, sparse = payload, final_url, "HTML", ()
        # Publisher release pages may contain only a short introduction. The
        # complete economic release or FOMC minutes can be in an official PDF.
        # Inspect explicitly linked, same-trust-boundary PDFs even if the HTML
        # is substantial; do not mistake a teaser for the full report.
        for pdf_url in (() if source in PUBLISHERS else pdf_links):
            try:
                candidate, _, resolved = (
                    _fetch_adapted(fetch_original, client, pdf_url, MAX_PDF_BYTES, source=source)
                    if fetch_original is not None else fetch(client, pdf_url, MAX_PDF_BYTES)
                )
                extracted, candidate_sparse = extract_pdf(candidate)
                if classify(extracted) == "TEXT_CANDIDATE" and len(extracted) > len(body):
                    body, sparse = extracted, candidate_sparse
                    source_data, source_url, kind = candidate, resolved, "PDF"
                    # Prefer the largest validated attachment, not an arbitrary
                    # minor table/appendix or the first PDF on the page.
            except (httpx.HTTPError, ContentError):
                continue
    else:
        raise ContentError("UNSUPPORTED_MEDIA_TYPE")
    quality = classify(body, url=source_url)
    if quality != "TEXT_CANDIDATE":
        raise ContentError("INSUFFICIENT_ARTICLE_TEXT")
    return {
        "status": "REVIEW_REQUIRED" if sparse else "COMPLETE",
        "body": body,
        "body_sha256": hashlib.sha256(body.encode()).hexdigest(),
        "raw_sha256": hashlib.sha256(source_data).hexdigest(),
        "raw_payload": source_data,
        "source_url": source_url,
        "format": kind,
        "sparse_pages": json.dumps(sparse),
    }


# Existing large databases are never migrated implicitly by the collector.
# Prepare these indexes only for a newly created table or an isolated/offline
# database explicitly chosen for schema preparation by its operator.
_METADATA_INDEXES = {
    "article_full_text_retry_metadata_v1": (
        "CREATE INDEX article_full_text_retry_metadata_v1 ON "
        "article_full_text(retry_after,article_id,status,format,error_code) "
        "WHERE status='INCOMPLETE' OR format='SEC_BUNDLE_PARTIAL'"
    ),
    "article_full_text_review_metadata_v1": (
        "CREATE INDEX article_full_text_review_metadata_v1 ON "
        "article_full_text(article_id,status,format,error_code,retry_after) "
        "WHERE status='REVIEW_REQUIRED' OR format='SEC_BUNDLE_PARTIAL'"
    ),
}


def _index_definition(db: sqlite3.Connection, name: str) -> str | None:
    row = db.execute(
        "SELECT sql FROM sqlite_master WHERE type='index' AND name=? AND tbl_name='article_full_text'",
        (name,),
    ).fetchone()
    return row[0] if row is not None else None


def prepare_metadata_indexes(db: sqlite3.Connection) -> None:
    """Explicit, atomic and idempotent preparation on an offline database.

    Does not change any original rows. A conflicting definition is not
    overwritten; the caller must reconcile it separately.
    """
    db.execute("SAVEPOINT article_metadata_indexes")
    try:
        for name, ddl in _METADATA_INDEXES.items():
            existing = _index_definition(db, name)
            if existing is None:
                db.execute(ddl)
            elif existing != ddl:
                raise ValueError(f"Unexpected definition of {name}")
    except Exception:
        db.execute("ROLLBACK TO article_metadata_indexes")
        db.execute("RELEASE article_metadata_indexes")
        raise
    db.execute("RELEASE article_metadata_indexes")


def _indexed_metadata_sql(sql: str, index: str) -> str:
    if index == "article_full_text_review_metadata_v1":
        # The sparse review index must drive the join even without ANALYZE.
        # CROSS JOIN fixes loop order but preserves the inner join predicate.
        return re.sub(
            r"FROM articles a JOIN article_full_text f\s+ON f.article_id=a.id",
            f"FROM article_full_text f INDEXED BY {index} CROSS JOIN articles a ON f.article_id=a.id",
            sql, count=1,
        )
    return sql.replace("article_full_text f", f"article_full_text f INDEXED BY {index}", 1)


def _metadata_query(
    db: sqlite3.Connection, sql: str, args: tuple, *, index: str,
) -> sqlite3.Cursor:
    """Use a verified covering index, otherwise retain the original SQL."""
    if _index_definition(db, index) == _METADATA_INDEXES[index]:
        hinted = _indexed_metadata_sql(sql, index)
        try:
            return db.execute(hinted, args)
        except sqlite3.OperationalError as exc:
            # A concurrent index removal can race the schema check. Do not
            # swallow unrelated operational errors or retry fetches.
            if str(exc) not in (f"no such index: {index}", "no query solution"):
                raise
    return db.execute(sql, args)


def initialize(store: NewsStore) -> None:
    store.initialize()
    with store.transaction() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS sec_document_originals (
                url TEXT PRIMARY KEY, sha256 TEXT NOT NULL,
                payload BLOB NOT NULL, observed_at TEXT NOT NULL
            )
        """)
        db.execute("""
            CREATE TABLE IF NOT EXISTS sec_body_versions (
                article_id INTEGER NOT NULL, body_sha256 TEXT NOT NULL,
                raw_sha256 TEXT NOT NULL, raw_payload BLOB NOT NULL,
                body TEXT NOT NULL, observed_at TEXT NOT NULL, format TEXT NOT NULL,
                PRIMARY KEY(article_id, body_sha256, raw_sha256)
            )
        """)
        db.execute("""
            CREATE TABLE IF NOT EXISTS media_body_versions (
                article_id INTEGER NOT NULL, body_sha256 TEXT NOT NULL,
                raw_sha256 TEXT NOT NULL, raw_payload BLOB NOT NULL,
                body TEXT NOT NULL, observed_at TEXT NOT NULL, format TEXT NOT NULL,
                PRIMARY KEY(article_id, body_sha256, raw_sha256)
            )
        """)
        new_fulltext = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='article_full_text'"
        ).fetchone() is None
        db.execute("""
            CREATE TABLE IF NOT EXISTS article_full_text (
                article_id INTEGER PRIMARY KEY REFERENCES articles(id),
                status TEXT NOT NULL CHECK(status IN
                    ('COMPLETE','REVIEW_REQUIRED','INCOMPLETE','NON_ARTICLE')),
                observed_at TEXT NOT NULL,
                content_url TEXT,
                body_sha256 TEXT,
                raw_sha256 TEXT,
                raw_payload BLOB,
                body TEXT,
                format TEXT,
                sparse_pages TEXT NOT NULL DEFAULT '[]',
                error_code TEXT,
                retry_after TEXT
            )
        """)
        if new_fulltext:
            prepare_metadata_indexes(db)


def collect_full_text(
    db_path: Path, *, client: httpx.Client | None = None,
    limit: int = MAX_PER_CYCLE, sec_only: bool = False,
    repair_ids: tuple[int, ...] | None = None,
    media_only: bool = False,
    official_sources: tuple[str, ...] | None = None,
    news_only: bool = False,
    fetch_original: ArticleFetcher | None = None,
    targeted_report: bool = False,
) -> dict[str, object]:
    """Catch up on previously discovered RSS rows without mutating them."""
    if not 1 <= limit <= MAX_PER_CYCLE:
        raise ValueError("limit must be 1..12")
    if repair_ids is not None and (not (sec_only or media_only) or not 1 <= len(repair_ids) <= limit):
        raise ValueError("Explicit repair requires a bounded source-scoped ID list")
    if targeted_report and (repair_ids is None or not media_only):
        raise ValueError("Targeted report requires bounded media IDs")
    if fetch_original is not None and not (media_only or news_only):
        raise ValueError("An original fetch adapter requires publisher and/or official-news scope")
    store = NewsStore(db_path)
    initialize(store)
    now = datetime.now(UTC).isoformat()
    # Preserve capacity for three queues: new stories, historical catch-up,
    # and due retries. A high-volume feed must not starve retries forever.
    newest_slots = (limit + 2) // 3
    oldest_slots = (limit + 1) // 3
    retry_slots = limit - newest_slots - oldest_slots
    if sum((sec_only, media_only, news_only, official_sources is not None)) > 1:
        raise ValueError("Collection scopes are mutually exclusive")
    if official_sources is not None and (not official_sources or not set(official_sources) <= {
        "fed_monetary", "fed_all", "bok_all", "bok_statistics", "bok_corrections",
    }):
        raise ValueError("Invalid official release sources")
    scope = (MEDIA_SQL if media_only
             else "(a.source GLOB 'sec_8k_[0-9]*' OR a.source GLOB 'sec_filing_[0-9]*')"
             if sec_only else "1=1")
    if official_sources is not None:
        # Values are validated against the fixed allowlist above.
        scope = "a.source IN (" + ",".join("'" + s + "'" for s in official_sources) + ")"
    if news_only:
        scope = ("NOT (a.source GLOB 'sec_8k_[0-9]*' OR "
                 "a.source GLOB 'sec_filing_[0-9]*')")
    if media_only or news_only:
        text_page_scope = (
            "a.url NOT LIKE '%/iplayer/%' AND a.url NOT LIKE '%/sounds/%'"
            " AND a.url NOT LIKE '%/news/videos/%' AND a.url NOT LIKE '%/news/av/%'"
            " AND a.url NOT LIKE '%/video/%' AND a.url NOT LIKE '%/videos/%'"
            " AND a.url NOT LIKE '%/audio/%' AND a.url NOT LIKE '%/podcasts/%'"
        )
        if news_only:
            text_page_scope = f"(NOT ({MEDIA_SQL}) OR ({text_page_scope}))"
        scope += f" AND {text_page_scope}"
    with store.transaction() as db:
        if repair_ids is None:
            base = """
                SELECT a.id, a.url, a.source FROM articles a
                LEFT JOIN article_full_text f ON f.article_id=a.id
                WHERE f.article_id IS NULL AND {scope}
                  AND ((a.source GLOB 'sec_8k_[0-9]*' OR a.source GLOB 'sec_filing_[0-9]*') OR (a.source IN ('fed_monetary','fed_all','bok_all','bok_statistics',
                    'bok_corrections') OR {media_scope}
                  ))
                ORDER BY a.id {order} LIMIT ?
            """
            newest = db.execute(base.format(order="DESC", scope=scope, media_scope=MEDIA_SQL), (newest_slots,)).fetchall()
            oldest = db.execute(base.format(order="ASC", scope=scope, media_scope=MEDIA_SQL), (oldest_slots,)).fetchall()
            retry_query = f"""
                SELECT a.id, a.url, a.source FROM articles a
                JOIN article_full_text f ON f.article_id=a.id
                WHERE (f.status='INCOMPLETE' OR f.format='SEC_BUNDLE_PARTIAL') AND {scope}
                  AND COALESCE(f.error_code, '') NOT IN (
                      'ACCESS_RESTRICTED_HTTP_401','ACCESS_RESTRICTED_HTTP_403','ACCESS_RESTRICTED_HTTP_451')
                  AND NOT ({MEDIA_SQL} AND COALESCE(f.error_code, '') IN (
                      'HTTP_NOT_FOUND_404','HTTP_GONE_410','UNTRUSTED_URL'))
                  AND (f.retry_after <= ? OR ((a.source GLOB 'sec_8k_[0-9]*' OR a.source GLOB 'sec_filing_[0-9]*')
                       AND f.error_code IN ('INSUFFICIENT_ARTICLE_TEXT','SEC_DOCUMENT_TEXT_INVALID'))
                       OR ((a.source GLOB 'sec_8k_[0-9]*' OR a.source GLOB 'sec_filing_[0-9]*') AND f.error_code='HTTPStatusError'))
                  AND ((a.source GLOB 'sec_8k_[0-9]*' OR a.source GLOB 'sec_filing_[0-9]*') OR (a.source IN ('fed_monetary','fed_all','bok_all','bok_statistics',
                    'bok_corrections') OR {MEDIA_SQL}
                  ))
                ORDER BY f.retry_after ASC, a.id ASC LIMIT ?
            """
            retries = _metadata_query(
                db, retry_query, (now, retry_slots), index="article_full_text_retry_metadata_v1",
            ).fetchall()
            chosen = {row[0]: row for row in (*newest, *oldest, *retries)}
            if len(chosen) < limit:
                # Refill unused retries or overlapping newest/oldest slots.
                for query, args in (
                    (base.format(order="DESC", scope=scope, media_scope=MEDIA_SQL), (limit,)),
                    (base.format(order="ASC", scope=scope, media_scope=MEDIA_SQL), (limit,)),
                    (retry_query, (now, limit)),
                ):
                    cursor = (_metadata_query(
                        db, query, args, index="article_full_text_retry_metadata_v1",
                    ) if query == retry_query else db.execute(query, args))
                    for row in cursor.fetchall():
                        if len(chosen) >= limit:
                            break
                        chosen[row[0]] = row
                    if len(chosen) >= limit:
                        break
            rows = list(chosen.values())
        if repair_ids is not None:
            placeholders = ",".join("?" for _ in repair_ids)
            rows = db.execute(f"""
                SELECT a.id,a.url,a.source FROM articles a
                LEFT JOIN article_full_text f ON a.id=f.article_id
                WHERE {scope} AND a.id IN ({placeholders})
                  AND COALESCE(f.error_code, '') NOT IN (
                      'ACCESS_RESTRICTED_HTTP_401','ACCESS_RESTRICTED_HTTP_403','ACCESS_RESTRICTED_HTTP_451')
                  AND (f.article_id IS NULL OR f.status!='COMPLETE'
                       OR f.format='SEC_BUNDLE_PARTIAL')
                ORDER BY a.id
            """, repair_ids).fetchall()
    if media_only or news_only:
        rows = [row for row in rows if row[2] not in PUBLISHERS or not media_page(row[1])]
    owned = client is None
    client = client or httpx.Client(
        trust_env=False, follow_redirects=False,
        headers={"User-Agent": os.environ.get("MARKET_EVENT_SEC_USER_AGENT", USER_AGENT)},
    )
    counts = {"complete": 0, "review_required": 0, "incomplete": 0,
              "non_article": 0, "reused": 0}
    try:
        for article_id, url, source in rows:
            observed = datetime.now(UTC).isoformat()
            error: str | None = None
            try:
                with store.transaction() as db:
                    existing = db.execute("""
                        SELECT status,content_url,body_sha256,raw_sha256,
                               raw_payload,body,format,sparse_pages
                        FROM article_full_text
                        WHERE status IN ('COMPLETE','REVIEW_REQUIRED') AND format != 'SEC_BUNDLE_PARTIAL'
                          AND article_id IN (SELECT id FROM articles WHERE url=?)
                        LIMIT 1
                    """, (url,)).fetchone()
                if (existing and source in PUBLISHERS and existing[6] == "HTML"
                        and accepts(source, url) and accepts(source, existing[1] or url)
                        and isinstance(existing[4], bytes)
                        and hashlib.sha256(existing[4]).hexdigest() == existing[3]):
                    # Old text may have been captured before the strict policy.
                    # Re-derive from immutable verified original, not old text.
                    row = publisher_html_capture(existing[4], existing[1] or url, source)
                    counts["reused"] += 1
                elif (existing
                        and (source not in PUBLISHERS or existing[6] != "HTML")
                        and (not source.startswith(("sec_8k_", "sec_filing_")) or (
                            existing[6] == "SEC_BUNDLE" and existing[0] == "COMPLETE"
                        ))
                        and classify(existing[5], url=url, digest=existing[2],
                                     sparse=existing[7]) == "TEXT_CANDIDATE"):
                    row = dict(zip(("status","source_url","body_sha256",
                                    "raw_sha256","raw_payload","body",
                                    "format","sparse_pages"), existing))
                    counts["reused"] += 1
                else:
                    if news_only and index_identity(url) is not None:
                        raise ContentError("SEC_CAPTURE_REQUIRES_SEC_JOB")
                    if source.startswith(("sec_8k_", "sec_filing_")) and owned and not os.environ.get(
                        "MARKET_EVENT_SEC_USER_AGENT", ""
                    ).strip():
                        raise ContentError("SEC_CONTACT_USER_AGENT_REQUIRED")
                    if source.startswith(("sec_8k_", "sec_filing_")):
                        try:
                            index_url = canonical_index(url, source)
                        except ValueError as exc:
                            raise ContentError(str(exc)) from exc
                        primary_name = None
                        if source.startswith("sec_filing_"):
                            with store.transaction() as db:
                                captured = db.execute("""
                                    SELECT c.payload,c.sha256,a.external_id
                                    FROM articles a JOIN captures c ON a.capture_id=c.id
                                    WHERE a.id=? AND c.source=a.source
                                """, (article_id,)).fetchone()
                            if captured and hashlib.sha256(captured[0]).hexdigest() == captured[1]:
                                primary_name = primary_from_submissions(captured[0], captured[2])
                        row = capture_sec(client, index_url, store=store,
                                          primary_name=primary_name)
                    elif fetch_original is not None:
                        row = capture(client, url, source=source, fetch_original=fetch_original)
                    else:
                        row = (capture(client, url, source=source)
                               if source in PUBLISHERS else capture(client, url))
            except PublisherBodyError as exc:
                error = str(exc)
                # The original is acquired but its article region is not verified.
                # Keep it for later structural recovery, do not publish it as body.
                row = {
                    "status": "REVIEW_REQUIRED" if exc.review_required else "INCOMPLETE",
                    "source_url": exc.url,
                    "body_sha256": None, "body": None,
                    "raw_sha256": hashlib.sha256(exc.payload).hexdigest(),
                    "raw_payload": exc.payload, "format": "HTML", "sparse_pages": "[]",
                }
            except (ContentError, httpx.HTTPError, OSError) as exc:
                error = _capture_error(exc, source)
                state = ("NON_ARTICLE" if error == "NON_ARTICLE_MEDIA_PAGE"
                         else "INCOMPLETE")
                row = {
                    "status": state, "source_url": None,
                    "body_sha256": None, "raw_sha256": None,
                    "raw_payload": None, "body": None, "format": None,
                    "sparse_pages": "[]",
                }
            observed = datetime.now(UTC).isoformat()
            if row.get("error_code"):
                error = str(row["error_code"])
            counts[str(row["status"]).lower()] += 1
            retry = ((datetime.now(UTC) + timedelta(hours=RETRY_HOURS)).isoformat()
                     if (row["status"] == "INCOMPLETE"
                         or row["format"] == "SEC_BUNDLE_PARTIAL")
                     and not (source in PUBLISHERS and error in PUBLISHER_NONRETRYABLE)
                     else None)
            with store.transaction() as db:
                if source.startswith(("sec_8k_", "sec_filing_")):
                    db.execute("""INSERT OR IGNORE INTO sec_body_versions
                        SELECT article_id,body_sha256,raw_sha256,raw_payload,body,observed_at,format
                        FROM article_full_text WHERE article_id=? AND body_sha256 IS NOT NULL
                        AND raw_sha256 IS NOT NULL AND raw_payload IS NOT NULL AND body IS NOT NULL
                        AND format IS NOT NULL""", (article_id,))
                if media_only or (news_only and source in PUBLISHERS):
                    db.execute("""INSERT OR IGNORE INTO media_body_versions
                        SELECT article_id,body_sha256,raw_sha256,raw_payload,body,observed_at,format
                        FROM article_full_text WHERE article_id=? AND body_sha256 IS NOT NULL
                        AND raw_sha256 IS NOT NULL AND raw_payload IS NOT NULL AND body IS NOT NULL
                        AND format IS NOT NULL""", (article_id,))
                db.execute("""
                    INSERT INTO article_full_text (
                        article_id,status,observed_at,content_url,
                        body_sha256,raw_sha256,raw_payload,body,format,
                        sparse_pages,error_code,retry_after
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(article_id) DO UPDATE SET
                        status=excluded.status,observed_at=excluded.observed_at,
                        content_url=excluded.content_url,
                        body_sha256=excluded.body_sha256,
                        raw_sha256=excluded.raw_sha256,
                        raw_payload=excluded.raw_payload,body=excluded.body,
                        format=excluded.format,sparse_pages=excluded.sparse_pages,
                        error_code=excluded.error_code,retry_after=excluded.retry_after
                """, (article_id, row["status"], observed, row["source_url"],
                      row["body_sha256"], row["raw_sha256"], row["raw_payload"],
                      row["body"], row["format"], row["sparse_pages"], error, retry))
    finally:
        if owned:
            client.close()
    # Hourly claims are scoped to exact IDs; reporting unrelated backlog
    # needlessly scans the corpus and mislabels a successful hourly batch.
    report_scope = scope
    report_params: tuple[int, ...] = ()
    if targeted_report and repair_ids is not None:
        report_scope += " AND a.id IN (" + ",".join("?" for _ in repair_ids) + ")"
        report_params = repair_ids
    with store.transaction() as db:
        pending = db.execute(f"""
            SELECT COUNT(*) FROM articles a
            LEFT JOIN article_full_text f ON f.article_id=a.id
            WHERE {report_scope} AND ((a.source GLOB 'sec_8k_[0-9]*' OR a.source GLOB 'sec_filing_[0-9]*') OR (a.source IN ('fed_monetary','fed_all','bok_all','bok_statistics',
                'bok_corrections') OR {MEDIA_SQL}))
              AND (f.article_id IS NULL OR f.status IN ('INCOMPLETE','REVIEW_REQUIRED')
                   OR f.format='SEC_BUNDLE_PARTIAL')
        """, report_params).fetchone()[0]
    with store.transaction() as db:
        review_sql = f"""
            SELECT COUNT(*) FROM articles a JOIN article_full_text f
            ON f.article_id=a.id WHERE (f.status='REVIEW_REQUIRED'
                  OR f.format='SEC_BUNDLE_PARTIAL') AND {report_scope}
              AND ((a.source GLOB 'sec_8k_[0-9]*' OR a.source GLOB 'sec_filing_[0-9]*') OR (a.source IN ('fed_monetary','fed_all','bok_all','bok_statistics',
                'bok_corrections') OR {MEDIA_SQL}
              ))
        """
        review_cursor = (db.execute(review_sql, report_params) if targeted_report else _metadata_query(
            db, review_sql, report_params, index="article_full_text_review_metadata_v1",
        ))
        review_pending = review_cursor.fetchone()[0]
        missing_or_failed = pending - review_pending
    return {
        "status": ("INCOMPLETE" if missing_or_failed else
                   "REVIEW_REQUIRED" if review_pending else "COMPLETE"),
        "attempted": len(rows), **counts,
        "pending_or_unverified": pending,
        "missing_or_failed": missing_or_failed,
        "review_pending": review_pending,
    }
