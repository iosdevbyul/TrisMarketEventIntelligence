"""Conservative reference candidates from official policy statements, never AI outputs."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from tris_market_event_intelligence.economic_impact import Assessment, Reference
from tris_market_event_intelligence.gemma_original_article_batch_cli import (
    evidence_passages,
    verified_articles,
)

RATE_ACTION = re.compile(
    r"decided to (raise|lower|reduce) the target range for the federal funds rate",
    re.IGNORECASE,
)
KOREAN_RATE_ACTION = re.compile(
    r"기준금리(?:를|가)\s*[^!?\n]{0,100}?"
    r"(인상|인하)(?:하기로\s*(?:결정|하였|했)|하였|하였다|했다|했)",
)
FED_STATEMENT = "federal reserve issues fomc statement"
BOK_POLICY_TERMS = ("통화정책방향", "기준금리", "금융통화위원회")
BOK_STATISTIC_TERMS = (
    "국내총생산", "경제성장률", "소비자물가", "생산자물가",
    "물가지수", "통화 및 유동성", "금융시장 동향",
)

# Explicit change in basis points only; do not infer a change from a rate level.
CHANGE = re.compile(r"by (\d+(?:\.\d+)?) basis points", re.IGNORECASE)
FRACTION_CHANGE = re.compile(
    r"by (1/4|1/2|3/4|1) percentage point", re.IGNORECASE,
)


def policy_change_bps(text: str) -> float | None:
    match = CHANGE.search(text)
    if match:
        return float(match.group(1))
    fraction = FRACTION_CHANGE.search(text)
    if fraction:
        return {"1/4": 25.0, "1/2": 50.0, "3/4": 75.0, "1": 100.0}[fraction.group(1)]
    return None


def event_family(article: dict[str, Any]) -> str | None:
    """Select official event releases; exclude minutes, corrections and news recaps."""
    source = article["source"]
    title = str(article.get("title") or "")
    if source in {"fed_monetary", "fed_all"}:
        if not title and source == "fed_monetary":
            # Legacy callers without title may only produce explicit action candidates.
            return "fed_rate_action"
        if title.strip().casefold() == FED_STATEMENT:
            return "fed_policy"
        return None
    if source == "bok_all":
        if any(term in title for term in BOK_POLICY_TERMS):
            return "bok_policy"
        if any(term in title for term in BOK_STATISTIC_TERMS):
            return "bok_statistics"
    if source == "bok_statistics" and any(term in title for term in BOK_STATISTIC_TERMS):
        return "bok_statistics"
    return None


def candidate(article: dict[str, Any]) -> Reference | None:
    """Draft policy mechanism labels; other official events remain review-only."""
    family = event_family(article)
    if family is None:
        return None
    passages = evidence_passages(article["body"])
    if not passages:
        return None

    passage = None
    direction = None
    change_bps = None
    target = ""
    mechanism = ""
    rationale = ""
    if family in {"fed_policy", "fed_rate_action"}:
        matches = [
            (p, m.group(1).lower())
            for p in passages if (m := RATE_ACTION.search(p["text"])) is not None
        ]
        if len({action for _, action in matches}) > 1:
            return None
        if matches:
            passage, action = matches[0]
            direction = "NEGATIVE" if action == "raise" else "POSITIVE"
            change_bps = policy_change_bps(passage["text"])
        elif family == "fed_rate_action":
            return None
        else:
            passage = next((p for p in passages if "federal funds rate" in p["text"].lower()), None)
        target = "Rate-sensitive corporate borrowers"
        mechanism = "Conditional US financing-cost channel, all else equal"
        rationale = "Official FOMC statement; no change direction inferred from a rate level."
    elif family == "bok_policy":
        matches = [
            (p, m.group(1))
            for p in passages if (m := KOREAN_RATE_ACTION.search(p["text"])) is not None
        ]
        if len({action for _, action in matches}) > 1:
            return None
        if matches:
            passage, action = matches[0]
            direction = "NEGATIVE" if action == "인상" else "POSITIVE"
        else:
            passage = next((p for p in passages if "기준금리" in p["text"]), None)
        target = "Korean rate-sensitive corporate borrowers"
        mechanism = "Conditional Korean financing-cost channel, all else equal"
        rationale = "Official BOK policy release; no action or net equity direction assumed."
    else:
        passage = next(
            (p for p in passages if any(term in p["text"] for term in BOK_STATISTIC_TERMS)),
            None,
        )
        target = "Broad Korean equities"
        mechanism = "Possible macroeconomic transmission; independent assessment required"
        rationale = "Official BOK statistical release; no economic direction inferred from level."

    if passage is None:
        return None
    return Reference(
        article_id=article["articleId"],
        body_sha256=article["bodySha256"],
        assessment=Assessment(
            target=target,
            has_impact=True if direction is not None else None,
            magnitude=None,
            direction=direction,
            mechanism=mechanism,
            evidence_id=passage["id"],
        ),
        status="DRAFT",
        reviewer="",
        rationale=(
            f"Event family: {family}. {rationale} Source excerpt: {passage['text']}"
            + f" | Explicit policy change (bps): {change_bps}."
            + " Economic exposure, surprises and offsets require independent review."
        ),
        rubric_version="economic-v1",
    )


def build_review_pack(
    articles: list[dict[str, Any]], drafts: list[Reference],
) -> list[dict[str, Any]]:
    """Source-only independent-review packets; never include model predictions."""
    by_id = {article["articleId"]: article for article in articles}
    packets: list[dict[str, Any]] = []
    seen: set[int] = set()
    for draft in drafts:
        if draft.status != "DRAFT" or draft.article_id in seen:
            raise ValueError("Expected unique unreviewed article drafts")
        seen.add(draft.article_id)
        article = by_id.get(draft.article_id)
        if article is None or article["bodySha256"] != draft.body_sha256:
            raise ValueError("Draft identity is absent or source hash changed")
        passages = evidence_passages(article["body"])
        excerpts = {p["id"]: p["text"] for p in passages}
        if draft.assessment.evidence_id not in excerpts:
            raise ValueError("Draft evidence no longer exists in original article")
        packets.append({
            "article_id": draft.article_id,
            "body_sha256": draft.body_sha256,
            "title": article["title"],
            "source": article["source"],
            "url": article["url"],
            "published_at": article["publishedAt"],
            "event_family": event_family(article),
            "review_status": "REVIEW_REQUIRED",
            "draft_assessment": draft.assessment.model_dump(),
            "draft_rationale": draft.rationale,
            "source_evidence_id": draft.assessment.evidence_id,
            "source_evidence_excerpt": excerpts[draft.assessment.evidence_id],
            "available_source_passages": passages,
        })
    return packets


class ReviewDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    article_id: int
    body_sha256: str
    reviewer: str
    rationale: str
    assessment: Assessment


def apply_reviews(
    drafts: list[Reference], decisions: list[ReviewDecision],
) -> list[Reference]:
    """Explicit external review; no model call and no automatic verification."""
    pending = {(r.article_id, r.body_sha256): r for r in drafts}
    if len(pending) != len(drafts) or any(r.status != "DRAFT" for r in drafts):
        raise ValueError("Expected unique draft references")
    reviewed = {}
    for decision in decisions:
        key = (decision.article_id, decision.body_sha256)
        if key not in pending or key in reviewed:
            raise ValueError("Unknown or duplicate review")
        draft = pending[key]
        if not decision.reviewer.strip() or not decision.rationale.strip():
            raise ValueError("Reviewer and rationale required")
        if decision.assessment.has_impact is None:
            raise ValueError("Unresolved relevance cannot be verified")
        if decision.assessment.evidence_id != draft.assessment.evidence_id:
            raise ValueError("Review must preserve source evidence")
        reviewed[key] = draft.model_copy(update={
            "status": "VERIFIED", "reviewer": decision.reviewer,
            "rationale": (
                draft.rationale + " | Review: " + decision.rationale
                + (
                    " | Target revised from " + draft.assessment.target
                    + " to " + decision.assessment.target
                    if decision.assessment.target != draft.assessment.target else ""
                )
            ),
            "assessment": decision.assessment,
        })
    return [reviewed.get(key, draft) for key, draft in pending.items()]


def source_audit(articles: list[dict[str, Any]]) -> dict[str, Any]:
    """Audit actual source coverage before extending conservative label rules."""
    sources = Counter(str(article["source"]) for article in articles)
    fed = []
    family_counts: Counter[str] = Counter()
    family_candidates: Counter[str] = Counter()
    direction_candidates = unresolved_candidates = 0
    for article in articles:
        family = event_family(article)
        draft = candidate(article) if family is not None else None
        if family is not None:
            family_counts[family] += 1
            if draft is not None:
                family_candidates[family] += 1
                if draft.assessment.direction is None:
                    unresolved_candidates += 1
                else:
                    direction_candidates += 1
        if article["source"] != "fed_monetary":
            continue
        fed.append({
            "article_id": article["articleId"],
            "published_at": article["publishedAt"],
            "title": article["title"],
            "candidate": draft is not None,
            "explicit_direction_candidate": (
                draft is not None and draft.assessment.direction is not None
            ),
        })
    return {
        "articles_examined": len(articles),
        "source_counts": dict(sorted(sources.items(), key=lambda entry: (-entry[1], entry[0]))),
        "fed_articles": fed,
        "fed_action_candidates": sum(entry["explicit_direction_candidate"] for entry in fed),
        "fed_review_only_candidates": sum(
            entry["candidate"] and not entry["explicit_direction_candidate"] for entry in fed
        ),
        "event_family_counts": dict(sorted(family_counts.items())),
        "event_family_candidates": dict(sorted(family_candidates.items())),
        "directional_drafts": direction_candidates,
        "review_only_unresolved_drafts": unresolved_candidates,
    }


def choose_candidates(
    candidates: list[tuple[str, Reference]], *, limit: int, balanced: bool,
) -> list[tuple[str, Reference]]:
    """Deterministic release-family selection, without looking at model outputs."""
    if not balanced:
        return candidates[:limit]
    by_family: dict[str, list[Reference]] = {}
    for family, reference in candidates:
        by_family.setdefault(family, []).append(reference)
    ordered: list[tuple[str, Reference]] = []
    families = sorted(by_family)
    while len(ordered) < limit and any(by_family.values()):
        for family in families:
            if by_family[family] and len(ordered) < limit:
                ordered.append((family, by_family[family].pop(0)))
    return ordered


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path)
    parser.add_argument("--drafts", type=Path)
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--audit-sources", action="store_true")
    parser.add_argument(
        "--review-pack", action="store_true",
        help="Export source-grounded independent review packets from --db and --drafts",
    )
    parser.add_argument(
        "--balanced", action="store_true",
        help="With --scan-all, round-robin across official event families before limiting",
    )
    parser.add_argument(
        "--scan-all", action="store_true",
        help="Scan all verified articles and select up to --limit eligible draft candidates",
    )
    args = parser.parse_args()
    if args.review_pack:
        if not args.db or not args.drafts or args.reviews or args.audit_sources:
            parser.error("--review-pack requires --db and --drafts, without --reviews")
        articles, coverage = verified_articles(args.db, None)
        drafts = [Reference.model_validate(r) for r in json.loads(args.drafts.read_text())]
        packets = build_review_pack(articles, drafts)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(packets, stream, ensure_ascii=False, indent=2)
        print(json.dumps({
            "coverage": coverage, "review_packets": len(packets), "verified": 0,
        }))
        return
    if args.drafts or args.reviews:
        if not args.drafts or not args.reviews or args.db:
            parser.error("Provide --drafts and --reviews without --db")
        drafts = [Reference.model_validate(r) for r in json.loads(args.drafts.read_text())]
        decisions = [
            ReviewDecision.model_validate(r) for r in json.loads(args.reviews.read_text())
        ]
        reviewed = apply_reviews(drafts, decisions)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump([r.model_dump() for r in reviewed], stream, indent=2)
        print(json.dumps({"verified": sum(r.status == "VERIFIED" for r in reviewed),
                          "total": len(reviewed)}))
        return
    if not args.db:
        parser.error("--db is required for candidate generation")
    if not 1 <= args.limit <= 1000:
        raise ValueError("Limit must be 1..1000")
    if args.balanced and not args.scan_all:
        parser.error("--balanced requires --scan-all")
    articles, coverage = verified_articles(
        args.db, None if args.scan_all or args.audit_sources else args.limit,
    )
    if args.audit_sources:
        report = {"coverage": coverage, **source_audit(articles)}
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
        print(json.dumps({
            "articles_examined": report["articles_examined"],
            "source_counts": report["source_counts"],
            "fed_action_candidates": report["fed_action_candidates"],
            "event_family_counts": report["event_family_counts"],
            "event_family_candidates": report["event_family_candidates"],
            "directional_drafts": report["directional_drafts"],
            "review_only_unresolved_drafts": report["review_only_unresolved_drafts"],
        }))
        return
    candidates: list[tuple[str, Reference]] = []
    seen_body_hashes: set[str] = set()
    duplicate_candidates = 0
    eligible_source = 0
    examined = 0
    for article in articles:
        examined += 1
        if article["source"] == "fed_monetary":
            eligible_source += 1
        ref = candidate(article)
        if ref is not None:
            if ref.body_sha256 in seen_body_hashes:
                duplicate_candidates += 1
                continue
            seen_body_hashes.add(ref.body_sha256)
            candidates.append((event_family(article) or "unknown", ref))
            if args.scan_all and not args.balanced and len(candidates) >= args.limit:
                break
    selected = choose_candidates(candidates, limit=args.limit, balanced=args.balanced)
    family_counts = Counter(family for family, _ in selected)
    references = [ref.model_dump() for _, ref in selected]
    unresolved_drafts = sum(ref.assessment.direction is None for _, ref in selected)
    directional_drafts = len(selected) - unresolved_drafts
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(references, stream, ensure_ascii=False, indent=2)
    print(json.dumps({
        "coverage": coverage,
        "selection_mode": "eligible_candidates" if args.scan_all else "first_articles",
        "articles_examined": examined,
        "fed_source_examined": eligible_source,
        "draft_candidates": len(references),
        "eligible_candidates_examined": len(candidates),
        "duplicate_candidate_bodies": duplicate_candidates,
        "balanced": args.balanced,
        "event_family_candidates": dict(sorted(family_counts.items())),
        "directional_drafts": directional_drafts,
        "review_only_unresolved_drafts": unresolved_drafts,
        "verified": 0,
        "unmatched_examined": examined - len(candidates) - duplicate_candidates,
        "eligible_candidates_not_selected": len(candidates) - len(references),
        "scan_exhausted": examined == len(articles),
    }))


if __name__ == "__main__":
    main()
