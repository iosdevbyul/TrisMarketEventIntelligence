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
    r"decided to (raise|lower) the target range for the federal funds rate",
    re.IGNORECASE,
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


def candidate(article: dict[str, Any]) -> Reference | None:
    """A conditional financing-cost channel, not a net equity-market prediction."""
    if article["source"] != "fed_monetary":
        return None
    passages = evidence_passages(article["body"])
    matches = [(p, RATE_ACTION.search(p["text"])) for p in passages]
    actions = [(p, m.group(1).lower()) for p, m in matches if m is not None]
    if not actions or len({action for _, action in actions}) != 1:
        return None
    passage, action = actions[0]
    direction = "NEGATIVE" if action == "raise" else "POSITIVE"
    change_bps = policy_change_bps(passage["text"])
    return Reference(
        article_id=article["articleId"],
        body_sha256=article["bodySha256"],
        assessment=Assessment(
            target="Rate-sensitive corporate borrowers",
            has_impact=True,
            magnitude=None,
            direction=direction,
            mechanism="Conditional financing-cost channel, all else equal",
            evidence_id=passage["id"],
        ),
        status="DRAFT",
        reviewer="",
        rationale=(
            "Official policy action candidate: " + passage["text"]
            + f" | Explicit policy change (bps): {change_bps}."
            + " Exposure, repricing, duration and offsets require independent review."
        ),
        rubric_version="economic-v1",
    )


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
        if (decision.assessment.target != draft.assessment.target
                or decision.assessment.evidence_id != draft.assessment.evidence_id):
            raise ValueError("Review must preserve source target and evidence")
        reviewed[key] = draft.model_copy(update={
            "status": "VERIFIED", "reviewer": decision.reviewer,
            "rationale": draft.rationale + " | Review: " + decision.rationale,
            "assessment": decision.assessment,
        })
    return [reviewed.get(key, draft) for key, draft in pending.items()]


def source_audit(articles: list[dict[str, Any]]) -> dict[str, Any]:
    """Audit actual source coverage before extending conservative label rules."""
    sources = Counter(str(article["source"]) for article in articles)
    fed = []
    for article in articles:
        if article["source"] != "fed_monetary":
            continue
        fed.append({
            "article_id": article["articleId"],
            "published_at": article["publishedAt"],
            "title": article["title"],
            "candidate": candidate(article) is not None,
        })
    return {
        "articles_examined": len(articles),
        "source_counts": dict(sorted(sources.items(), key=lambda entry: (-entry[1], entry[0]))),
        "fed_articles": fed,
        "fed_action_candidates": sum(entry["candidate"] for entry in fed),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path)
    parser.add_argument("--drafts", type=Path)
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--audit-sources", action="store_true")
    parser.add_argument(
        "--scan-all", action="store_true",
        help="Scan all verified articles and select up to --limit eligible draft candidates",
    )
    args = parser.parse_args()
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
        }))
        return
    references = []
    eligible_source = 0
    examined = 0
    for article in articles:
        examined += 1
        if article["source"] == "fed_monetary":
            eligible_source += 1
        ref = candidate(article)
        if ref is not None:
            references.append(ref.model_dump())
            if args.scan_all and len(references) >= args.limit:
                break
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(references, stream, ensure_ascii=False, indent=2)
    print(json.dumps({
        "coverage": coverage,
        "selection_mode": "eligible_candidates" if args.scan_all else "first_articles",
        "articles_examined": examined,
        "fed_source_examined": eligible_source,
        "draft_candidates": len(references),
        "verified": 0,
        "unmatched_examined": examined - len(references),
        "scan_exhausted": examined == len(articles),
    }))


if __name__ == "__main__":
    main()
