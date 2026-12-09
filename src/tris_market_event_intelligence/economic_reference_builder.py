"""Conservative reference candidates from official policy statements, never AI outputs."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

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
CHANGE = re.compile(r"by (\\d+(?:\\.\\d+)?) basis points", re.IGNORECASE)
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=30)
    args = parser.parse_args()
    if not 1 <= args.limit <= 1000:
        raise ValueError("Limit must be 1..1000")
    articles, coverage = verified_articles(args.db, args.limit)
    references = []
    for article in articles:
        ref = candidate(article)
        if ref is not None:
            references.append(ref.model_dump())
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(references, stream, ensure_ascii=False, indent=2)
    print(json.dumps({
        "coverage": coverage, "draft_candidates": len(references),
        "verified": 0, "unmatched": len(articles) - len(references),
    }))


if __name__ == "__main__":
    main()
