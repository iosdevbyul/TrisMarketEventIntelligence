"""Literal facts from one supported SEC Form 4 text representation."""

from __future__ import annotations

import re
from decimal import Decimal

_PREFIX = "/ownershipDocument/"
_FORM = re.compile(r"^/ownershipDocument/documentType: 4(?:/A)?[ \t]*\r?$", re.MULTILINE)
_FIELD = re.compile(
    r"^/ownershipDocument/(nonDerivativeTable/nonDerivativeTransaction|"
    r"derivativeTable/derivativeTransaction)/([^:]+):[ 	]*(.*)$"
)
_FIELDS = {
    "securityTitle/value": "security",
    "transactionDate/value": "date",
    "transactionCoding/transactionCode": "code",
    "transactionAmounts/transactionAcquiredDisposedCode/value": "side",
    "transactionAmounts/transactionShares/value": "shares",
    "transactionAmounts/transactionPricePerShare/value": "pricePerShare",
    "postTransactionAmounts/sharesOwnedFollowingTransaction/value": "postTransactionShares",
    "ownershipNature/directOrIndirectOwnership/value": "ownership",
}
_METHODS = {
    "S": ("SALE", "D"),
    "P": ("PURCHASE", "A"),
    "F": ("DELIVERY_OR_WITHHOLDING", "D"),
    "A": ("GRANT_OR_AWARD", "A"),
}
_NUMBER = re.compile(r"[0-9]+(?:\.[0-9]+)?")


def form4_facts(body: str, *, source: str, truncated: bool = False) -> list[dict[str, str]]:
    """Keep each transaction separate; never infer trades from holding-only rows."""
    if (not source.startswith("sec_filing_") or truncated or len(body) > 12000
            or not body.startswith(_PREFIX) or len(_FORM.findall(body)) != 1):
        return []
    transactions: list[dict[str, str]] = []
    row: dict[str, str] | None = None
    scope = ""
    for line in body.splitlines():
        match = _FIELD.fullmatch(line)
        if not match:
            row = None
            continue
        table, path, value = match.groups()
        value = value.strip()
        field = _FIELDS.get(path)
        if field == "security":
            if not value or len(value) > 120:
                return []
            row = {"security": value, "table": table.split("/")[0]}
            transactions.append(row)
            scope = table
        elif field is not None:
            if row is None or scope != table or field in row or len(value) > 40:
                return []
            if (field in {"shares", "pricePerShare", "postTransactionShares"}
                    and not _NUMBER.fullmatch(value)):
                continue
            if field == "ownership" and value not in {"D", "I"}:
                continue
            row[field] = value
    for row in transactions:
        method, side = _METHODS.get(row.get("code", ""), ("UNKNOWN", ""))
        row["kind"] = method if row.get("side") == side else "UNKNOWN"
    return transactions

# Source spans are deliberately not interpreted as law, clinical approval, or realized results.
_BOUNDARY = re.compile(r'(?<=[.!?。])(?=\s+(?:[A-Z0-9가-힣]|["“‘]))\s+|\n+')
_SURVEY = re.compile(r"\b(?:survey|poll)\b|설문조사|여론조사|응답자|응답했", re.IGNORECASE)
_SAMPLE = re.compile(r"(?:voters|adults|respondents|유권자|성인|명).{0,40}"
                     r"(?:대상|참여|polled|surveyed)|surveyed.{0,80}(?:voters|adults)",
                     re.IGNORECASE)
_RATE = re.compile(
    r"(?<![\d.])([+-]?\d+(?:\.\d+)?)\s*"
    r"(percentage[ -]points?|%\s*(?:포인트|p)|퍼센트포인트|%|％|percent\b)",
    re.IGNORECASE,
)
_CHANGE = re.compile(
    r"^(?P<period>1년 전|지난해|작년|직전 분기|(?:one year|a year|last year|"
    r"the previous quarter)(?: ago)?)\b",
    re.IGNORECASE,
)
_UP = re.compile(r"높(?:다|았다)|늘(?:었다|어났다)|상승|higher|rose|increase", re.IGNORECASE)
_DOWN = re.compile(r"낮(?:다|았다)|줄(?:었다|어들었다)|하락|lower|fell|decreas", re.IGNORECASE)
_EVENT = re.compile(
    r"승인받|시험계획|허가|시행|상임위|확정|제안|추진 중|계획이다|아직|전망|"
    r"\b(?:approved|cleared|pending|proposal|not yet|intends|expects)\b",
    re.IGNORECASE,
)


def _clauses(body: str) -> list[dict[str, int | str]]:
    spans: list[dict[str, int | str]] = []
    end = 0
    for match in [*_BOUNDARY.finditer(body), None]:
        stop = match.start() if match else len(body)
        fragment = body[end:stop]
        visible = fragment.strip()
        if visible:
            first = end + len(fragment) - len(fragment.lstrip())
            spans.append({"start": first, "end": first + len(visible), "text": visible})
        end = match.end() if match else len(body)
    return spans


def _rates(text: str) -> list[dict[str, str]]:
    return [{"value": m.group(1), "unit": (
        "PERCENT" if m.group(2).lower() in {"%", "％", "percent"} else "PERCENTAGE_POINT"
    )} for m in _RATE.finditer(text)]


def survey_evidence(body: str) -> dict:
    """Return original statements; compare periods only with a unique, reconciled base.

    The reported sample is a separate quotation, not the assumed denominator
    for every response. In particular, a subset is never expanded to all voters.
    """
    signals = len(_SURVEY.findall(body))
    if not signals:
        return {}
    clauses = _clauses(body)
    measurements = []
    sample = [span for span in clauses if _SAMPLE.search(str(span["text"]))]
    if signals < 2 and not sample:
        return {}
    for index, span in enumerate(clauses):
        line = str(span["text"])
        values = _rates(line)
        if not values or len(line) > 420:
            continue
        measurement = {**span, "numbers": values}
        period = _CHANGE.match(line)
        if period and any(i["unit"] == "PERCENTAGE_POINT" for i in values):
            measurement["comparisonStatus"] = "BASIS_UNRESOLVED"
            last_span = clauses[index - 1] if index else {}
            previous = _rates(str(last_span.get("text", "")))
            percent = [i for i in values if i["unit"] == "PERCENT"]
            points = [i for i in values if i["unit"] == "PERCENTAGE_POINT"]
            if (len(last_span.get("text", "")) <= 420 and len(previous) == len(percent)
                    == len(points) == 1 and previous[0]["unit"] == "PERCENT"):
                delta = Decimal(previous[0]["value"]) - Decimal(percent[0]["value"])
                magnitude = abs(Decimal(points[0]["value"]))
                up, down = bool(_UP.search(line)), bool(_DOWN.search(line))
                if (abs(delta) == magnitude and ((delta > 0 and up and not down)
                                                 or (delta < 0 and down and not up))):
                    measurement["comparisonStatus"] = "MATCHING_NEIGHBOUR"
                    measurement["priorPeriodText"] = period.group("period")
                    measurement["basisStatement"] = last_span
        measurements.append(measurement)
    if len(measurements) < 2:
        return {}
    return {"kind": "SURVEY_EXCERPTS", "measurements": measurements[:12],
            "reportedSamples": sample[:3], "additionalMeasurementsOmitted": len(measurements) > 12}


def event_qualifiers(body: str) -> list[dict]:
    """Pin original wording when a story contains both an actual and a possible action."""
    clauses = [span for span in _clauses(body) if len(str(span["text"])) <= 420
               and _EVENT.search(str(span["text"]))]
    if len(clauses) < 2:
        return []
    return clauses[:5]


def _header_value(body: str, path: str) -> str | None:
    prefix = _PREFIX + path + ":"
    values = [line[len(prefix):].strip() for line in body.splitlines() if line.startswith(prefix)]
    return values[0] if len(values) == 1 and 0 < len(values[0]) <= 120 else None


def source_facts(body: str, *, source: str, truncated: bool) -> dict:
    """Return only trusted, code-created factual aids; not a model quality verdict."""
    records = form4_facts(body, source=source, truncated=truncated)
    if records:
        issuer = _header_value(body, "issuer/issuerName")
        person = _header_value(body, "reportingOwner/reportingOwnerId/rptOwnerName")
        # Form 4 may cover multiple reporting owners: never assign a transaction
        # to an individual unless the captured form has exactly one name.
        tax = any(re.search(r"\b(?:tax(?:es)?|tax liability)\b", line, re.IGNORECASE)
                  for line in body.splitlines() if line.startswith(_PREFIX + "footnotes/footnote:"))
        return {"kind": "FORM4_TRANSACTIONS", "issuer": issuer, "reportingPerson": person,
                "filingContainsTaxFootnote": tax, "transactionCount": len(records),
                "transactions": records}
    if source.startswith("sec_filing_") and _FORM.search(body):
        return {"kind": "FORM4_REVIEW_REQUIRED", "reason": "TRANSACTIONS_NOT_RELIABLY_PARSED"}
    if truncated:
        parts = _clauses(body)
        body = body[:int(parts[-2]["end"])] if len(parts) >= 2 else ""
    facts = survey_evidence(body)
    if facts:
        return {**facts, "truncatedExcerpt": truncated}
    qualifiers = event_qualifiers(body)
    return {"kind": "EVENT_EXCERPTS", "statements": qualifiers} if qualifiers else {}


_KIND_LABEL = {
    "SALE": "매도",
    "PURCHASE": "매수",
    "DELIVERY_OR_WITHHOLDING": "행사가격 또는 세금 충당용 인도·원천징수",
    "GRANT_OR_AWARD": "부여·보상",
    "UNKNOWN": "거래 유형 미확인",
}


def grounded_summary(facts: dict) -> str | None:
    """Deterministic factual rendering. No invented owner, issuer, period or qualifier."""
    if facts["kind"] == "FORM4_TRANSACTIONS":
        label = " · ".join(str(facts[k]) for k in ("issuer", "reportingPerson") if facts[k])
        rows = []
        for i, item in enumerate(facts["transactions"], start=1):
            tags = [f"{i}. {_KIND_LABEL[item['kind']]}", item["security"],
                    f"코드 {item.get('code', '미확인')}/{item.get('side', '미확인')}"]
            for key, ko in (("shares", "거래 수량"), ("pricePerShare", "주당 보고 가격"),
                            ("postTransactionShares", "거래 후 보유 수량"),
                            ("ownership", "소유 구분"), ("date", "거래일")):
                if key in item:
                    value = {"D": "직접", "I": "간접"}.get(item[key], item[key])
                    tags.append(f"{ko} {value}")
                elif key in {"shares", "postTransactionShares"}:
                    tags.append(f"{ko} 미확인")
            rows.append(" · ".join(tags))
        return f"{label + ': ' if label else ''}공시 거래 {len(rows)}건\n" + "\n".join(rows)
    if facts["kind"] == "FORM4_REVIEW_REQUIRED":
        return "공시의 거래 행을 확실히 확인할 수 없어 거래 유형과 건수 판단을 보류합니다."
    if facts["kind"] == "SURVEY_EXCERPTS":
        lines = [str(item["text"]) for item in facts["reportedSamples"]]
        quoted = set(lines)
        for item in facts["measurements"]:
            if item["text"] in quoted:
                continue
            if item.get("comparisonStatus") == "BASIS_UNRESOLVED":
                lines.append(f"{item['text']} (비교 기준 확인 필요)")
            else:
                lines.append(str(item["text"]))
            quoted.add(item["text"])
        header = "설문 기사 내 수치 원문 발췌"
        return header + "\n" + "\n".join(lines)
    return None
