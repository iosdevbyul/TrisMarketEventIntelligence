"""Extract bounded, literal news facts without guessing their relationships."""

from __future__ import annotations

import re
from decimal import Decimal, localcontext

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
# Only link separate statements in one explicit and repeatable source form.
# A nearby number, even one with exact arithmetic, supplies no question or population.
_EN_SCOPED_RATE = re.compile(
    r"among (?P<population>[^,.;:]{3,100}), "
    r"(?P<rate>[0-9]+(?:\.[0-9]+)?)% (?P<metric>[^,.;:]{3,140})",
    re.IGNORECASE,
)
_EN_RECONCILIATION = re.compile(
    r"the current rate is (?P<delta>[0-9]+(?:\.[0-9]+)?) "
    r"percentage points? (?P<direction>higher|lower)\.?",
    re.IGNORECASE,
)
_MOCK = re.compile(r"모의\s*지원|\bmock (?:college |university )?applications?\b", re.IGNORECASE)
_MOCK_COUNT = re.compile(
    r"[0-9](?:\s*만\s*[0-9,]+)?\s*(?:건|명)(?=$|[^가-힣]|[이은을의으로에가과])|"
    r"\b[0-9][0-9,]* (?:mock applications|mock applicants)\b", re.IGNORECASE,
)

_ACTUAL_ADMISSIONS = re.compile(
    r"(?:실제|최종)\s*(?:(?:정시|대입)\s*)?(?:지원|접수|합격|등록|모집)|"
    r"\bactual (?:applications|admissions|enrollment)\b", re.IGNORECASE,
)
_ACADEMIC_PERIOD = re.compile(r"[0-9]{4}\s*학년도|\bacademic year [0-9]{4}\b", re.IGNORECASE)

# The broad match intentionally keeps malformed compounds together; the stricter
# component parser rejects them rather than interpreting a valid-looking suffix.
_AMOUNT_NUM = r"[0-9][0-9,]*(?:\.[0-9]+)?"
_KRW_BIG = {"조": 10**12, "억": 10**8, "만": 10**4}
_KRW_SMALL = {"천": 10**3, "백": 100, "십": 10}
_KRW_TOKEN = re.compile(rf"{_AMOUNT_NUM}|[조억만천백십]|[ \t]+")
_WON = re.compile(
    r"(?<![0-9A-Za-z.,~∼–—−+\-])(?P<sign>[+−-]?)(?P<parts>[0-9][0-9., \t조억만천백십]{0,93})원"
    r"(?![0-9A-Za-z원])"
)
_RANGE_LEFT = re.compile(r"[0-9조억만천백십]\s*[~∼–—-]\s*$")
_KRW_PLAN = re.compile(
    r"예정|계획|제안|확정|목표|\b(?:intends|planned|pending|targets?)\b", re.IGNORECASE,
)
_AMT_VALID = re.compile(r"(?:[0-9]{1,3}(?:,[0-9]{3}){1,5}|[0-9]{1,16})(?:\.[0-9]{1,6})?")
_WESTERN_WON = re.compile(
    rf"(?<![0-9A-Za-z.,+−-])(?:(?P<prefixSign>[+−-]?)(?:₩|KRW)\s*"
    rf"(?P<leading>[+−-]?{_AMOUNT_NUM})"
    rf"(?:\s*(?P<leadingScale>trillion|billion|million|thousand)\b)?|"
    rf"(?P<trailing>[+−-]?{_AMOUNT_NUM})(?:\s*(?P<trailingScale>trillion|billion|million|thousand))?"
    r"[-\s]*(?:KRW|(?:(?:South )?Korean )?won)\b)", re.IGNORECASE,
)
_WESTERN_SCALE = {"trillion": 10**12, "billion": 10**9, "million": 10**6, "thousand": 1000}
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


def _explicit_comparison(previous: str, prior_clause: str) -> bool:
    if len(previous) > 420:
        return False
    first, sep, change = prior_clause.strip().lstrip(",").partition(";")
    current = _EN_SCOPED_RATE.fullmatch(previous.rstrip("."))
    past = _EN_SCOPED_RATE.fullmatch(first.strip())
    reconciled = _EN_RECONCILIATION.fullmatch(change.strip())
    if not (current and sep and past and reconciled):
        return False
    for key in ("population", "metric"):
        if current[key].casefold().split() != past[key].casefold().split():
            return False
    delta = Decimal(current["rate"]) - Decimal(past["rate"])
    signed = Decimal(reconciled["delta"]) * (1 if reconciled["direction"].lower() == "higher" else -1)
    return delta != 0 and delta == signed


def survey_evidence(body: str) -> dict:
    """Return original statements, with no guessed joint population or period."""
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
            if _explicit_comparison(str(last_span.get("text", "")), line[period.end():]):
                measurement["comparisonStatus"] = "SOURCE_IDENTIFIED_BASIS"
                measurement["priorPeriodText"] = period.group("period")
                measurement["basisStatement"] = last_span
        measurements.append(measurement)
    if len(measurements) < 2:
        return {}
    return {"kind": "SURVEY_EXCERPTS", "measurements": measurements[:12],
            "reportedSamples": sample[:3], "additionalMeasurementsOmitted": len(measurements) > 12}


def _mock_application_evidence(body: str) -> dict:
    # A sentence must itself label the activity as mock. Do not inherit that
    # status onto later clauses documenting actual openings or accepted applicants.
    spans = [span for span in _clauses(body) if len(line := str(span["text"])) <= 420
             and _MOCK.search(line) and not _ACTUAL_ADMISSIONS.search(line)]
    matches = [span for span in spans if _MOCK_COUNT.search(str(span["text"]))]
    if len(matches) < 2 or not any(_rates(str(span["text"])) for span in matches):
        return {}
    # Include any earlier explicitly named academic period without assigning
    # it to a measurement that the source has not linked.
    period = next((span for span in spans if span["start"] < matches[0]["start"]
                   and _ACADEMIC_PERIOD.search(str(span["text"]))), None)
    return {"kind": "MOCK_APPLICATION_EXCERPTS",
            "statements": ([period] if period else []) + matches[:6]}


def _won_number(parts: str) -> Decimal | None:
    tokens = [match[0] for match in _KRW_TOKEN.finditer(parts) if match[0].strip()]
    if "".join(tokens) != parts.replace(" ", "").replace("\t", ""):
        return None
    if sum(token[0].isdigit() for token in tokens) > 1 and any("." in t for t in tokens):
        return None
    total, group, pending = Decimal(0), Decimal(0), None
    big_limit, small_limit = 10**13, 10**4
    for token in tokens:
        if _AMT_VALID.fullmatch(token):
            if pending is not None:
                return None
            pending = Decimal(token.replace(",", ""))
        elif token in _KRW_SMALL:
            weight = _KRW_SMALL[token]
            if pending is None or weight >= small_limit or pending > 9:
                return None
            group += pending * weight
            pending, small_limit = None, weight
        elif token in _KRW_BIG:
            weight = _KRW_BIG[token]
            component = group + (pending or 0)
            if (weight >= big_limit or pending is None and not group
                    or pending is not None and group and pending >= small_limit
                    or total and component * weight >= big_limit):
                return None
            total += component * weight
            group, pending, big_limit, small_limit = Decimal(0), None, weight, 10**4
        else:
            return None
    if pending is not None and (group and pending >= small_limit or total and pending >= big_limit):
        return None
    return total + group + (pending or 0)


def _krw_values(text: str) -> list[dict]:
    found = []
    for match in _WON.finditer(text):
        if _RANGE_LEFT.search(text[max(0, match.start() - 16):match.start()]):
            continue
        with localcontext() as context:
            context.prec = 48
            amount = _won_number(match["parts"])
            if amount is not None and match["sign"] in {"-", "−"}:
                amount = -amount
        if amount is not None:
            found.append({"start": match.start(), "end": match.end(), "text": match[0],
                          "currency": "KRW", "amountWon": format(amount, "f"),
                          "scaled": any(c in _KRW_BIG or c in _KRW_SMALL for c in match["parts"])})
    return found


def _krw_evidence(body: str) -> dict:
    clauses = _clauses(body)
    statements = []
    for span in clauses:
        line = str(span["text"])
        if len(line) > 420:
            continue
        amounts = _krw_values(line)
        if amounts:
            statements.append({**span, "amounts": amounts})
    if not any(a["scaled"] for span in statements for a in span["amounts"]):
        return {}
    # Keep timing/plan qualification intact. These are exact quotes, not proof
    # that a different statement or amount has the same scope.
    head = [span for span in clauses[:2] if len(str(span["text"])) <= 420]
    qualifiers = [span for span in clauses if len(line := str(span["text"])) <= 420
                  and _KRW_PLAN.search(line)][:6]
    return {
        "kind": "KRW_EXCERPTS", "statements": statements[:8],
        "context": sorted({span["start"]: span for span in head + qualifiers}.values(),
                          key=lambda span: span["start"]),
        "amountStatementsOmitted": len(statements) > 8,
    }


def _unsupported_draft_krw(draft: str, facts: dict) -> bool:
    known = {Decimal(value["amountWon"])
             for span in facts["statements"] for value in span["amounts"]}
    if any(Decimal(value["amountWon"]) not in known for value in _krw_values(draft)):
        return True
    for match in _WESTERN_WON.finditer(draft):
        number = match["leading"] or match["trailing"]
        scale = (match["leadingScale"] or match["trailingScale"] or "").lower()
        sign = match["prefixSign"] or ""
        digits = number.lstrip("+−-")
        negative = sign in {"-", "−"} or number[0] in {"-", "−"}
        if not _AMT_VALID.fullmatch(digits):
            return True
        with localcontext() as context:
            context.prec = 48
            normalized = Decimal(digits.replace(",", "")) * _WESTERN_SCALE.get(scale, 1)
            if (normalized.copy_negate() if negative else normalized) not in known:
                return True
    return False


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
    facts = _mock_application_evidence(body) or survey_evidence(body) or _krw_evidence(body)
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


def grounded_summary(facts: dict, *, draft: str = "") -> str | None:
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
    if facts["kind"] == "MOCK_APPLICATION_EXCERPTS":
        return "모의지원 수치 원문 발췌 (실제 지원·등록과 다름)\n" + "\n".join(
            str(span["text"]) for span in facts["statements"]
        )
    if facts["kind"] == "KRW_EXCERPTS" and _unsupported_draft_krw(draft, facts):
        by_offset = {span["start"]: span["text"] for span in facts["context"] + facts["statements"]}
        return "금액과 관련 조건 원문 발췌\n" + "\n".join(
            str(by_offset[offset]) for offset in sorted(by_offset)
        )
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


# Every displayed event fact is a verbatim source span rather than model prose.
# These roles are extraction hints, not a semantic correctness guarantee.
EVENT_FACT_LIMITS = {"actorAction": 3, "eventStatus": 3, "conditions": 9}


def event_source_spans(body: str, *, truncated: bool) -> tuple[list[dict], bool]:
    spans = _clauses(body)
    if truncated:
        spans = spans[:-1]
    offered = []
    budget = 6200
    # Whole statements only. If the text is long, retain some tail context and
    # distribute the remaining budget through the body rather than a lead cut.
    order = list(range(len(spans)))
    if len(spans) > 16 or sum(len(span["text"]) for span in spans) > budget:
        order = []
        if spans:
            order.extend([0, len(spans) - 1])
            for i in range(1, 45):
                index = round(i * (len(spans) - 1) / 45)
                if index not in order:
                    order.append(index)
    for i in order:
        span = spans[i]
        text = span["text"]
        if len(text) > min(650, budget) or not any(char.isalnum() for char in text):
            continue
        offered.append(span)
        budget -= len(text)
    offered.sort(key=lambda span: span["start"])
    return [{"id": f"F{i}", **span} for i, span in enumerate(offered, 1)], (
        truncated or len(offered) < len(spans)
    )


def verify_event_selection(selection: object, offered: list[dict], *, body: str) -> dict:
    """Resolve a model's identifiers against immutable, bounded source offsets."""
    if not isinstance(selection, dict) or set(selection) != set(EVENT_FACT_LIMITS):
        raise ValueError("EVENT_PACKET_SHAPE")
    by_id = {span["id"]: span for span in offered}
    packet: dict[str, list[dict]] = {}
    for role, limit in EVENT_FACT_LIMITS.items():
        identifiers = selection[role]
        if (not isinstance(identifiers, list) or len(identifiers) > limit
                or any(not isinstance(i, str) or i not in by_id for i in identifiers)
                or len(set(identifiers)) != len(identifiers)):
            raise ValueError("EVENT_PACKET_EVIDENCE")
        spans = [by_id[i] for i in identifiers]
        for span in spans:
            first, last, exact = span["start"], span["end"], span["text"]
            if not 0 <= first < last <= len(body) or body[first:last] != exact:
                raise ValueError("EVENT_PACKET_SOURCE_MISMATCH")
        packet[role] = spans
    if not packet["actorAction"] and any(packet.values()):
        raise ValueError("EVENT_PACKET_CORE_MISSING")
    return packet


def render_event_packet(packet: dict) -> str:
    """Do not let an unverified phrase, translation, or inferred status escape."""
    ordered = {span["start"]: span["text"] for spans in packet.values() for span in spans}
    if not ordered:
        return "기사 본문에서 핵심 사건을 확인할 수 없어 요약을 보류합니다."
    return "\n".join(ordered[start] for start in sorted(ordered))
