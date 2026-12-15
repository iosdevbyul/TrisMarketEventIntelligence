"""Literal facts from one supported SEC Form 4 text representation."""

from __future__ import annotations

import re

_PREFIX = "/ownershipDocument/"
_FORM = re.compile(r"^/ownershipDocument/documentType: 4(?:/A)?$", re.MULTILINE)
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
        field = _FIELDS.get(path)
        if field == "security":
            if not value.strip() or len(value) > 120 or len(transactions) >= 8:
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
