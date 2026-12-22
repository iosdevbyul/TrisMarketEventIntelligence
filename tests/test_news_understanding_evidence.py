"""Offline checks. No DB, inference service or generated factual labels."""
from __future__ import annotations

import hashlib
import json
import unittest
from unittest.mock import patch

from tris_market_event_intelligence import news_understanding_evidence as news

ADAPTER = "tris_market_event_intelligence.local_ai_adapter.local_chat"
TX = "/ownershipDocument/nonDerivativeTable/nonDerivativeTransaction/"
HOLD = "/ownershipDocument/nonDerivativeTable/nonDerivativeHolding/"
FORM = (
    "/ownershipDocument/documentType: 4\n"
    "/ownershipDocument/issuer/issuerName: Example Corp\n"
    "/ownershipDocument/reportingOwner/reportingOwnerId/rptOwnerName: Kim\n"
    + TX + "securityTitle/value: Common Stock\n"
    + TX + "transactionDate/value: 2026-12-01\n"
    + TX + "transactionCoding/transactionCode: G\n"
    + TX + "transactionAmounts/transactionShares/value: 25\n"
    + TX + "transactionAmounts/transactionAcquiredDisposedCode/value: D\n"
    + HOLD + "postTransactionAmounts/sharesOwnedFollowingTransaction/value: 125\n"
    "/ownershipDocument/footnotes/footnote: Gift to charity.\n"
)


def article(body):
    return {"body": body, "bodySha256": hashlib.sha256(body.encode()).hexdigest()}


def reply(identifier, quote, **slots):
    claim = dict.fromkeys(news.SLOTS, "")
    claim.update(kind="observation", quote=quote, **slots)
    obj = {"evidence_id": identifier, "claims": [claim]}
    return {"done_reason": "stop", "message": {"content": json.dumps(obj)}}


class NewsTest(unittest.TestCase):
    def bounded(self, settings):
        self.assertEqual(settings["options"]["num_ctx"], 8192)
        output = settings["options"]["num_predict"]
        self.assertTrue(0 < output <= 4096)
        self.assertLessEqual(len(json.dumps(settings, ensure_ascii=False).encode())
                             + output + 512, 8192)

    def test_exact_coverage_and_retry(self):
        for body in (" \t공시 😀\r\n" + '주식"\\' * 3500 + " 끝  \n", FORM * 18):
            sent = []

            def chat(client, settings, sent=sent):
                self.bounded(settings)
                identifier, text = settings["messages"][1]["content"].split("\n", 1)
                sent.append((identifier, text))
                if len(sent) % 2:
                    return {"done_reason": "length"}
                return reply(identifier, max(text.splitlines(), key=len)[:60])

            with patch(ADAPTER, chat):
                result = news.understand_article(article(body))
            chunks = result["chunks"]
            self.assertGreater(len(chunks), 1)
            self.assertEqual(sent[::2], sent[1::2])
            self.assertEqual(sent[::2], [(c["id"], c["text"]) for c in chunks])
            self.assertEqual(len({c["id"] for c in chunks}), len(chunks))
            self.assertEqual(b"".join(c["text"].encode() for c in chunks), body.encode())
            ids = [c["evidence_id"] for chunk in chunks for c in chunk["claims"]]
            ids.extend(field["evidence_id"] for field in result["form4Fields"])
            self.assertEqual(len(ids), len(set(ids)))
            for chunk in chunks:
                claim = chunk["claims"][0]
                for start, end in claim["spans"]:
                    self.assertEqual(body[start:end], claim["quote"])
                self.assertEqual(claim["chunk_id"], chunk["id"])

    def test_foreign_quote_or_id_fails_entire_article(self):
        for bad in (reply("E2", "ONLY_FIRST"), reply("E1", "second")):
            def chat(client, settings, bad=bad):
                if settings["messages"][1]["content"].startswith("E1\n"):
                    return reply("E1", "ONLY_FIRST")
                return bad

            with patch(ADAPTER, chat), self.assertRaisesRegex(ValueError, "INVALID:E2"):
                news.understand_article(article("ONLY_FIRST " + "second " * 1200))

    def test_no_unvalidated_fallback(self):
        for raw in ('{"claims":[],"evidence_id":"E1"}',
                    '{"claims":[{"kind":"proposal","quote":"Act"}],"evidence_id":"E1","x":1}',
                    ('{"claims":[{"kind":"state","quote":"Act","claim":"invented"}],'
                     '"evidence_id":"E1"}'), "{}", "null", "not JSON"):
            with (
                patch(ADAPTER, return_value={"done_reason": "stop", "message": {"content": raw}}),
                self.assertRaisesRegex(ValueError, "INVALID:E1"),
            ):
                news.understand_article(article("Act proposed."))

    def test_short_verbatim_and_source_admission(self):
        body = "  한빛이 3주를 기부했다.\r\n"
        with patch(ADAPTER, return_value=reply("E1", body.strip())) as chat:
            result = news.understand_article(article(body))
            self.assertTrue(result["sourceCoverageComplete"])
            self.assertFalse(result["semanticCompletenessVerified"])
            self.assertEqual(chat.call_args.args[1]["messages"][1]["content"], "E1\n" + body)
            for invalid in (dict(article(body), body="edited"), article("Subscribe"),
                            dict(article(body), bodyTruncated=True)):
                with self.assertRaisesRegex(ValueError, "NEWS_SOURCE_INVALID"):
                    news.understand_article(invalid)
            chat.assert_called_once()

    def test_structured_claim_is_local_and_extractive(self):
        quote = "Kim donated 125 shares in May."
        slots = {"actor": "Kim", "action_or_state": "donated", "quantity": "125",
                 "unit": "shares", "period": "May"}
        with patch(ADAPTER, return_value=reply("E1", quote, **slots)):
            result = news.understand_article(article(quote + " " + quote))
        claim = result["chunks"][0]["claims"][0]
        self.assertEqual(len(claim["spans"]), 2)
        for key, value in slots.items():
            self.assertEqual(claim[key], value)
        for unsupported in ({"actor": "Lee"}, {"quantity": "25"}, {"unit": "USD"}):
            with (
                patch(ADAPTER, return_value=reply("E1", quote, **unsupported)),
                self.assertRaisesRegex(ValueError, "INVALID:E1"),
            ):
                news.understand_article(article(quote + " Lee paid USD 25."))

    def test_form4_occurrences(self):
        fields = news.form4_fields(FORM)
        for field in fields:
            self.assertEqual(FORM[field["start"]:field["end"]], field["quote"])
        by_role = {f["role"]: f for f in fields if "role" in f}
        self.assertEqual(by_role["issuer"]["value"], "Example Corp")
        self.assertEqual(by_role["reportingOwner"]["value"], "Kim")
        self.assertEqual(by_role["security"]["value"], "Common Stock")
        self.assertEqual(by_role["transactionDate"]["value"], "2026-12-01")
        self.assertEqual(by_role["transactionQuantity"]["value"], "25")
        self.assertEqual(by_role["transactionQuantity"]["unit"], "shares")
        self.assertEqual(by_role["holdingQuantity"]["value"], "125")
        self.assertEqual(by_role["holdingQuantity"]["recordType"], "nonDerivativeHolding")
        self.assertEqual(by_role["footnote"]["value"], "Gift to charity.")
        self.assertEqual([f["action"] for f in fields if "action" in f], ["gift"])
        extra = HOLD + "transactionCoding/transactionCode: S\n"
        self.assertNotIn("action", news.form4_fields(FORM + extra)[-1])
        for code, meaning in (("P", "purchase"), ("S", "sale"), ("A", "grant"), ("F", "tax")):
            field = news.form4_fields(FORM + TX + "transactionCoding/transactionCode: " + code)[-1]
            self.assertIn(meaning, field["action"])
            self.assertNotIn("direction", field)

    def test_short_and_legacy_budget(self):
        from tris_market_event_intelligence import gemma_original_article_batch_cli as batch

        body = "  한국은행이 기준금리를 동결했다.\n"
        request = {"body": body, "article": {}, "bodyTruncated": False}
        success = {"message": {"content": '{"summary":"동결","limitations":"","impacts":[]}'}}
        with patch.object(batch, "local_chat", side_effect=[{"done_reason": "length"}, success]) as chat:
            self.assertEqual(batch.ask_gemma(None, "gemma4:e2b", request)["summary"], "동결")
            for call in chat.call_args_list:
                settings = call.args[1]
                self.bounded(settings)
                payload = json.loads(settings["messages"][1]["content"])
                self.assertEqual(payload["body"], body)
                self.assertEqual(body[slice(*payload["evidence"]["E1"])], body.strip())
        for oversized in (FORM * 15, "가" * 1600):
            with patch.object(batch, "local_chat") as chat:
                with self.assertRaisesRegex(batch.AnswerError, "UNDERSTAND_ARTICLE"):
                    batch.ask_gemma(None, "gemma4:e2b", dict(request, body=oversized))
                chat.assert_not_called()

    def test_legacy_retry_cannot_exceed_budget(self):
        from tris_market_event_intelligence import gemma_original_article_batch_cli as batch

        request = {"article": {}, "body": "A" * 1550, "bodyTruncated": False}
        with patch.object(batch, "local_chat", return_value={"done_reason": "length"}) as chat:
            with self.assertRaisesRegex(batch.AnswerError, "UNDERSTAND_ARTICLE"):
                batch.ask_gemma(None, "gemma4:e2b", request)
            chat.assert_called_once()
            self.bounded(chat.call_args.args[1])


    def test_recommendation_prefix_is_held_for_review(self):
        body = "함께 보면 좋은 기사 다른 기사 제목 A 다른 기사 제목 B 새로보기"
        with (
            patch(ADAPTER) as chat,
            self.assertRaisesRegex(ValueError, "NEWS_RECOMMENDATION_PREFIX_REVIEW_REQUIRED"),
        ):
            news.understand_article(article(body))
        chat.assert_not_called()
