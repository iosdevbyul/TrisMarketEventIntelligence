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


def choice(phrase, identifier="E1.1"):
    return {"phrase": phrase, "evidence_id": identifier}


def correction(**fields):
    return {"done_reason": "stop", "message": {"content": json.dumps(fields)}}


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
                result = news.understand_article(article(body), allow_partial=True)
            self.assertFalse(result["validationSuccessful"])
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
                    return reply("E1", "Kim resigned.", actor="Kim")
                return bad

            with patch(ADAPTER, chat), self.assertRaisesRegex(ValueError, "INVALID:E2"):
                news.understand_article(article("Kim resigned. " + "second " * 1200))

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
        with patch(ADAPTER, return_value=reply("E1", body.strip(), actor="한빛")) as chat:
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

    def test_targeted_repair_preserves_accepted_claim_and_slots(self):
        first = "Lee resigned."
        second = "Kim donated 125 shares."
        response = reply("E1", first, actor="Lee")
        data = json.loads(response["message"]["content"])
        other = reply("E1", second, actor="guess", quantity="25", unit="shares")
        data["claims"].extend(json.loads(other["message"]["content"])["claims"])
        response["message"]["content"] = json.dumps(data)
        fixes = {"E1.2.actor": choice("Kim", "E1.2"),
                 "E1.2.quantity": choice("125", "E1.2")}
        correction = {"done_reason": "stop", "message": {"content": json.dumps(fixes)}}
        with patch(ADAPTER, side_effect=[response, correction]) as chat:
            result = news.understand_article(article(first + " " + second))
        self.assertEqual(chat.call_count, 2)
        settings = chat.call_args.args[1]
        self.bounded(settings)
        payload = json.loads(settings["messages"][1]["content"])
        self.assertEqual(payload["quotes"], {"E1.2": second})
        self.assertEqual(set(payload["invalid_fields"]), set(fixes))
        self.assertEqual(set(settings["format"]["properties"]), set(fixes))
        self.assertNotIn("guess", json.dumps([settings, result]))
        self.assertTrue(result["validationSuccessful"])
        self.assertFalse(result["semanticCorrectnessVerified"])
        chunk = result["chunks"][0]
        accepted, repaired = chunk["claims"]
        self.assertEqual(accepted["actor"], "Lee")
        self.assertEqual(repaired["actor"], "Kim")
        self.assertEqual(repaired["quantity"], "125")
        self.assertEqual(repaired["unit"], "shares")
        self.assertEqual(chunk["diagnostics"], [
            {"id": "E1.2", "field": "actor", "reason": "unsupported_field",
             "correction": "resolved"},
            {"id": "E1.2", "field": "quantity", "reason": "partial_quantity",
             "correction": "resolved"},
        ])

    def test_unresolved_slot_cannot_be_silently_cleared_or_overwritten(self):
        quote = "Kim lost -125 shares and sold 25."
        key = "E1.1.quantity"
        for answer in ({key: []}, {key: [10, 13]}, {key: [11, 13]}, {key: [True, 3]},
                       {key: [9, 99]}, {key: "invented"}, {"E1.2.quantity": [9, 13]},
                       {key: [9, 13], "quote": "invented"}):
            response = reply("E1", quote, actor="Kim", quantity="guess")
            correction = {"done_reason": "stop", "message": {"content": json.dumps(answer)}}
            with self.subTest(answer=answer), patch(ADAPTER, side_effect=[response, correction]):
                result = news.understand_article(article(quote), allow_partial=True)
                self.assertTrue(result["sourceCoverageComplete"])
                self.assertFalse(result["validationSuccessful"])
                self.assertFalse(result["semanticCompletenessVerified"])
                self.assertNotIn("guess", json.dumps(result))
                self.assertNotIn("invented", json.dumps(result))
                claim = result["chunks"][0]["claims"][0]
                self.assertEqual(claim["actor"], "Kim")
                self.assertNotIn("quantity", claim)
                self.assertEqual(claim["unresolvedFields"], ["quantity"])

    def test_invalid_quote_keeps_sibling_and_reads_remaining_chunks(self):
        body = "First sentence. " + "Kim resigned. " * 800
        seen = []

        def chat(client, settings):
            identifier, text = settings["messages"][1]["content"].split("\n", 1)
            seen.append(text)
            response = reply(identifier, "Kim resigned.", actor="Kim")
            if identifier == "E1":
                data = json.loads(response["message"]["content"])
                data["claims"].insert(0, dict(data["claims"][0], quote="invented"))
                response["message"]["content"] = json.dumps(data)
            return response

        with patch(ADAPTER, chat):
            result = news.understand_article(article(body), allow_partial=True)
        self.assertGreater(len(seen), 1)
        self.assertEqual("".join(seen), body)
        self.assertFalse(result["validationSuccessful"])
        self.assertTrue(result["sourceCoverageComplete"])
        self.assertNotIn("invented", json.dumps(result))
        first = result["chunks"][0]
        self.assertEqual(first["diagnostics"], [
            {"id": "E1.1", "field": "quote", "reason": "invalid_quote"},
        ])
        self.assertTrue(first["claims"][0]["evidence_id"].endswith(":E1.2"))
        self.assertTrue(result["chunks"][-1]["validationSuccessful"])

    def test_independent_corrections_with_repeated_quote(self):
        quote = "Kim sold 25 shares."
        response = reply("E1", quote, actor="unknown", quantity="5")
        data = json.loads(response["message"]["content"])
        data["claims"].append(dict(data["claims"][0], actor="Kim"))
        response["message"]["content"] = json.dumps(data)
        fixes = {"E1.1.actor": choice("Kim"), "E1.1.quantity": choice("unknown", "unknown"),
                 "E1.2.quantity": choice("25", "E1.2")}
        correction = {"done_reason": "stop", "message": {"content": json.dumps(fixes)}}
        with patch(ADAPTER, side_effect=[response, correction]) as chat:
            result = news.understand_article(article(quote), allow_partial=True)
        self.assertEqual(chat.call_count, 2)
        self.assertFalse(result["validationSuccessful"])
        first, second = result["chunks"][0]["claims"]
        self.assertEqual(first["actor"], "Kim")
        self.assertEqual(first["unresolvedFields"], ["quantity"])
        self.assertEqual(second["quantity"], "25")
        self.assertNotIn("unresolvedFields", second)

    def test_fragment_is_not_an_actor_even_when_verbatim(self):
        for fragment in ("이익(EP", "S) 추정", "체육센터와 연계한", "시설에 태양광 발전",
                         "추가 조정을 배경으", "태양광"):
            quote = "이익(EPS) 추정치와 추가 조정을 배경으로 체육센터와 연계한 시설에 태양광 발전 설비를 설치했다."
            self.assertIn(fragment, quote)
            initial = reply("E1", quote, actor=fragment)
            fix = correction(**{"E1.1.actor": choice(fragment)})
            with self.subTest(fragment=fragment), patch(ADAPTER, side_effect=[initial, fix]):
                result = news.understand_article(article(quote), allow_partial=True)
            self.assertFalse(result["validationSuccessful"])
            claim = result["chunks"][0]["claims"][0]
            self.assertNotIn("actor", claim)
            self.assertIn("actor", claim["unresolvedFields"])

    def test_omitted_subject_has_separate_source_evidence(self):
        previous = "한빛은 사업 계획을 발표했다."
        quote = "시설에 태양광 발전 설비를 설치했다."
        body = "앞 문장이다. " + previous + " " + quote + " 미래는 무관하다."
        fix = correction(**{"E1.1.actor": choice("한빛", "E1.1.previous")})
        with patch(ADAPTER, side_effect=[reply("E1", quote), fix]) as chat:
            result = news.understand_article(article(body))
        settings = chat.call_args.args[1]
        self.bounded(settings)
        self.assertEqual(json.loads(settings["messages"][1]["content"])["quotes"],
                         {"E1.1": quote, "E1.1.previous": previous})
        claim = result["chunks"][0]["claims"][0]
        self.assertEqual((claim["quote"], claim["actor"]), (quote, "한빛"))
        evidence = claim["actorEvidence"]
        self.assertEqual(body[slice(*evidence["spans"][0])], previous)
        self.assertEqual(evidence["evidence_id"], claim["evidence_id"] + ".previous")
        self.assertFalse(result["semanticCorrectnessVerified"])

    def test_ambiguous_or_foreign_subject_remains_partial(self):
        quote = "설비를 설치했다."
        for body, selection in (
            ("한빛과 새빛은 협의했다. " + quote, choice("한빛", "E1.1.previous")),
            ("한빛은 발표했다. " + quote + " " + quote, choice("한빛", "E1.1.previous")),
            (quote + " 한빛은 발표했다.", choice("한빛", "E1.2")),
            (quote, choice("unknown", "unknown")),
            (quote, [0, 2]),
        ):
            fix = correction(**{"E1.1.actor": selection})
            with self.subTest(body=body), patch(ADAPTER, side_effect=[reply("E1", quote), fix]):
                result = news.understand_article(article(body), allow_partial=True)
            self.assertFalse(result["validationSuccessful"])
            self.assertEqual(result["chunks"][0]["claims"][0]["unresolvedFields"], ["actor"])

    def test_reported_prediction_retains_attribution(self):
        quote = "한빛은 내년 매출이 10% 증가할 것으로 전망했다."
        initial = reply("E1", quote, actor="한빛", quantity="10", unit="%", period="내년")
        for kind in ("reported_action", "attributed"):
            fix = correction(**{"E1.1.kind": kind})
            with patch(ADAPTER, side_effect=[initial, fix]):
                result = news.understand_article(article(quote), allow_partial=True)
            self.assertEqual(result["validationSuccessful"], kind == "attributed")
            claim = result["chunks"][0]["claims"][0]
            self.assertEqual(claim["quote"], quote)
            self.assertEqual(claim.get("kind"), "attributed" if kind == "attributed" else None)

    def test_invalid_numbers_and_mismatched_units(self):
        quote = "Kim sold -125 shares for 20 dollars and reported 1,2 errors."
        for value in ("125", "25", "1,2", "sold", "20"):
            initial = reply("E1", quote, actor="Kim", quantity=value, unit="shares")
            fix = correction(**{"E1.1.quantity": choice(value)})
            with self.subTest(value=value), patch(ADAPTER, side_effect=[initial, fix]):
                result = news.understand_article(article(quote), allow_partial=True)
            self.assertFalse(result["validationSuccessful"])
            self.assertNotIn("quantity", result["chunks"][0]["claims"][0])

    def test_clipped_prediction_cannot_become_a_realized_claim(self):
        quote = "한빛은 내년 매출이 증가"
        body = quote + "할 것으로 전망했다."
        with patch(ADAPTER, return_value=reply("E1", quote, actor="한빛")) as chat:
            result = news.understand_article(article(body), allow_partial=True)
        chat.assert_called_once()
        self.assertFalse(result["validationSuccessful"])
        self.assertEqual(result["chunks"][0]["claims"], [])
        self.assertEqual(result["chunks"][0]["diagnostics"][0]["reason"],
                         "missing_forecast_context")

    def test_bad_unit_repair_preserves_signed_quantity(self):
        quote = "Kim reported -1,250.5 shares and 20 dollars."
        initial = reply("E1", quote, actor="Kim", quantity="-1,250.5", unit="guess")
        fix = correction(**{"E1.1.unit": choice("dollars")})
        with patch(ADAPTER, side_effect=[initial, fix]):
            result = news.understand_article(article(quote), allow_partial=True)
        claim = result["chunks"][0]["claims"][0]
        self.assertEqual(claim["quantity"], "-1,250.5")
        self.assertEqual(claim["unresolvedFields"], ["unit"])


class ArticleReaderTest(unittest.TestCase):
    @staticmethod
    def fact(*ids, statement="한빛이 공장을 열었다.", status="실제 사건·관측"):
        return {"statement": statement, "status": status, "evidence": list(ids)}

    def test_whole_article_and_classification_review(self):
        body = "한빛이 공장을 열었다.\r\n증권사는 내년 증설을 전망했다.  "
        mixed = "한빛이 공장을 열었고 내년에 증설할 전망이다."
        facts = [self.fact("S1"), self.fact("S1", "S2", statement=mixed),
                 self.fact("S2", statement="증권사는 증설을 주장했다."),
                 self.fact("S2", statement="증권사는 증설을 전망했다.", status="예상·조건부")]
        with patch(ADAPTER, return_value=correction(facts=facts)) as chat:
            result = news.read_news_article(dict(article(body), title="공장 소식"))
        chat.assert_called_once()
        settings = chat.call_args.args[1]
        payload = json.loads(settings["messages"][1]["content"])
        self.assertEqual(payload, {"title": "공장 소식", "publishedAt": None, "sources": {
            "S1": "한빛이 공장을 열었다.\r\n", "S2": "증권사는 내년 증설을 전망했다.  "}})
        returned = result["chunks"][0]["facts"]
        self.assertEqual([f["classificationReview"] for f in returned], [False, True, True, False])
        self.assertEqual(returned[1], dict(facts[1], classificationReview=True))
        self.assertTrue(result["classificationReview"])
        self.assertTrue(result["validationSuccessful"])
        self.assertFalse(result["semanticCorrectnessVerified"])
        self.assertFalse(result["semanticCompletenessVerified"])

    def test_publication_context_in_both_passes(self):
        body = "한빛은 3일 매각을 결정했다.  매각 예정일은 10일이다."
        valid = ("2026-12-03T14:05:06Z", "2026-12-03T14:05:06.123456+09:00")
        for value in (*valid, None, 123, "", "2026-12-03", "2026-12-03T14:05:06",
                      "2026-02-30T14:05:06Z", "2026-12-03T14:05:06+09:75",
                      "2026-12-03T14:05:06-00:00", "2026-12-03+09:00"):
            source = dict(article(body), publishedAt=value, detectedAt="2026-12-12T10:00:00Z")
            facts = [self.fact("S1", statement="한빛은 3일 매각을 결정했다."),
                     self.fact("S2", statement="매각 예정일은 10일이다.")]
            with self.subTest(value=value), patch(ADAPTER, side_effect=[
                correction(facts=facts), correction(F1="A", F2="C")
            ]) as chat:
                result = news.read_news_article_reclassified(source)
                expected = value if value in valid else None
                self.assertEqual(result["publishedAt"], expected)
                for call in chat.call_args_list:
                    payload = json.loads(call.args[1]["messages"][1]["content"])
                    self.assertEqual(payload["publishedAt"], expected)
                    self.assertNotIn("detectedAt", payload)
                self.assertEqual(payload["items"]["F2"]["sources"], {"S2": "매각 예정일은 10일이다."})
                sale = result["chunks"][0]["facts"][1]
                self.assertEqual(sale["initialStatus"], "실제 사건·관측")
                self.assertTrue(sale["classificationReview"])
                self.assertEqual(sale["classifiedStatus"], "예상·조건부")

    def test_ordered_bounded_calls_and_local_ids(self):
        body = ' \t가😀"\\' * 1900 + " 끝.\r\n" + "한빛이 공장을 열었다. " * 300
        sent = {}

        def chat(client, settings):
            self.assertEqual(settings["options"]["num_ctx"], 8192)
            self.assertEqual(settings["options"]["num_predict"], 1536)
            self.assertLessEqual(len(json.dumps(settings, ensure_ascii=False).encode())
                                 + 1536 + 512, 8192)
            payload = json.loads(settings["messages"][1]["content"])
            self.assertEqual(payload["title"], "뉴스")
            sent.update(payload["sources"])
            return correction(facts=[self.fact("S1")])

        with patch(ADAPTER, side_effect=chat):
            result = news.read_news_article(dict(article(body), title="뉴스"), allow_partial=True)
        chunks = result["chunks"]
        self.assertGreater(len(chunks), 1)
        self.assertTrue(chunks[0]["facts"])
        for chunk in chunks[1:]:
            self.assertEqual(chunk["error"], "invalid_evidence")
            self.assertEqual(chunk["facts"], [])
        self.assertTrue(result["sourceCoverageComplete"])
        self.assertFalse(result["validationSuccessful"])
        self.assertEqual("".join(sent.values()).encode(), body.encode())
        offset = 0
        for i, span in enumerate((s for c in chunks for s in c["sources"]), 1):
            self.assertEqual(span["id"], f"S{i}")
            self.assertEqual(span["start"], offset)
            offset = span["end"]
            self.assertEqual(span["text"], body[span["start"]:offset])
            self.assertEqual(span["text"], sent[span["id"]])
        self.assertEqual(offset, len(body))

    def test_salvage_preserves_ordinals_and_review_without_retry(self):
        source = article("한빛이 공장을 열었다.\r\n내년 증설을 전망했다.")
        first = self.fact("S1")
        last = self.fact("S2", statement="내년 증설을 전망했다.")
        response = correction(facts=[first, self.fact("S999"), {}, last])
        with patch(ADAPTER, return_value=response) as chat:
            default = news.read_news_article(source, allow_partial=True)["chunks"][0]
        chat.assert_called_once()
        self.assertEqual(default["facts"], [])
        self.assertEqual(default["error"], "invalid_evidence")
        self.assertNotIn("diagnostics", default)
        with patch(ADAPTER, return_value=response) as chat:
            result = news.read_news_article(source, allow_partial=True, salvage_mode=True)
        chat.assert_called_once()
        chunk = result["chunks"][0]
        self.assertEqual(chunk["sources"], default["sources"])
        self.assertEqual(chunk["facts"], [dict(first, ordinal=1, classificationReview=False),
                                          dict(last, ordinal=4, classificationReview=True)])
        self.assertEqual(chunk["diagnostics"], [
            {"ordinal": 2, "reason": "invalid_evidence"},
            {"ordinal": 3, "reason": "invalid_fact"},
        ])
        self.assertEqual(chunk["error"], "invalid_evidence")
        self.assertTrue(result["classificationReview"])
        for key in ("validationSuccessful", "semanticCompletenessVerified",
                    "semanticCorrectnessVerified"):
            self.assertFalse(result[key])
        with patch(ADAPTER, return_value=response) as chat, self.assertRaisesRegex(
            ValueError, "NEWS_FACTS_INVALID:S1:invalid_evidence"
        ):
            news.read_news_article_reclassified(source, salvage_mode=True)
        chat.assert_called_once()

    @staticmethod
    def publication_article(tail="한빛이 표창을 받았다. 기념사진을 찍었다."):
        body = (
            "경제 중기·벤처 한빛 표창 수상 발행일 : 2026-12-23 00:05 "
            "전자신문을 선호 매체로 추가 공유하기 페이스북 X(트위터) 메일 URL 복사 "
            "글자크기 설정 가 작게 가 보통 가 크게 " + tail
        )
        return dict(article(body), title="한빛 표창 수상", source="etnews_economy",
                    publishedAt="2026-12-22T15:05:59+00:00")

    def test_publication_date_salvage_and_reclassification(self):
        source = self.publication_article()
        bad = self.fact("S1", statement="표창은 2026년 12월 23일에 발행되었다.")
        valid = self.fact("S1", statement="한빛이 표창을 받았다.")
        response = correction(facts=[bad, valid])
        with patch(ADAPTER, return_value=response) as chat:
            default = news.read_news_article(source)
            self.assertTrue(default["validationSuccessful"])
            self.assertEqual(len(default["chunks"][0]["facts"]), 2)
            with self.assertRaisesRegex(ValueError, "NEWS_FACTS_INVALID:S1:unsupported_publication_date"):
                news.read_news_article(source, publication_date_evidence_check=True)
            self.assertEqual(chat.call_args_list[0], chat.call_args_list[1])
        with patch(ADAPTER, side_effect=[response, correction(F1="A")]):
            result = news.read_news_article_reclassified(
                source, allow_partial=True, publication_date_evidence_check=True,
            )
        self.assertFalse(result["validationSuccessful"])
        self.assertTrue(result["sourceCoverageComplete"])
        chunk = result["chunks"][0]
        self.assertEqual(chunk["sources"], default["chunks"][0]["sources"])
        self.assertEqual(chunk["diagnostics"], [
            {"ordinal": 1, "reason": "unsupported_publication_date"},
        ])
        sibling, = chunk["facts"]
        self.assertEqual((sibling["ordinal"], sibling["statement"]), (2, valid["statement"]))

    def test_publication_date_context_and_tail_abstentions(self):
        fact = self.fact("S1", statement="표창은 2026년 12월 23일에 발행되었다.")
        source = self.publication_article()
        missing = source.copy()
        del missing["publishedAt"]
        cases = [missing, dict(source, source="other"), dict(source, title="다른 제목")]
        cases.extend(dict(source, publishedAt=value) for value in (
            "2026-12-23T00:06:00+09:00", "2026-12-23T00:05", "bad", None,
        ))
        cases.extend(self.publication_article(tail) for tail in (
            "", "23일 표창을 받았다.", "이날 표창을 받았다.", "12/23 표창을 받았다.",
        ))
        for case in cases:
            with self.subTest(case=case), patch(ADAPTER, return_value=correction(facts=[fact])):
                result = news.read_news_article(case, publication_date_evidence_check=True)
                self.assertTrue(result["validationSuccessful"])
                self.assertEqual(result["chunks"][0]["facts"][0]["statement"], fact["statement"])

    def test_publication_date_claim_abstentions(self):
        claim = "표창은 2026년 12월 23일에 발행되었다."
        facts = [
            self.fact("S1", "S2", statement=claim),
            self.fact("S1", statement=claim, status="발언·주장·분석"),
            self.fact("S1", statement="기사 발행일은 2026년 12월 23일이다."),
            self.fact("S1", statement=f"“{claim}”"),
            self.fact("S1", statement=claim.replace("23일", "22일")),
            self.fact("S1", statement=claim + " 2026년 12월 24일 전달됐다."),
        ]
        with patch(ADAPTER, return_value=correction(facts=facts)):
            result = news.read_news_article(
                self.publication_article(), publication_date_evidence_check=True,
            )
        self.assertEqual([f["statement"] for f in result["chunks"][0]["facts"]],
                         [f["statement"] for f in facts])

    def test_recipient_role_check_salvages_correct_sibling_before_reclassification(self):
        topic = "이전 기관 직원 대상 주택 특별공급 확대 등 제도 개선이 필요한 사항은"
        body = f"특히 {topic} 정부에 적극 건의할 방침이다."
        source = article(body)
        bad = self.fact("S1", statement=f"정부는 {topic} 적극 건의할 방침이다.")
        valid = self.fact("S1", statement=body)
        response = correction(facts=[bad, valid])
        with patch(ADAPTER, return_value=response):
            default = news.read_news_article(source)
            self.assertTrue(default["validationSuccessful"])
            self.assertEqual(len(default["chunks"][0]["facts"]), 2)
            with self.assertRaisesRegex(ValueError, "NEWS_FACTS_INVALID:S1:recipient_as_subject"):
                news.read_news_article(source, recipient_role_check=True)
        with patch(ADAPTER, side_effect=[response, correction(F1="A")]):
            result = news.read_news_article_reclassified(
                source, allow_partial=True, recipient_role_check=True,
            )
        self.assertFalse(result["validationSuccessful"])
        chunk = result["chunks"][0]
        self.assertEqual(chunk["diagnostics"], [{"ordinal": 1, "reason": "recipient_as_subject"}])
        sibling, = chunk["facts"]
        self.assertEqual((sibling["ordinal"], sibling["classificationId"]), (2, "F1"))
        self.assertEqual((sibling["statement"], sibling["status"]), (body, valid["status"]))

    def test_recipient_role_check_forms_and_abstentions(self):
        for actor, recipient, action in [
            ("위원장이", "위원장에게", "요청했다"),
            ("AB·2가", "AB·2측에", "제안하기로 했다"),
            ("기관은", "기관에", "전달하고 있다"),
            ("정부는", "정부에", "통보할 것이다"),
            ("정부는", "정부에", "제출할 예정이다"),
        ]:
            with self.subTest(action=action), self.assertRaisesRegex(ValueError, "recipient_as_subject"):
                news._validate_fact(self.fact("S1", statement=f"{actor} 자료를 {action}"),
                                    {"S1": f"{recipient} 자료를 {action}."}, recipient_role_check=True)

        claim = "정부는 확대를 건의한다."
        cited = "정부에 확대를 건의한다."
        for statement, spans in [
            (claim, ["정부는 정부에 확대를 건의한다."]),
            (claim, ["지방정부에 확대를 건의한다."]),
            (claim, ["정부에는 확대를 건의한다."]),
            (claim, ["정부에 ‘확대’를 건의한다."]),
            ('정부는 "확대"를 건의한다.', [cited]),
            (claim, [cited, "추가 근거다."]),
            (claim, ["정부에 확대를 요청한다."]),
            (claim, ["정부에 확대를 건의한다고 밝혔다."]),
            ("정부에 확대를 건의한다.", [cited]),
        ]:
            with self.subTest(statement=statement, spans=spans):
                sources = {f"S{i}": span for i, span in enumerate(spans, 1)}
                fact = self.fact(*sources, statement=statement)
                news._validate_fact(fact, sources, recipient_role_check=True)
                self.assertEqual(fact["statement"], statement)

    def test_monetary_check_cited_spans_only_and_default_compatibility(self):
        body = ("기존 API 이용자에게는 최대 500억원의 거래대금에 적용할 수 있는 "
                "수수료 무료 쿠폰을 제공한다.\n거래 합계는 1조원이라는 의견이다.\n"
                "신규 고객에게는 1000억원 한도를 적용한다.")
        source = dict(article(body), title="한도 1000억원")
        conditional = "최대 1000억 원의 거래 수수료가 면제될 수 있다"
        actual = "최대 1000억 원의 거래 수수료를 면제했다"
        facts = [self.fact("S1", statement=conditional, status="예상·조건부"),
                 self.fact("S2", statement=actual), self.fact("S1", "S2", statement=actual),
                 self.fact("S1", "S3", statement=actual)]
        with patch(ADAPTER, return_value=correction(facts=facts)):
            default = news.read_news_article(source)
            self.assertEqual(default, news.read_news_article(source, monetary_amount_check=False))
            checked = news.read_news_article(source, monetary_amount_check=True, allow_partial=True)
        original = default["chunks"][0]
        self.assertTrue(default["validationSuccessful"])
        self.assertEqual([f["statement"] for f in original["facts"]], [conditional] + [actual] * 3)
        self.assertNotIn("ordinal", original["facts"][0])
        chunk = checked["chunks"][0]
        self.assertEqual(chunk["sources"], original["sources"])
        self.assertTrue(checked["sourceCoverageComplete"])
        self.assertFalse(checked["validationSuccessful"])
        self.assertFalse(checked["semanticCorrectnessVerified"])
        self.assertEqual(chunk["diagnostics"], [
            {"ordinal": i, "reason": "unsupported_monetary_amount"} for i in (1, 2, 3)
        ])
        self.assertEqual(chunk["facts"], [dict(original["facts"][3], ordinal=4)])

    def test_monetary_check_equivalence_and_abstention(self):
        for statement, cited in [
            ("1조원", "10,000억 원"), ("0.1 조 원", "1000억원"),
            ("1.25만원", "12,500 원"), ("1000억원", "1000억원"),
            ("1 000억 원", "1000억원인 한도"), ("1조 5천억원", "1조원"),
            ("1조 500억원", "2조원"), ("10500억원", "1조500억원"),
            ("1000억원", "천억 원"), ("일천억원", "500억원"),
            ("1000달러, 3만 엔", "500달러"), ("2026년 12월 23일 100건, 5%", "거래 현황"),
        ]:
            with self.subTest(statement=statement):
                fact = self.fact("S1", statement=statement)
                news._validate_fact(fact, {"S1": cited}, monetary_amount_check=True)
                self.assertEqual(fact["statement"], statement)

    def test_monetary_check_strict_partial_and_reclassification(self):
        source = article("매출은 1000억원이다.")
        valid = self.fact("S1", statement="매출은 1000억원이다.")
        bad = self.fact("S1", statement="매출은 1000억원, 이익은 500억원이다.")
        response = correction(facts=[bad, valid])
        with patch(ADAPTER, return_value=response), self.assertRaisesRegex(
            ValueError, "NEWS_FACTS_INVALID:S1:unsupported_monetary_amount"
        ):
            news.read_news_article(source, monetary_amount_check=True)
        with patch(ADAPTER, side_effect=[response, correction(F1="A")]) as chat:
            result = news.read_news_article_reclassified(
                source, allow_partial=True, salvage_mode=True, monetary_amount_check=True,
            )
        items = json.loads(chat.call_args.args[1]["messages"][1]["content"])["items"]
        self.assertEqual(list(items), ["F1"])
        self.assertEqual(items["F1"]["statement"], valid["statement"])
        fact, = result["chunks"][0]["facts"]
        self.assertEqual((fact["ordinal"], fact["statement"]), (2, valid["statement"]))
        self.assertFalse(result["validationSuccessful"])
        with patch(ADAPTER, return_value=dict(response, done_reason="length")):
            partial = news.read_news_article(source, allow_partial=True, monetary_amount_check=True)
            self.assertFalse(partial["validationSuccessful"])
            self.assertEqual(partial["chunks"][0]["facts"], [])
            with self.assertRaisesRegex(ValueError, "NEWS_FACTS_INVALID"):
                news.read_news_article(source, monetary_amount_check=True)

    def test_salvage_requires_complete_bounded_response(self):
        source = article("한빛이 공장을 열었다.")
        valid = self.fact("S1")
        raw = json.dumps(valid)
        for response in [
            {}, dict(correction(facts=[valid]), done_reason="length"),
            correction(facts=[valid], extra=True), correction(facts=valid),
            correction(facts=[]), correction(facts=[valid] * 9),
            correction(facts=[valid, float("nan")]),
            *[{"done_reason": "stop", "message": {"content": content}} for content in (
                '{"facts":[' + raw, '{"facts":[],"facts":[' + raw + ']}',
                '{"facts":[' + raw + ',{"status":1,"status":2}]}',
            )],
        ]:
            with self.subTest(response=response), patch(ADAPTER, return_value=response) as chat:
                result = news.read_news_article(source, allow_partial=True, salvage_mode=True)
                chat.assert_called_once()
                self.assertFalse(result["validationSuccessful"])
                chunk = result["chunks"][0]
                self.assertEqual(chunk["facts"], [])
                self.assertIn("error", chunk)
                self.assertNotIn("diagnostics", chunk)
        with patch(ADAPTER, side_effect=TimeoutError) as chat, self.assertRaises(TimeoutError):
            news.read_news_article(source, allow_partial=True, salvage_mode=True)
        chat.assert_called_once()

    def test_salvage_is_local_to_each_section_before_reclassification(self):
        body = "한빛이 공장을 열었다.\n" * 6
        responses = [correction(facts=[self.fact("S1"), self.fact("S6")]),
                     correction(facts=[self.fact("S1"), self.fact("S6")]),
                     correction(F1="A", F2="A")]
        with patch(ADAPTER, side_effect=responses) as chat:
            result = news.read_news_article_reclassified(
                article(body), section_mode=True, allow_partial=True, salvage_mode=True,
            )
        self.assertEqual(chat.call_count, 3)
        items = json.loads(chat.call_args.args[1]["messages"][1]["content"])["items"]
        self.assertEqual(list(items), ["F1", "F2"])
        self.assertEqual(len(result["chunks"]), 2)
        for i, chunk in enumerate(result["chunks"], 1):
            fact, = chunk["facts"]
            span = chunk["sources"][0]
            self.assertEqual(span["text"], body[span["start"]:span["end"]])
            self.assertEqual(items[f"F{i}"]["sources"], {span["id"]: span["text"]})
            self.assertEqual(fact["ordinal"], i)
            self.assertEqual(fact["evidence"], [span["id"]])
            self.assertEqual(chunk["diagnostics"], [
                {"ordinal": 3 - i, "reason": "invalid_evidence"},
            ])
        self.assertFalse(result["validationSuccessful"])
        self.assertTrue(result["reclassificationReview"])

    def test_fail_closed_and_partial_diagnostics(self):
        source = article("한빛이 공장을 열었다.")
        for ids in [(), ("title",), ("publishedAt",), ("S01",), ("S2",), ("S1", "S1"), (1,), ("S1", "S9")]:
            with self.subTest(ids=ids), patch(ADAPTER, return_value=correction(
                facts=[self.fact(*ids)]
            )), self.assertRaisesRegex(ValueError, "NEWS_FACTS_INVALID:S1:invalid_evidence"):
                news.read_news_article(source)
        for response in [{"done_reason": "length"}, correction(facts=[]),
                         correction(facts=[self.fact("S1")] * 9), correction(facts=[{}])]:
            with patch(ADAPTER, return_value=response):
                result = news.read_news_article(source, allow_partial=True)
            self.assertFalse(result["validationSuccessful"])
            self.assertTrue(result["chunks"][0]["error"])
            self.assertEqual(result["chunks"][0]["sources"][0]["text"], source["body"])

    def test_source_review_and_oversized_title(self):
        with patch(ADAPTER) as chat:
            with self.assertRaisesRegex(ValueError, "PREFIX_REVIEW"):
                news.read_news_article(article(" 함께 보면 좋은 기사\n다른 기사"))
            with self.assertRaisesRegex(ValueError, "SOURCE_INVALID"):
                news.read_news_article(dict(article("공장 개장"), bodyTruncated=True))
            with self.assertRaisesRegex(ValueError, "CONTEXT_EXHAUSTED"):
                news.read_news_article(dict(article("공장 개장"), title="가" * 8192))
            chat.assert_not_called()

    def test_reclassification_citations_and_blind_mapping(self):
        body = "한빛이 공장을 열었다.\r\n김 대표는 증설해야 한다고 말했다.  "
        facts = [self.fact("S1", status="예상·조건부"),
                 self.fact("S2", statement="김 대표는 증설해야 한다고 말했다."),
                 self.fact("S1", "S2", statement="증설할 수 있다.")]
        with patch(ADAPTER, side_effect=[correction(facts=facts),
                                         correction(F3="C", F1="A", F2="B")]) as chat:
            result = news.read_news_article_reclassified(dict(article(body), title="공장 소식"))
        settings = chat.call_args.args[1]
        for label in news._READ_STATUSES:
            self.assertNotIn(label, json.dumps(settings, ensure_ascii=False))
        payload = json.loads(settings["messages"][1]["content"])
        self.assertEqual(payload["title"], "공장 소식")
        spans = {"S1": body.split("김")[0], "S2": "김 대표는 증설해야 한다고 말했다.  "}
        for i, fact in enumerate(facts, 1):
            self.assertEqual(payload["items"][f"F{i}"], {
                "statement": fact["statement"],
                "sources": {key: spans[key] for key in fact["evidence"]}})
        returned = result["chunks"][0]["facts"]
        self.assertEqual([f["classifiedStatus"] for f in returned], list(news._READ_STATUSES))
        for before, after in zip(facts, returned):
            self.assertEqual(after["initialStatus"], before["status"])
            self.assertEqual({k: after[k] for k in before}, before)
        self.assertFalse(result["reclassificationReview"])
        self.assertFalse(result["semanticCorrectnessVerified"])

    def test_future_conditional_matching(self):
        propose = news._explicit_future_conditional_status
        for statement, source in [
            ("내년부터 증설하면 좌석이 18개로 늘어난다.",
             "내년부터 ‘증설’하면 좌석이 18개로 늘어난다."),
            ("새해에 투자해 규모를 키우면 지원을 받는다.",
             "새해에 투자하여 규모를 키우면 지원을 받는다."),
            ("오는 5월 검사를 통과하지 못하면 허가가 취소될 수 있다.",
             "오는 5월 검사를 통과하지 못하면 허가가 취소까지 될 수 있다."),
        ]:
            with self.subTest(statement=statement):
                self.assertEqual(propose(statement, [source]), "예상·조건부")

    def test_future_conditional_with_source_prefix_and_attribution(self):
        propose = news._explicit_future_conditional_status
        cases = (
            ("내년부터 아동을 양육하면 800만원의 지원을 받게 된다.",
             "[기자] 내년부터 아동을 양육하면 800만원의 지원을 받게 된다."),
            ("내년 2월까지 서류를 제출하지 못하면 지정이 취소될 수 있다고 목소리를 높이고 있다.",
             ("조건을 논의했다. 내년 2월까지 서류를 제출하지 못하면 "
              "지정이 취소까지 될수 있다고 목소리를 높이고 있다.")),
        )
        for claim, source in cases:
            with self.subTest(claim=claim):
                self.assertEqual(propose(claim, [source]), "예상·조건부")

    def test_future_conditional_requires_one_intact_pair(self):
        propose = news._explicit_future_conditional_status
        claim = "내달 개통하면 노선이 8개로 늘어난다."
        for sources in (
            [], [claim, claim], ["내달 개통하면", "노선이 8개로 늘어난다."],
            [claim.replace("8", "9")], [claim.replace("개통하면", "개통하지 못하면")],
            [claim.replace("하면", "하면,")], [claim.replace("늘어난다", "줄어든다")],
            [claim.replace("노선", "차량")],
        ):
            with self.subTest(sources=sources):
                self.assertIsNone(propose(claim, sources))
        for text in (
            "신청서를 제출하면 지원금을 받는다.", "내년 지원 방안을 논의했다.",
            "내년 개통하면 노선이 늘어난다고 설명했다.", "내년 노선이 늘어난다.",
            "향후 개통하면.", "내년 개통하면 끝이다. 노선이 늘어난다.",
            "2021년 개통하면 노선이 늘어난다.",
        ):
            with self.subTest(text=text):
                self.assertIsNone(propose(text, [text]))

    def test_future_conditional_opt_in_preserves_reader(self):
        statement = "내년 개장하면 매장이 12곳으로 늘어난다."
        before = self.fact("S1", statement=statement, status="발언·주장·분석")
        with patch(ADAPTER, side_effect=[correction(facts=[before]), correction(F1="A")]):
            result = news.read_news_article_reclassified(
                article(statement), explicit_future_conditional_check=True)
        fact, = result["chunks"][0]["facts"]
        self.assertEqual({k: fact[k] for k in before}, before)
        self.assertEqual(fact["initialStatus"], before["status"])
        self.assertEqual(fact["modelClassifiedStatus"], "실제 사건·관측")
        self.assertEqual(fact["classifiedStatus"], "예상·조건부")
        self.assertEqual(fact["reclassificationReason"], "matching_explicit_future_conditional")
        self.assertTrue(fact["reclassificationReview"])
        self.assertTrue(result["reclassificationReview"])
        self.assertFalse(result["semanticCorrectnessVerified"])

    def test_future_conditional_abstentions(self):
        statement = "향후 가격이 오르면 수요가 줄어든다."
        source = article(statement + " 가격을 논의했다.")
        enabled = {"explicit_future_conditional_check": True}
        for options, code, ids, expected in [
            ({}, "A", ["S1"], "실제 사건·관측"),
            ({"explicit_future_plan_check": True}, "A", ["S1"], "실제 사건·관측"),
            (enabled, "A", ["S2"], "실제 사건·관측"),
            (enabled, "A", ["S1", "S2"], "실제 사건·관측"),
            (enabled, "B", ["S1"], "발언·주장·분석"),
            (enabled, "C", ["S1"], "예상·조건부"),
            (enabled, "R", ["S1"], None),
            (enabled, "invalid", ["S1"], None),
        ]:
            read = correction(facts=[self.fact(*ids, statement=statement)])
            with self.subTest(code=code, ids=ids, options=options), patch(
                ADAPTER, side_effect=[read, correction(F1=code)]
            ):
                result = news.read_news_article_reclassified(source, **options)
            fact, = result["chunks"][0]["facts"]
            self.assertEqual(fact["classifiedStatus"], expected)
            self.assertEqual(fact["reclassificationReview"], expected is None)
            self.assertNotIn("modelClassifiedStatus", fact)
            self.assertNotIn("reclassificationReason", fact)

    def test_direct_plan_lists_acronyms_and_coordinated_actions(self):
        plan = (
            "윤 신임 회장은 임기 3년간 학회의 학술적 위상 강화와 임상 전문성 고도화를 위해 "
            "학회 학술지의 우수등재학술지 및 국제 학술지로의 도약, 중증 심장·호흡재활 전문인력 양성, "
            "회원 간 소통 및 교류 활성화, 학술적 국제 교류 증진, 전문 교육 강사진의 역량과 자긍심 강화 "
            "등을 적극 추진할 계획이다."
        )
        source = plan.replace("위해 ", "위해 ▲").replace(", ", ", ▲")
        propose = news._explicit_future_plan_status
        self.assertEqual(propose(plan, [source]), "예상·조건부")
        for statement in (
            "이번 인증을 계기로 유럽경제지역(EEA) 30개국에서 기존 공급 기반을 강화할 방침이다.",
            ("시놀은 이번 투자 유치를 계기로 인공지능(AI) 기반 회원 추천 및 매칭 기술을 고도화하고 "
             "오프라인 모임과 여행 서비스를 확대할 계획이다."),
        ):
            self.assertEqual(propose(statement, [statement]), "예상·조건부")

    def test_direct_plan_predicate_requires_matching_unambiguous_citations(self):
        propose = news._explicit_future_plan_status
        plan = "한빛은 사업을 추진할 계획이다."
        for ending in ("추진할 계획이다", "강화할 방침이다", "나설 예정이다", "나갈 방침이다"):
            self.assertEqual(propose("한빛은 사업에 " + ending,
                                     ["사업에 " + ending.replace(" ", "  ") + ".\n"]),
                             "예상·조건부")
        self.assertIsNone(propose(plan, []))
        for mismatch in ("한빛은 사업을 확대할 계획이다.", "한빛은 사업을 추진할 예정이다."):
            self.assertIsNone(propose(plan, [mismatch]))
            self.assertIsNone(propose(mismatch, [plan]))
            self.assertIsNone(propose(plan, [plan, mismatch]))
        for other in (
            "한빛은 준비를 완료했고, 사업을 추진할 계획이다.",
            "한빛은 사업 계획을 발표했다.", "한빛은 사업을 추진할 계획이라고 말했다.",
            "현행 규정에 따라 등록해야 한다.", "한빛은 사업을 추진하지 않을 계획이다.",
            "한빛은 사업을 안 추진할 계획이다.", "한빛은 준비를 완료했고 사업을 추진할 계획이다.",
            "준비를 마쳤다. " + plan, "“" + plan + "”", "한빛은 ‘사업’을 추진할 계획이다.",
            "한빛은 현재 사업을 추진한다.", "한빛은 내년에 가능할 예정이다.",
        ):
            with self.subTest(other=other):
                self.assertIsNone(propose(other, [other]))
                self.assertIsNone(propose(plan, [other]))
                self.assertIsNone(propose(other, [plan]))
                self.assertIsNone(propose(plan, [plan, other]))

    def test_explicit_future_plan_disagreements_preserve_reader_and_sources(self):
        statements = [
            "윤 신임 회장은 사업을 적극 추진할 계획이다.",
            "EEA 30개국에서 기존 공급 기반을 강화할 방침이다.",
            "국가별 제품 등록과 인허가 갱신을 추진할 계획이다.",
            "시놀은 오프라인 모임과 여행 서비스를 확대할 계획이다.",
        ]
        body = "이날 " + " ".join(statements)
        facts = [self.fact(f"S{i}", statement=s) for i, s in enumerate(statements, 1)]
        responses = [correction(facts=facts), correction(F1="A", F2="B", F3="B", F4="B")]
        with patch(ADAPTER, side_effect=responses) as chat:
            result = news.read_news_article_reclassified(
                article(body), explicit_future_plan_check=True)
        self.assertEqual(chat.call_count, 2)
        chunk, = result["chunks"]
        self.assertEqual("".join(s["text"] for s in chunk["sources"]), body)
        self.assertTrue(result["sourceCoverageComplete"])
        self.assertTrue(result["validationSuccessful"])
        self.assertTrue(result["reclassificationReview"])
        self.assertFalse(result["semanticCorrectnessVerified"])
        self.assertFalse(result["semanticCompletenessVerified"])
        self.assertEqual(len(chunk["facts"]), 4)
        for i, (before, after) in enumerate(zip(facts, chunk["facts"])):
            self.assertEqual({k: after[k] for k in before}, before)
            self.assertEqual(after["initialStatus"], before["status"])
            model_status = "실제 사건·관측" if i == 0 else "발언·주장·분석"
            self.assertEqual(after["modelClassifiedStatus"], model_status)
            self.assertEqual(after["classifiedStatus"], "예상·조건부")
            self.assertEqual(after["reclassificationReason"],
                             "matching_explicit_future_plan_predicate")
            self.assertTrue(after["reclassificationReview"])
            self.assertIsNone(after["reclassificationError"])

    def test_plan_check_preserves_default_errors_and_uncited_matches(self):
        plan = "한빛은 사업을 추진할 계획이다."
        source = article(plan + " 한빛은 사업을 확대할 계획이다.")
        for options, code, sid, expected in [
            ({}, "A", "S1", "실제 사건·관측"),
            ({"explicit_future_plan_check": True}, "A", "S2", "실제 사건·관측"),
            ({"explicit_future_plan_check": True}, "C", "S1", "예상·조건부"),
            ({"explicit_future_plan_check": True}, "R", "S1", None),
            ({"explicit_future_plan_check": True}, "invalid", "S1", None),
        ]:
            read = correction(facts=[self.fact(sid, statement=plan)])
            with self.subTest(code=code, sid=sid), patch(
                ADAPTER, side_effect=[read, correction(F1=code)]
            ):
                result = news.read_news_article_reclassified(source, **options)
            fact, = result["chunks"][0]["facts"]
            self.assertEqual(fact["classifiedStatus"], expected)
            self.assertEqual(fact["reclassificationReview"], expected is None)
            self.assertNotIn("modelClassifiedStatus", fact)
            self.assertNotIn("reclassificationReason", fact)

    def test_plan_check_respects_amount_validation(self):
        source = article("한빛은 100억원 투자를 추진할 계획이다.")
        bad = self.fact("S1", statement="한빛은 200억원 투자를 추진할 계획이다.")
        with patch(ADAPTER, return_value=correction(facts=[bad])) as chat:
            result = news.read_news_article_reclassified(
                source, allow_partial=True, monetary_amount_check=True,
                explicit_future_plan_check=True)
        self.assertEqual(chat.call_count, 1)
        self.assertEqual(result["chunks"][0]["facts"], [])
        self.assertEqual(result["chunks"][0]["error"], "unsupported_monetary_amount")
        self.assertFalse(result["validationSuccessful"])
        self.assertTrue(result["sourceCoverageComplete"])

    def test_reclassification_rejects_whole_invalid_batch(self):
        read = correction(facts=[self.fact("S1")] * 2)
        duplicate = {"done_reason": "stop", "message": {
            "content": '{"F1":"A","F2":"B","F1":"C"}'}}
        for bad in [duplicate, correction(F1="A"), correction(F1="A", F3="B"),
                    correction(F1="A", F2="D"), correction(F1="A", F2="B", F3="C"),
                    {"done_reason": "length"}, correction(F1="A", F2=[])]:
            with self.subTest(bad=bad), patch(ADAPTER, side_effect=[read, bad]) as chat:
                result = news.read_news_article_reclassified(article("한빛이 공장을 열었다."))
            self.assertEqual(chat.call_count, 2)
            self.assertTrue(result["validationSuccessful"])
            self.assertTrue(result["reclassificationReview"])
            for fact in result["chunks"][0]["facts"]:
                self.assertIsNone(fact["classifiedStatus"])
                self.assertTrue(fact["reclassificationReview"])
                self.assertEqual(fact["reclassificationError"], "invalid_response")

    def test_reclassification_budget_and_coverage(self):
        for length, sizes in [(0, [5, 2]), (1100, [1] * 7), (9000, [])]:
            body = "한빛이 공장을 열었다."
            facts = [self.fact("S1", statement=body + "가" * length)] * (7 if sizes else 1)
            raw = json.dumps({"facts": facts}, ensure_ascii=False)
            calls = [{"done_reason": "stop", "message": {"content": raw}}]
            start = 1
            for size in sizes:
                calls.append(correction(**{f"F{i}": "R" if i == 1 else "A"
                                           for i in range(start, start + size)}))
                start += size
            with patch(ADAPTER, side_effect=calls) as chat:
                result = news.read_news_article_reclassified(
                    dict(article(body), publishedAt="2026-12-03T14:05:06Z"))
            self.assertEqual(chat.call_count, len(calls))
            for call, size in zip(chat.call_args_list[1:], sizes):
                settings = call.args[1]
                self.assertTrue(news.fits_context(settings))
                self.assertEqual(settings["options"]["num_predict"], 512)
                payload = json.loads(settings["messages"][1]["content"])
                self.assertEqual(payload["publishedAt"], "2026-12-03T14:05:06Z")
                items = payload["items"]
                self.assertEqual(len(items), size)
                for item in items.values():
                    self.assertEqual(item["statement"], facts[0]["statement"])
                    self.assertEqual(item["sources"], {"S1": body})
            self.assertTrue(result["sourceCoverageComplete"])
            self.assertTrue(result["reclassificationReview"])
            returned = result["chunks"][0]["facts"]
            self.assertEqual(len(returned), len(facts))
            self.assertIsNone(returned[0]["classifiedStatus"])
            if sizes:
                self.assertEqual(returned[-1]["classifiedStatus"], "실제 사건·관측")
            else:
                self.assertTrue(all(f["reclassificationError"] == "context_exhausted"
                                    for f in returned))

    def test_reclassification_failure_preserves_later_chunks(self):
        body = "한빛이 공장을 열었다.\r\n" * 400
        submitted = {}
        batches = []

        def chat(client, settings):
            payload = json.loads(settings["messages"][1]["content"])
            if "sources" in payload:
                submitted.update(payload["sources"])
                return correction(facts=[self.fact(next(iter(payload["sources"])))] * 5)
            batches.append(list(payload["items"]))
            return correction(**dict.fromkeys(payload["items"], "A")) if len(batches) > 1 else {}

        published = "2026-12-03T14:05:06.123456+09:00"
        fits = news.fits_context

        def check_context(settings):
            payload = json.loads(settings["messages"][1]["content"])
            self.assertEqual(payload["publishedAt"], published)
            return fits(settings)

        with patch(ADAPTER, side_effect=chat), patch.object(news, "fits_context", check_context):
            result = news.read_news_article_reclassified(dict(article(body), publishedAt=published))
        self.assertEqual("".join(submitted.values()), body)
        self.assertGreater(len(batches), 1)
        self.assertEqual(len(batches), len(result["chunks"]))
        self.assertTrue(result["reclassificationReview"])
        self.assertIsNone(result["chunks"][0]["facts"][0]["classifiedStatus"])
        self.assertEqual(result["chunks"][1]["facts"][0]["classifiedStatus"], "실제 사건·관측")

    def test_section_mode_preserves_context_groups_and_classifier_sources(self):
        body = "한빛이 공장을 열었다.\r\n" * 7 + "가" * 5000 + ". " + "공장이 가동됐다. " * 12
        published = "2026-12-03T14:05:06+09:00"
        source = dict(article(body), title="공장 소식", publishedAt=published)
        model = "gemma4:e2b"
        groups = news._read_chunks(body, source["title"], model, published)
        self.assertEqual(len(groups[0]["sources"]), 7)
        self.assertGreater(len(groups), 2)
        reads = []
        classified = []

        def chat(client, settings):
            self.assertTrue(news.fits_context(settings))
            payload = json.loads(settings["messages"][1]["content"])
            if "sources" in payload:
                sources = payload["sources"]
                self.assertEqual(settings, news._read_settings(
                    model, source["title"], sources, published))
                reads.append(list(sources.items()))
                return correction(facts=[self.fact(*sources)])
            items = payload["items"]
            self.assertEqual(settings, news._classification_settings(
                model, source["title"], items, published))
            classified.extend(list(item["sources"].items()) for item in items.values())
            return correction(**dict.fromkeys(items, "A"))

        for options in ({}, {"section_mode": True}):
            reads.clear()
            classified.clear()
            with patch(ADAPTER, side_effect=chat), patch.object(
                news, "_read_chunks", wraps=news._read_chunks
            ) as pack:
                result = news.read_news_article_reclassified(source, **options)
            pack.assert_called_once_with(body, source["title"], model, published)
            actual = [chunk["sources"] for chunk in result["chunks"]]
            if options:
                self.assertIs(result["sectionMode"], True)
                self.assertTrue(all(1 <= len(section) <= 5 for section in actual))
                expected = []
                for group in groups:
                    spans = group["sources"]
                    expected.extend(spans[i:i + 5] for i in range(0, len(spans), 5))
                self.assertEqual(actual, expected)
            else:
                self.assertNotIn("sectionMode", result)
                self.assertEqual(actual, [group["sources"] for group in groups])
            spans = [span for section in actual for span in section]
            self.assertEqual(spans, [s for group in groups for s in group["sources"]])
            self.assertEqual("".join(s["text"] for s in spans), body)
            self.assertTrue(result["sourceCoverageComplete"])
            self.assertEqual(reads, [[(s["id"], s["text"]) for s in c] for c in actual])
            self.assertEqual(classified, reads)

    def test_isolate_section_title_changes_only_later_reader_titles(self):
        published = "2026-12-03T14:05:06+09:00"
        body = "한빛이 공장을 열었다. " * 11
        source = dict(article(body), title="공장 소식", publishedAt=published)
        model = "gemma4:e2b"

        def run(**options):
            reads = []
            classifications = []

            def chat(client, settings):
                payload = json.loads(settings["messages"][1]["content"])
                if "sources" in payload:
                    sources = payload["sources"]
                    title = "" if options and reads else source["title"]
                    self.assertEqual(settings, news._read_settings(
                        model, title, sources, published))
                    reads.append(list(sources.items()))
                    return correction(facts=[self.fact(*sources)])
                items = payload["items"]
                self.assertEqual(settings, news._classification_settings(
                    model, source["title"], items, published))
                classifications.append(settings)
                return correction(**dict.fromkeys(items, "A"))

            with patch(ADAPTER, side_effect=chat), patch.object(
                news, "_read_chunks", wraps=news._read_chunks
            ) as pack:
                result = news.read_news_article_reclassified(source, section_mode=True, **options)
            pack.assert_called_once_with(body, source["title"], model, published)
            self.assertEqual(len(reads), 3)
            self.assertTrue(classifications)
            self.assertTrue(result["sourceCoverageComplete"])
            return reads, classifications, result

        self.assertEqual(run(), run(isolate_section_title=True))

    def test_isolate_section_title_rejects_citation_from_first_section(self):
        source = dict(article("한빛이 공장을 열었다. " * 6), title="공장 소식")
        response = correction(facts=[self.fact("S1")])
        with patch(ADAPTER, return_value=response), self.assertRaisesRegex(
            ValueError, "NEWS_FACTS_INVALID:S6:invalid_evidence"
        ):
            news.read_news_article(source, section_mode=True, isolate_section_title=True)

    def test_section_mode_checks_context_before_submission(self):
        with patch(ADAPTER) as chat:
            with self.assertRaisesRegex(ValueError, "NEWS_CONTEXT_EXHAUSTED"):
                news.read_news_article_reclassified(
                    dict(article("한빛이 공장을 열었다."), title="가" * news.CONTEXT),
                    section_mode=True,
                )
            chat.assert_not_called()
