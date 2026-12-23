"""Unit tests for Sajal Studio's Vera bot."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import bot  # noqa: E402
from composer import compose_message  # noqa: E402
from config import CONFIG  # noqa: E402
from conversation_handlers import ConversationState, respond  # noqa: E402
from guardrails import INTERNAL_JARGON_TOKENS, check_taboos, detect_message_language  # noqa: E402

DATASET = ROOT.parent / "magicpin-ai-challenge" / "dataset"


def _load_seed() -> tuple[dict, dict, dict, list]:
    cats = {}
    for f in (DATASET / "categories").glob("*.json"):
        data = json.loads(f.read_text(encoding="utf-8"))
        cats[data["slug"]] = data
    merchants = {
        m["merchant_id"]: m
        for m in json.loads((DATASET / "merchants_seed.json").read_text(encoding="utf-8"))["merchants"]
    }
    customers = {
        c["customer_id"]: c
        for c in json.loads((DATASET / "customers_seed.json").read_text(encoding="utf-8"))["customers"]
    }
    triggers = json.loads((DATASET / "triggers_seed.json").read_text(encoding="utf-8"))["triggers"]
    return cats, merchants, customers, triggers


class TestComposerAndSubmission(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cats, cls.merchants, cls.customers, cls.triggers = _load_seed()

    def test_metadata_identity(self) -> None:
        self.assertEqual(CONFIG.team_name, "Sajal Studio")
        self.assertIn("Sajal Kumar Baranwal", CONFIG.team_members)
        self.assertEqual(CONFIG.contact_email, "sajalkumarbaranwal13@gmail.com")
        self.assertEqual(CONFIG.llm_provider, "gemini")

    def test_all_seed_triggers_clean(self) -> None:
        required = {"body", "cta", "send_as", "suppression_key", "rationale"}
        for trg in self.triggers:
            merchant = self.merchants[trg["merchant_id"]]
            category = self.cats[merchant["category_slug"]]
            customer = self.customers.get(trg["customer_id"]) if trg.get("customer_id") else None
            out = compose_message(category, merchant, trg, customer, use_llm=False)
            self.assertTrue(required.issubset(out.keys()))
            self.assertTrue(out["body"].strip(), trg["id"])
            for tok in INTERNAL_JARGON_TOKENS:
                self.assertNotIn(tok.lower(), out["body"].lower(), f"{tok} leaked in {trg['id']}")
            self.assertEqual(check_taboos(out["body"], category), [], trg["id"])

    def test_dentist_research_digest(self) -> None:
        trg = self.triggers[0]
        merchant = self.merchants[trg["merchant_id"]]
        out = compose_message(self.cats["dentists"], merchant, trg, None, use_llm=False)
        self.assertIn("Dr. Meera", out["body"])
        self.assertIn("JIDA", out["body"])
        self.assertIn("2,100", out["body"])
        self.assertIn("38%", out["body"])
        self.assertEqual(out["send_as"], "vera")

    def test_customer_recall_due(self) -> None:
        trg = self.triggers[2]
        merchant = self.merchants[trg["merchant_id"]]
        customer = self.customers[trg["customer_id"]]
        out = compose_message(self.cats["dentists"], merchant, trg, customer, use_llm=False)
        self.assertEqual(out["send_as"], "merchant_on_behalf")
        self.assertIn("Priya", out["body"])
        self.assertIn("₹299", out["body"])
        self.assertIn("Wed 5 Nov, 6pm", out["body"])

    def test_airline_category_fallback(self) -> None:
        cat = {
            "slug": "airlines",
            "voice": {"tone": "airline_concise", "vocab_taboo": ["guaranteed on-time"]},
            "peer_stats": {"avg_ctr": 0.042},
            "offer_catalog": [{"title": "Priority Lounge Access @ ₹999", "type": "service_at_price"}],
            "digest": [],
        }
        merchant = {
            "merchant_id": "m_air_001",
            "category_slug": "airlines",
            "identity": {
                "name": "SkyLine Desk",
                "city": "Delhi",
                "locality": "IGI T3",
                "languages": ["en", "hi"],
                "owner_first_name": "Aarav",
            },
            "performance": {"views": 8400, "calls": 92, "ctr": 0.039},
            "offers": [],
        }
        trg = {"id": "trg_air_001", "scope": "merchant", "kind": "generic", "payload": {}, "suppression_key": "air:001"}
        out = compose_message(cat, merchant, trg, None, use_llm=False)
        self.assertIn("SkyLine Desk", out["body"])
        self.assertIn("8400", out["body"])

    def test_submission_jsonl_shape(self) -> None:
        path = ROOT / "submission.jsonl"
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(lines), 30)
        seen = set()
        for ln in lines:
            row = json.loads(ln)
            for key in ("test_id", "body", "cta", "send_as", "suppression_key", "rationale"):
                self.assertIn(key, row)
            self.assertTrue(row["body"].strip())
            self.assertNotIn(row["test_id"], seen)
            seen.add(row["test_id"])


class TestConversationHandlers(unittest.TestCase):
    def _state(self, conv_id: str = "conv_1") -> ConversationState:
        return ConversationState(
            conversation_id=conv_id,
            merchant_id="m_001",
            trigger_kind="research_digest",
            merchant={
                "identity": {"name": "Dr. Meera's Dental Clinic", "owner_first_name": "Meera", "languages": ["en", "hi"]},
                "category_slug": "dentists",
                "offers": [{"title": "Dental Cleaning @ ₹299", "status": "active"}],
            },
            category={"slug": "dentists"},
        )

    def test_auto_reply_across_rotated_conv_ids(self) -> None:
        msg = "Thank you for contacting us! Our team will respond shortly."
        r1 = respond(self._state("conv_auto_1"), msg, merchant_recent_incoming=[])
        self.assertEqual(r1["action"], "send")
        r2 = respond(self._state("conv_auto_2"), msg, merchant_recent_incoming=[msg])
        self.assertEqual(r2["action"], "end")

    def test_intent_transition_goes_to_action(self) -> None:
        res = respond(self._state(), "Ok lets do it. Whats next?")
        self.assertEqual(res["action"], "send")
        low = res["body"].lower()
        self.assertTrue(any(w in low for w in ("done", "sending", "draft", "confirm", "next")))
        self.assertFalse(any(q in low for q in ("would you", "do you", "can you tell")))

    def test_hostile_reply_ends_thread(self) -> None:
        res = respond(self._state(), "Stop messaging me. This is useless spam.")
        self.assertEqual(res["action"], "end")

    def test_off_topic_redirects(self) -> None:
        res = respond(self._state(), "Can you also help me file my GST?")
        self.assertEqual(res["action"], "send")
        self.assertIn("GST", res["body"])

    def test_turn_level_hinglish_switch(self) -> None:
        self.assertEqual(detect_message_language("Mujhe magicpin judna hai"), "hi-en")
        self.assertEqual(detect_message_language("Please send the summary"), "en")
        state = self._state()
        res = respond(state, "Haan chalega, mujhe detail bhej do")
        self.assertEqual(res["action"], "send")
        self.assertEqual(state.mode, "action")

    def test_deferral_returns_wait(self) -> None:
        res = respond(self._state(), "Busy right now, call me later")
        self.assertEqual(res["action"], "wait")
        self.assertGreater(res["wait_seconds"], 0)


class TestStoreHelpers(unittest.TestCase):
    def test_consent_and_expiry(self) -> None:
        self.assertFalse(bot._has_consent({"consent": {"opted_in_at": None, "scope": []}}, "recall_due"))
        self.assertFalse(
            bot._has_consent(
                {"consent": {"opted_in_at": "2026-01-01", "scope": ["recall_reminders"]}, "preferences": {"reminder_opt_in": False}},
                "recall_due",
            )
        )
        self.assertTrue(
            bot._has_consent(
                {"consent": {"opted_in_at": "2026-01-01", "scope": ["recall_reminders"]}, "preferences": {"reminder_opt_in": True}},
                "recall_due",
            )
        )
        self.assertTrue(bot._is_expired("2026-04-01T00:00:00Z", "2026-04-26T00:00:00Z"))
        self.assertFalse(bot._is_expired("2026-05-01T00:00:00Z", "2026-04-26T00:00:00Z"))


if __name__ == "__main__":
    unittest.main()
