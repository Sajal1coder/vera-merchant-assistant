"""
Entrypoint for Sajal Studio's Vera bot.

Exposes:
- `compose(category, merchant, trigger, customer=None)` for direct Python eval
- FastAPI server with /v1/healthz, /v1/metadata, /v1/context, /v1/tick,
  /v1/reply, and /v1/teardown
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

from composer import compose_message
from config import CONFIG
from conversation_handlers import ConversationState, respond as handle_reply
from llm_adapters import LAST_LLM_STATUS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("sajal_studio.bot")

try:
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel, Field
except ImportError:
    FastAPI = None  # type: ignore
    JSONResponse = None  # type: ignore
    BaseModel = object  # type: ignore
    Field = lambda default=None, **_: default  # type: ignore


VALID_SCOPES = {"category", "merchant", "customer", "trigger"}
START_TIME = time.time()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _is_expired(expires_at: Optional[str], now_iso: str) -> bool:
    if not expires_at:
        return False
    try:
        exp = datetime.fromisoformat(str(expires_at).replace("Z", "+00:00"))
        now = datetime.fromisoformat(str(now_iso).replace("Z", "+00:00"))
        if exp.tzinfo is None:
            exp = exp.replace(tzinfo=timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        return exp < now
    except ValueError:
        return False


def _has_consent(customer: Optional[Dict[str, Any]], trigger_kind: str) -> bool:
    if not customer:
        return True
    consent = customer.get("consent") or {}
    prefs = customer.get("preferences") or {}
    if prefs.get("reminder_opt_in") is False or not consent.get("opted_in_at"):
        return False
    scopes = [str(s).lower() for s in (consent.get("scope") or [])]
    if not scopes:
        return False
    if "recall" in trigger_kind.lower():
        return any(k in s for s in scopes for k in ("recall", "reminder"))
    return True


def compose(
    category: Dict[str, Any],
    merchant: Dict[str, Any],
    trigger: Dict[str, Any],
    customer: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compose a single outbound WhatsApp message from the 4 context dicts."""
    composed = compose_message(category, merchant, trigger, customer, config=CONFIG)
    return {
        "body": composed["body"],
        "cta": composed["cta"],
        "send_as": composed["send_as"],
        "suppression_key": composed["suppression_key"],
        "rationale": composed["rationale"],
        "template_name": composed["template_name"],
        "template_params": composed["template_params"],
    }


class BotStore:
    def __init__(self) -> None:
        self.contexts: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self.sent_suppressions: Set[str] = set()
        self.sent_trigger_ids: Set[str] = set()
        self.conversations: Dict[str, ConversationState] = {}
        self.merchant_incoming_history: Dict[str, List[str]] = {}
        self.merchant_bot_history: Dict[str, List[str]] = {}

    def reset(self) -> None:
        self.contexts.clear()
        self.sent_suppressions.clear()
        self.sent_trigger_ids.clear()
        self.conversations.clear()
        self.merchant_incoming_history.clear()
        self.merchant_bot_history.clear()

    def counts(self) -> Dict[str, int]:
        counts = {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
        for scope, _ in self.contexts:
            counts[scope] = counts.get(scope, 0) + 1
        return counts

    def get_payload(self, scope: str, context_id: Optional[str]) -> Optional[Dict[str, Any]]:
        if not context_id:
            return None
        entry = self.contexts.get((scope, context_id))
        return entry["payload"] if entry else None


STORE = BotStore()


if FastAPI is not None:
    app = FastAPI(
        title=f"{CONFIG.team_name} - Vera",
        description="Merchant WhatsApp assistant by Sajal Kumar Baranwal.",
        version=CONFIG.version,
    )

    class ContextPushBody(BaseModel):
        scope: str
        context_id: str
        version: int
        payload: Dict[str, Any]
        delivered_at: str

    class TickBody(BaseModel):
        now: str
        available_triggers: List[str] = Field(default_factory=list)

    class ReplyBody(BaseModel):
        conversation_id: str
        merchant_id: Optional[str] = None
        customer_id: Optional[str] = None
        from_role: str = "merchant"
        message: str
        received_at: str
        turn_number: int = 1

    @app.get("/")
    async def root() -> Dict[str, Any]:
        return {
            "service": CONFIG.team_name,
            "status": "ok",
            "endpoints": ["/v1/healthz", "/v1/metadata", "/v1/context", "/v1/tick", "/v1/reply"],
        }

    @app.get("/health")
    @app.get("/v1/healthz")
    async def healthz() -> Dict[str, Any]:
        return {
            "status": "ok",
            "uptime_seconds": int(time.time() - START_TIME),
            "contexts_loaded": STORE.counts(),
        }

    @app.get("/v1/llm-status")
    async def llm_status() -> Dict[str, Any]:
        return {
            "configured_provider": CONFIG.llm_provider,
            "effective_provider": CONFIG.effective_provider,
            "active_model": CONFIG.active_model,
            "api_key_present": bool(CONFIG.api_key_for(CONFIG.llm_provider)),
            **LAST_LLM_STATUS,
        }

    @app.get("/v1/metadata")
    async def metadata() -> Dict[str, Any]:
        return {
            "team_name": CONFIG.team_name,
            "team_members": CONFIG.team_members,
            "model": CONFIG.active_model,
            "provider": CONFIG.effective_provider,
            "approach": CONFIG.approach_summary,
            "contact_email": CONFIG.contact_email,
            "version": CONFIG.version,
            "submitted_at": CONFIG.submitted_at,
        }

    @app.post("/v1/context")
    async def push_context(body: ContextPushBody):
        scope = body.scope.strip().lower()
        if scope not in VALID_SCOPES:
            return JSONResponse(
                status_code=400,
                content={
                    "accepted": False,
                    "reason": "invalid_scope",
                    "details": f"Expected one of {sorted(VALID_SCOPES)}, got '{body.scope}'.",
                },
            )
        if body.version < 1:
            return JSONResponse(
                status_code=400,
                content={
                    "accepted": False,
                    "reason": "invalid_version",
                    "details": "version must be >= 1.",
                },
            )

        key = (scope, body.context_id)
        existing = STORE.contexts.get(key)
        if existing and existing["version"] >= body.version:
            return JSONResponse(
                status_code=409,
                content={
                    "accepted": False,
                    "reason": "stale_version",
                    "current_version": existing["version"],
                },
            )

        STORE.contexts[key] = {
            "version": body.version,
            "payload": body.payload,
            "delivered_at": body.delivered_at,
        }
        return {
            "accepted": True,
            "ack_id": f"ack_{body.context_id}_v{body.version}",
            "stored_at": _utc_now_iso(),
        }

    @app.post("/v1/tick")
    async def tick(body: TickBody) -> Dict[str, Any]:
        trigger_ids = body.available_triggers or [
            cid for (scope, cid) in STORE.contexts if scope == "trigger"
        ]
        seen_ids: Set[str] = set()
        candidates: List[Tuple[int, str, Dict[str, Any]]] = []
        for tid in trigger_ids:
            if tid in seen_ids:
                continue
            seen_ids.add(tid)
            trg = STORE.get_payload("trigger", tid)
            if trg:
                candidates.append((int(trg.get("urgency", 1) or 1), tid, trg))

        candidates.sort(key=lambda item: (-item[0], item[1]))

        actions: List[Dict[str, Any]] = []
        sent_merchants: Set[str] = set()
        # Reserve enough margin so /v1/tick always returns well inside the 30s judge timeout.
        tick_deadline = time.time() + 20.0

        for _, tid, trg in candidates:
            if len(actions) >= CONFIG.max_actions_per_tick:
                break
            if tid in STORE.sent_trigger_ids:
                continue
            supp_key = str(trg.get("suppression_key") or "").strip()
            if supp_key and supp_key in STORE.sent_suppressions:
                continue
            if _is_expired(trg.get("expires_at"), body.now):
                continue

            merchant_id = trg.get("merchant_id") or trg.get("payload", {}).get("merchant_id")
            if not merchant_id or merchant_id in sent_merchants:
                continue

            merchant = STORE.get_payload("merchant", merchant_id)
            if not merchant:
                continue
            cat_slug = merchant.get("category_slug") or trg.get("payload", {}).get("category")
            category = STORE.get_payload("category", cat_slug)
            if not category:
                continue

            customer_id = trg.get("customer_id")
            customer = STORE.get_payload("customer", customer_id) if customer_id else None
            if trg.get("scope") == "customer" and (
                not customer or not _has_consent(customer, str(trg.get("kind", "")))
            ):
                continue

            composed = compose_message(
                category,
                merchant,
                trg,
                customer,
                config=CONFIG,
                previous_bodies=STORE.merchant_bot_history.get(merchant_id, []),
                deadline=tick_deadline,
            )

            conv_id = f"conv_{merchant_id}_{tid}"
            STORE.conversations[conv_id] = ConversationState(
                conversation_id=conv_id,
                merchant_id=merchant_id,
                customer_id=customer_id,
                trigger_kind=str(trg.get("kind", "generic")),
                trigger_payload=trg.get("payload") or {},
                merchant=merchant,
                category=category,
                customer=customer,
                turns=[{"from": "vera", "msg": composed["body"]}],
                bot_messages=[composed["body"]],
            )
            STORE.merchant_bot_history.setdefault(merchant_id, []).append(composed["body"])
            STORE.sent_trigger_ids.add(tid)
            if supp_key:
                STORE.sent_suppressions.add(supp_key)
            sent_merchants.add(merchant_id)

            actions.append(
                {
                    "conversation_id": conv_id,
                    "merchant_id": merchant_id,
                    "customer_id": customer_id,
                    "send_as": composed["send_as"],
                    "trigger_id": tid,
                    "template_name": composed["template_name"],
                    "template_params": composed["template_params"],
                    "body": composed["body"],
                    "cta": composed["cta"],
                    "suppression_key": composed["suppression_key"],
                    "rationale": composed["rationale"],
                }
            )

        return {"actions": actions}

    @app.post("/v1/reply")
    async def reply(body: ReplyBody) -> Dict[str, Any]:
        merchant_id = body.merchant_id or ""
        state = STORE.conversations.get(body.conversation_id)

        if state is None:
            merchant = STORE.get_payload("merchant", merchant_id) or {}
            category = STORE.get_payload("category", merchant.get("category_slug")) or {}
            customer = STORE.get_payload("customer", body.customer_id) if body.customer_id else None
            state = ConversationState(
                conversation_id=body.conversation_id,
                merchant_id=merchant_id,
                customer_id=body.customer_id,
                merchant=merchant,
                category=category,
                customer=customer,
            )
            STORE.conversations[body.conversation_id] = state

        recent = STORE.merchant_incoming_history.get(merchant_id, []) if merchant_id else []
        decision = handle_reply(
            state,
            body.message,
            merchant_recent_incoming=recent,
            config=CONFIG,
            use_llm=True,
        )

        if merchant_id:
            STORE.merchant_incoming_history.setdefault(merchant_id, []).append(body.message)
            if decision.get("action") == "send" and decision.get("body"):
                STORE.merchant_bot_history.setdefault(merchant_id, []).append(decision["body"])

        return decision

    @app.post("/v1/teardown")
    async def teardown() -> Dict[str, Any]:
        STORE.reset()
        return {"cleared": True, "cleared_at": _utc_now_iso()}


if __name__ == "__main__":
    import uvicorn  # type: ignore

    uvicorn.run("bot:app", host="0.0.0.0", port=8080, reload=False)
