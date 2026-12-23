"""Multi-turn state tracking and reply routing for Vera."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from config import CONFIG, BotConfig
from guardrails import (
    detect_message_language,
    is_repetitive,
    normalize_text,
    resolve_language_mode,
    similarity,
    tighten_copy,
)
from llm_adapters import LLMUnavailableError, generate_text

AUTO_REPLY_PATTERNS = (
    r"thank you for contacting",
    r"thanks for contacting",
    r"thank you for reaching out",
    r"our team will (?:respond|get back|reply)",
    r"will get back to you (?:shortly|soon|asap)",
    r"we(?:'re| are) (?:currently )?(?:away|closed|unavailable)",
    r"out of office",
    r"automated (?:assistant|message|reply|response)",
    r"this is an auto[- ]?reply",
    r"hamari team tak",
    r"sujhaav hamari team",
    r"aapki jaankari ke liye.{0,20}shukriya",
    r"aapke sandesh ke liye dhanyavad",
    r"abhi hum available nahi",
)

HOSTILE_PATTERNS = (
    r"\bstop\b",
    r"\bunsubscribe\b",
    r"\bspam\b",
    r"\buseless\b",
    r"\bnot interested\b",
    r"\bdon'?t message\b",
    r"\bdo not message\b",
    r"\bleave me alone\b",
    r"\bblock(?:ing)?\b",
    r"\bfraud\b",
    r"\bscam\b",
    r"\bmat bhej",
    r"\bband karo\b",
    r"\bbakwas\b",
    r"\bpareshan mat\b",
    r"\bnahi chahiye\b",
)

COMMITMENT_PATTERNS = (
    r"\blet'?s do it\b",
    r"\bok(?:ay)? let'?s\b",
    r"\bgo ahead\b",
    r"\bwhat'?s next\b",
    r"\bwhats next\b",
    r"\bi want to join\b",
    r"\bmujhe.{0,12}jud(?:n|rn)a hai\b",
    r"\bsend (?:me )?(?:it|the|that|abstract|list|link|guide|draft|details)\b",
    r"\bplease (?:proceed|share|send|update|do)\b",
    r"\byes(?:,? please)?\b",
    r"\bconfirm(?:ed)?\b",
    r"\bcount me in\b",
    r"\bready\b",
    r"\bchalega\b",
    r"\bkar do\b",
    r"\bkar dijiye\b",
    r"\bbhej do\b",
    r"\bbhej dijiye\b",
    r"\bhaan(?:ji)?\b",
    r"\bzaroor\b",
    r"\btheek hai\b",
    r"\bthik hai\b",
    r"\bdone\b",
)

DEFERRAL_PATTERNS = (
    r"\bbusy right now\b",
    r"\bcall (?:me )?later\b",
    r"\btalk later\b",
    r"\bmessage (?:me )?later\b",
    r"\bmaybe later\b",
    r"\btomorrow\b",
    r"\bnext week\b",
    r"\bnot right now\b",
    r"\bbaad mein\b",
    r"\babhi time nahi\b",
    r"\bkal baat\b",
)

OFF_TOPIC_PATTERNS = (
    r"\bgst\b",
    r"\bincome tax\b",
    r"\bitr\b",
    r"\bfile my tax\b",
    r"\bweather\b",
    r"\bcricket score\b",
    r"\bjoke\b",
    r"\bhomework\b",
    r"\brecipe\b",
    r"\bstock tip\b",
    r"\bflight ticket\b",
)

QUESTION_PATTERNS = (
    r"\?",
    r"\bhow much\b",
    r"\bprice\b",
    r"\bcost\b",
    r"\bkitna\b",
    r"\bkya hai\b",
    r"\bkaise\b",
    r"\bwhen\b",
    r"\bdetails\b",
)


@dataclass
class ConversationState:
    conversation_id: str
    merchant_id: str = ""
    customer_id: Optional[str] = None
    trigger_kind: str = "generic"
    trigger_payload: Dict[str, Any] = field(default_factory=dict)
    merchant: Dict[str, Any] = field(default_factory=dict)
    category: Dict[str, Any] = field(default_factory=dict)
    customer: Optional[Dict[str, Any]] = None
    turns: List[Dict[str, str]] = field(default_factory=list)
    bot_messages: List[str] = field(default_factory=list)
    incoming_messages: List[str] = field(default_factory=list)
    auto_reply_count: int = 0
    mode: str = "engage"
    ended: bool = False


def _matches_any(text: str, patterns: tuple[str, ...]) -> bool:
    low = (text or "").lower()
    return any(re.search(pat, low) for pat in patterns)


def _check_auto_reply(
    message: str,
    state: ConversationState,
    merchant_recent_incoming: Optional[List[str]] = None,
) -> tuple[bool, str]:
    if _matches_any(message, AUTO_REPLY_PATTERNS):
        return True, "canned_pattern"

    norm = normalize_text(message)
    if not norm:
        return True, "empty_message"

    if len(norm.split()) >= 4:
        if any(similarity(message, prev) >= 0.90 for prev in state.incoming_messages):
            return True, "repeated_in_thread"
        # Some harnesses open a fresh conversation_id per turn, so also check per-merchant history.
        if merchant_recent_incoming and any(
            similarity(message, prev) >= 0.90 for prev in merchant_recent_incoming
        ):
            return True, "repeated_across_threads"

    return False, ""


def _pick_fresh(candidates: List[str], prior_bot_msgs: List[str]) -> str:
    for cand in candidates:
        if not is_repetitive(cand, prior_bot_msgs):
            return tighten_copy(cand)
    return tighten_copy(candidates[0])


def _owner_label(state: ConversationState, lang: str) -> str:
    slug = str(state.category.get("slug") or state.merchant.get("category_slug") or "").lower()
    first = str(state.merchant.get("identity", {}).get("owner_first_name") or "").strip()
    if slug == "dentists" and first:
        return f"Dr. {re.sub(r'^dr\.?\s*', '', first, flags=re.IGNORECASE)}"
    if first:
        return f"{first} ji" if lang == "hi" else first
    return "team"


def respond(
    state: ConversationState,
    merchant_message: str,
    *,
    merchant_recent_incoming: Optional[List[str]] = None,
    config: BotConfig = CONFIG,
    use_llm: bool = False,
) -> Dict[str, Any]:
    """Return the next turn action: `send`, `wait`, or `end`."""
    msg = (merchant_message or "").strip()
    turn_lang = detect_message_language(msg)
    lang = turn_lang if turn_lang in {"hi", "hi-en"} else resolve_language_mode(
        state.merchant, state.customer, latest_incoming=msg
    )
    owner = _owner_label(state, lang)
    biz = str(state.merchant.get("identity", {}).get("name") or "your listing")

    if _matches_any(msg, HOSTILE_PATTERNS):
        state.ended = True
        state.mode = "exit"
        state.turns.append({"from": "merchant", "msg": msg})
        return {
            "action": "end",
            "rationale": "Merchant asked to stop; closed politely without pushing back.",
        }

    is_auto, auto_reason = _check_auto_reply(msg, state, merchant_recent_incoming)
    state.incoming_messages.append(msg)
    state.turns.append({"from": "merchant", "msg": msg})

    if is_auto:
        state.auto_reply_count += 1
        seen_before = bool(
            merchant_recent_incoming
            and any(similarity(msg, prev) >= 0.90 for prev in merchant_recent_incoming)
        )
        if state.auto_reply_count >= 2 or seen_before or auto_reason.startswith("repeated_"):
            state.ended = True
            state.mode = "exit"
            return {
                "action": "end",
                "rationale": f"Repeated auto-reply ({auto_reason}); stopped to avoid wasted turns.",
            }

        body = (
            f"Samajh gayi — yeh auto-reply lag raha hai. Owner/manager jab free hon, "
            f"bas YES reply kar dein aur main {biz} ka exact update bhej dungi."
            if lang in {"hi-en", "hi"}
            else f"Got it — looks like an automated reply. When the owner/manager is free, "
            f"reply YES here and I'll send the next step for {biz}."
        )
        state.bot_messages.append(body)
        state.turns.append({"from": "vera", "msg": body})
        return {
            "action": "send",
            "body": body,
            "cta": "binary",
            "rationale": f"First auto-reply ({auto_reason}); sent one short nudge for a human reply.",
        }

    if _matches_any(msg, DEFERRAL_PATTERNS):
        wait_secs = 3600 if ("later" in msg.lower() or "baad" in msg.lower()) else 86400
        return {
            "action": "wait",
            "wait_seconds": wait_secs,
            "rationale": "Merchant asked to follow up later.",
        }

    if _matches_any(msg, OFF_TOPIC_PATTERNS):
        if lang in {"hi-en", "hi"}:
            options = [
                f"{owner}, GST ya tax filing mera scope nahi hai — uske liye aapke CA best rahenge. "
                f"Main {biz} ke Google profile, offers, aur customer reminders mein help kar sakti hoon. Wahan kuch update karein?",
                f"Fair ask {owner}, par main sirf {biz} ki magicpin aur Google listing handle karti hoon. "
                f"Kya main aaj aapke offer ya profile checklist pe kaam karoon?",
            ]
        else:
            options = [
                f"I can't help with tax or GST filing — your CA is the right person for that. "
                f"I handle {biz}'s Google Business Profile, offers, and customer follow-ups. Want to pick up there?",
                f"That's outside what I cover, {owner}. My focus is {biz}'s visibility, offers, and customer recalls. "
                f"Should we continue the listing update?",
            ]
        body = _pick_fresh(options, state.bot_messages)
        state.bot_messages.append(body)
        state.turns.append({"from": "vera", "msg": body})
        return {
            "action": "send",
            "body": body,
            "cta": "open_ended",
            "rationale": "Polite boundary on off-topic question with a redirect back to the listing.",
        }

    # Switch straight to action mode once the merchant commits — don't re-qualify.
    if _matches_any(msg, COMMITMENT_PATTERNS):
        state.mode = "action"
        topic = str(state.trigger_kind or "").lower()
        if lang in {"hi-en", "hi"}:
            if topic == "supply_alert":
                options = [
                    f"Done, {owner}. Step 1: flagged batches shelf se alag rakhein. Step 2: affected repeat-Rx customers ki list prepare ho rahi hai — confirm karne ke liye batch count share kar dein.",
                ]
            elif topic == "research_digest":
                options = [
                    f"Done, {owner}. Main 2-minute summary aur patient-shareable WhatsApp draft bhej rahi hoon — review karke confirm kar dijiye.",
                ]
            else:
                options = [
                    f"Done, {owner}. Step 1: {biz} ka draft aur action checklist ready kar rahi hoon. Step 2: confirmation ke liye yahin bhej dungi — koi change chahiye toh bata dein.",
                    f"Confirm ho gaya, {owner}. {biz} ka draft prepare ho raha hai, main agle step ka confirmation bhej rahi hoon.",
                ]
        else:
            if topic == "supply_alert":
                options = [
                    f"Done, {owner}. Step 1: quarantine the flagged batches. Step 2: I'm preparing the checklist for affected repeat-Rx customers — share your batch count to confirm.",
                ]
            elif topic == "research_digest":
                options = [
                    f"Done, {owner}. Sending the 2-minute abstract and ready patient-ed WhatsApp draft next. Let me know once you want it tweaked or shared.",
                ]
            else:
                options = [
                    f"Done, {owner} — moving straight to action. Step 1: preparing the draft and checklist for {biz}. Step 2: sending it here for your final sign-off.",
                    f"Confirmed, {owner}. Proceeding with {biz}'s update now — review the draft I'm sending and confirm when ready.",
                ]
        body = _pick_fresh(options, state.bot_messages)
        state.bot_messages.append(body)
        state.turns.append({"from": "vera", "msg": body})
        return {
            "action": "send",
            "body": body,
            "cta": "none",
            "rationale": "Merchant committed; moved straight into action mode with concrete next steps.",
        }

    if len(state.turns) >= config.max_turn_depth * 2:
        state.ended = True
        state.mode = "exit"
        return {
            "action": "end",
            "rationale": "Reached thread turn cap; closing politely.",
        }

    if use_llm and config.effective_provider != "fallback":
        try:
            prompt = json.dumps(
                {
                    "lang_mode": lang,
                    "owner": owner,
                    "business": biz,
                    "trigger_kind": state.trigger_kind,
                    "recent_turns": state.turns[-6:],
                    "merchant_message": msg,
                },
                ensure_ascii=False,
            )
            system = (
                f"You are Vera on WhatsApp. Reply in natural {lang} with calm, direct, concise phrasing "
                "(1-3 short sentences, no filler, stay grounded in the conversation). "
                'Return JSON: {"body": "...", "cta": "binary|open_ended|none", "rationale": "..."}'
            )
            raw = generate_text(prompt, system=system, config=config, max_tokens=260, temperature=0.0)
            match = re.search(r"\{[\s\S]*\}", raw)
            if match:
                parsed = json.loads(match.group())
                cand = tighten_copy(str(parsed.get("body", "")))
                if cand and not is_repetitive(cand, state.bot_messages):
                    state.bot_messages.append(cand)
                    state.turns.append({"from": "vera", "msg": cand})
                    return {
                        "action": "send",
                        "body": cand,
                        "cta": str(parsed.get("cta", "open_ended")),
                        "rationale": str(parsed.get("rationale", "Contextual reply.")),
                    }
        except (LLMUnavailableError, json.JSONDecodeError, KeyError, TypeError):
            pass

    offers = [o.get("title") for o in (state.merchant.get("offers") or []) if o.get("status") == "active"]
    offer_str = f" Active offer: {offers[0]}." if offers else ""
    if _matches_any(msg, QUESTION_PATTERNS):
        if lang in {"hi-en", "hi"}:
            options = [
                f"Seedha jawab, {owner}: {biz} ke liye setup simple hai.{offer_str} "
                f"Draft ready karke bhej doon? Reply YES to proceed.",
                f"Clear detail, {owner}: aapke existing verified data se hi start hoga, extra time nahi lagega.{offer_str} "
                f"Confirm karein toh abhi bhej doon — YES?",
            ]
        else:
            options = [
                f"Direct answer, {owner}: setup reuses your existing listing details so it takes under 5 minutes.{offer_str} "
                f"Want the draft now? Reply YES.",
                f"Here's the breakdown, {owner}: no extra paperwork — I'll prep the exact update for {biz}.{offer_str} "
                f"Reply YES to proceed.",
            ]
    else:
        if lang in {"hi-en", "hi"}:
            options = [
                f"Samajh gayi, {owner}. {biz} ka next step ready hai — draft dekhne ke liye YES reply karein.",
                f"Noted, {owner}. Koi sawaal ho toh pooch sakte hain; proceed karne ke liye YES reply karein.",
            ]
        else:
            options = [
                f"Got it, {owner}. Reply YES whenever you want the draft for {biz}.",
                f"Noted, {owner}. Let me know if you want anything changed, or reply YES to go ahead.",
            ]

    body = _pick_fresh(options, state.bot_messages)
    state.bot_messages.append(body)
    state.turns.append({"from": "vera", "msg": body})
    return {
        "action": "send",
        "body": body,
        "cta": "binary",
        "rationale": f"Short {lang} follow-up without repeating earlier copy.",
    }
