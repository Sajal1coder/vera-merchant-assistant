"""Post-composition checks: language routing, tone cleanup, taboo & grounding rules."""

from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple


# Internal context keys that should never leak into outbound copy.
INTERNAL_JARGON_TOKENS = (
    "suppression_key",
    "ctr_below_peer_median",
    "stale_posts:",
    "high_risk_adult_cohort",
    "engaged_in_last_48h",
    "dormant_with_vera",
    "perf_dip_severe",
    "perf_dip_post_expiry",
    "renewal_due_soon:",
    "unverified_gbp",
    "winback_eligible",
    "lapsed_soft",
    "lapsed_hard",
    "merchant_on_behalf",
    "scope=customer",
    "active_planning_intent",
    "curious_ask_due",
    "seasonal_perf_dip",
    "review_theme_emerged",
    "trial_followup",
    "chronic_refill_due",
    "category_seasonal",
)

FLUFF_PREAMBLES = (
    r"^i hope you(?:'re| are) doing well[\s.,!-]*",
    r"^hope this message finds you well[\s.,!-]*",
    r"^i am reaching out today to\s*",
    r"^i'm reaching out today to\s*",
    r"^greetings from [^.!?\n]+[.!?\s]*",
    r"^dear valued (?:customer|partner|merchant)[,.\s]*",
)

HINGLISH_MARKERS = {
    "haan", "han", "haanji", "nahi", "nhi", "kya", "kaise", "kaisa", "kab",
    "aap", "aapka", "aapki", "aapke", "apke", "apna", "apni", "mera", "meri",
    "mere", "mujhe", "hum", "hamara", "hamari", "kar", "karo", "karna",
    "chahiye", "chahte", "bhej", "bhejo", "bhejna", "batao", "bataiye",
    "abhi", "baad", "mein", "me", "hai", "hain", "ho", "tha", "the", "nahin",
    "bilkul", "theek", "thik", "chalega", "accha", "acha", "badhiya",
    "shukriya", "dhanyavad", "dhanyawaad", "samajh", "mat", "band", "judna",
    "judrna", "lagta", "zaroor", "jaldi", "kal", "aaj", "subah", "shaam",
    "kitna", "kitne", "kyun", "kyu", "ya", "aur", "lekin", "par", "se", "pe",
    "ko", "ka", "ki", "ke", "bhi", "woh", "yeh", "ye", "bhai", "ji",
}

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
NORMALIZE_RE = re.compile(r"[^a-z0-9\u0900-\u097F]+")
NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")

TABOO_REPLACEMENTS = {
    "guaranteed": "expected",
    "guaranteed glow": "noticeable glow",
    "guaranteed weight loss": "steady weight-loss progress",
    "guaranteed packed house": "stronger table occupancy",
    "100% safe": "clinic-guided",
    "completely cure": "effectively manage",
    "miracle cure": "evidence-backed option",
    "miracle": "strong",
    "best in city": "top-rated locally",
    "best food in city": "popular locally",
    "shred in 7 days": "consistent 8-week plan",
    "instant transformation": "visible refresh",
    "permanent results": "long-lasting hold",
    "viral guarantee": "stronger reach",
}

HYPE_REPLACEMENTS = {
    "AMAZING": "strong",
    "HUGE": "big",
    "LIMITED TIME": "time-sensitive",
    "URGENT!!!": "Action needed:",
    "ACT NOW": "Reply YES to start",
}

COMMON_CONVERSATIONAL_NUMS = {
    "1", "2", "3", "4", "5", "6", "7", "10", "12", "15", "20", "24", "30", "48", "60", "90", "100"
}


def normalize_text(text: str) -> str:
    return NORMALIZE_RE.sub(" ", (text or "").lower()).strip()


def similarity(a: str, b: str) -> float:
    na, nb = normalize_text(a), normalize_text(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    return SequenceMatcher(None, na, nb).ratio()


def detect_message_language(text: str) -> str:
    if not text:
        return "en"
    if DEVANAGARI_RE.search(text):
        return "hi"
    tokens = set(normalize_text(text).split())
    hits = tokens & HINGLISH_MARKERS
    if len(hits) >= 2 or (len(hits) == 1 and len(tokens) <= 4):
        return "hi-en"
    return "en"


def resolve_language_mode(
    merchant: Dict[str, Any],
    customer: Optional[Dict[str, Any]] = None,
    latest_incoming: Optional[str] = None,
) -> str:
    if latest_incoming:
        turn_lang = detect_message_language(latest_incoming)
        if turn_lang in {"hi", "hi-en"}:
            return turn_lang

    if customer:
        pref = str(customer.get("identity", {}).get("language_pref", "")).lower()
        if pref in {"hi", "hindi"}:
            return "hi"
        if "hi" in pref:
            return "hi-en"
        if any(tag in pref for tag in ("te", "ta", "kn", "ml", "mr", "bn", "en")):
            return "en"

    langs = [str(item).lower() for item in merchant.get("identity", {}).get("languages", [])]
    return "hi-en" if "hi" in langs else "en"


def tighten_copy(body: str) -> str:
    """Keep messages crisp: drop fluff intros, shouty caps, and extra punctuation."""
    text = (body or "").strip()
    for pattern in FLUFF_PREAMBLES:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE).strip()

    for bad, good in HYPE_REPLACEMENTS.items():
        text = re.sub(re.escape(bad), good, text, flags=re.IGNORECASE)

    text = re.sub(r"[!]{2,}", ".", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def scrub_internal_jargon(body: str) -> Tuple[str, List[str]]:
    issues: List[str] = []
    out = body
    for token in INTERNAL_JARGON_TOKENS:
        if token.lower() in out.lower():
            issues.append(f"removed_jargon:{token}")
            out = re.sub(re.escape(token), "", out, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", out).strip(), issues


def check_taboos(body: str, category: Dict[str, Any]) -> List[str]:
    voice = category.get("voice", {}) if category else {}
    taboos = list(voice.get("vocab_taboo", [])) + list(voice.get("taboos", []))
    lowered = body.lower()
    hits = []
    for raw in taboos:
        phrase = raw.split("(")[0].strip().lower()
        if phrase and phrase in lowered:
            hits.append(phrase)
    return hits


def sanitize_taboos(body: str, category: Dict[str, Any]) -> Tuple[str, List[str]]:
    hits = check_taboos(body, category)
    out = body
    for term in hits:
        out = re.sub(re.escape(term), TABOO_REPLACEMENTS.get(term, "reliable"), out, flags=re.IGNORECASE)
    return out, hits


def extract_grounded_numbers(contexts: Dict[str, Any]) -> set[str]:
    blob = json.dumps(contexts, ensure_ascii=False)
    nums = set(COMMON_CONVERSATIONAL_NUMS)
    for match in NUMBER_RE.findall(blob):
        clean = match.replace(",", "")
        nums.add(clean)
        if "." in match:
            try:
                val = float(match)
                if 0 < abs(val) < 1:
                    nums.add(str(round(abs(val) * 100)))
                    nums.add(f"{abs(val) * 100:.1f}")
            except ValueError:
                pass
    return nums


def validate_composed_message(
    result: Dict[str, Any],
    category: Dict[str, Any],
    merchant: Dict[str, Any],
    trigger: Dict[str, Any],
    customer: Optional[Dict[str, Any]] = None,
    previous_bodies: Optional[List[str]] = None,
) -> Tuple[Dict[str, Any], List[str]]:
    warnings: List[str] = []

    body = tighten_copy(str(result.get("body", "")))
    body, jargon_issues = scrub_internal_jargon(body)
    warnings.extend(jargon_issues)

    body, taboo_hits = sanitize_taboos(body, category)
    if taboo_hits:
        warnings.append(f"sanitized_taboos:{','.join(taboo_hits)}")

    cta = str(result.get("cta", "open_ended")).strip().lower()
    if cta not in {"binary", "open_ended", "slot_choice", "none"}:
        cta = "open_ended"

    if previous_bodies and any(similarity(body, prev) >= 0.90 for prev in previous_bodies):
        warnings.append("near_duplicate_detected")

    grounded = extract_grounded_numbers(
        {"category": category, "merchant": merchant, "trigger": trigger, "customer": customer}
    )
    for num in NUMBER_RE.findall(body):
        clean_num = num.replace(",", "")
        if clean_num not in grounded and not clean_num.startswith("202"):
            warnings.append(f"unverified_number:{num}")

    send_as = "merchant_on_behalf" if customer and trigger.get("scope") == "customer" else "vera"
    cleaned = {
        **result,
        "body": body,
        "cta": cta,
        "send_as": send_as,
        "suppression_key": str(result.get("suppression_key") or trigger.get("suppression_key") or ""),
        "rationale": str(result.get("rationale") or "").strip(),
    }
    return cleaned, warnings


def is_repetitive(candidate: str, history_bot_messages: List[str], threshold: float = 0.88) -> bool:
    return any(similarity(candidate, prev) >= threshold for prev in history_bot_messages)
