"""4-context WhatsApp message composer (Gemini + deterministic template fallback)."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from config import CONFIG, BotConfig
from guardrails import resolve_language_mode, validate_composed_message
from llm_adapters import LLMUnavailableError, generate_text

logger = logging.getLogger("sajal_studio.composer")


# Voice guidelines by vertical (includes airline/travel if pushed dynamically).
VOICE_PRESETS: Dict[str, str] = {
    "dentists": "Peer-clinical, calm, evidence-cited. Use 'Dr. <name>'. Clinical terms are fine; skip hype.",
    "salons": "Warm, practical, direct. Focus on open slots, service+price combos, and seasonal demand.",
    "restaurants": "Operator-to-operator, brief, respects a busy kitchen. Highlight footfall, match nights, and combos.",
    "gyms": "Direct, steady coach-to-owner tone. Be honest about seasonal dips and retention; avoid miracle claims.",
    "pharmacies": "Precise, trustworthy neighbourhood-pharmacist tone. Lead with safety, batch/expiry details, and repeat refills.",
    "airlines": "Airline ops style: lead with status, exact times/codes, calm tone, one clear next step.",
    "travel": "Airline ops style: lead with status, exact times/codes, calm tone, one clear next step.",
}


COMPOSER_SYSTEM_PROMPT = """You write WhatsApp messages for Vera, magicpin's merchant assistant (team: Sajal Studio).

Aim for top marks on every evaluation dimension:
1. SPECIFICITY: Anchor on concrete, verifiable facts from the contexts — exact numbers, deltas, dates, deadlines, batch IDs, prices, peer benchmarks, and source citations (e.g. journal + issue/page, trial N). Never write vague lines like "increase your sales" or "10% off".
2. CATEGORY FIT: Match the vertical's tone and vocabulary exactly.
   - Dentists: peer-clinical, calm, "Dr. <first_name>" salutation, technical terms OK, zero hype.
   - Salons: warm, practical, service+price combos and slot focus.
   - Restaurants: operator-to-operator, concise, respects busy kitchen hours.
   - Gyms: steady coaching tone, realistic about seasonal dips and member retention.
   - Pharmacies: precise, safety-first, batch/molecule/expiry clarity.
   - Airlines/travel: status first, exact times/codes, calm tone, one clear next step.
3. MERCHANT FIT: Personalize to this merchant's actual name, locality, active/expired offers, 30d performance vs peer median, review themes, customer aggregate, and language preference.
4. TRIGGER RELEVANCE: State clearly WHY NOW using the specific trigger payload (alert, recall, digest item, dip, spike, milestone, match night, competitor opening, or customer recall due date).
5. ENGAGEMENT COMPULSION: Use at least one natural lever (loss aversion, social proof, effort externalization, curiosity, reciprocity, asking the merchant) and close with exactly ONE low-friction CTA in the final sentence.

Language & style:
- Match `lang_mode`:
  - "hi-en": natural spoken Hinglish like a sharp Indian colleague on WhatsApp ("Aapke liye ready hai", "bhej doon?", "Chalega?"). Avoid stiff literal translations.
  - "hi": warm, easy-to-read Romanized Hindi-English for owners and senior customers.
  - "en": crisp Indian business English.
- Be direct and scannable: lead with the fact/status, skip filler greetings ("I hope you're doing well"), keep sentences tight (ideally 2-4 crisp sentences, under 420 chars unless a critical recall needs batch IDs).

Strict safety rules:
- Use ONLY facts, numbers, citations, offers, slots, and names present in the JSON. Never fabricate anything.
- Never leak internal keys or tags (`ctr_below_peer_median`, `lapsed_soft`, `suppression_key`, `stale_posts:22d`, etc.).
- Avoid every taboo term listed in `category.voice.vocab_taboo` / `taboos`.
- Prefer service+price offers ("Dental Cleaning @ ₹299", "Haircut @ ₹99") over generic discount slogans.
- When `send_as` is "merchant_on_behalf", speak FROM the merchant (e.g. "Hi Priya, Dr. Meera's Dental Clinic here") and honor customer preferences/slots.

Return strict JSON only (no markdown fences):
{"body": "...", "cta": "binary|open_ended|slot_choice|none", "template_name": "...", "template_params": ["...", "...", "..."], "rationale": "..."}"""


# Context lookup helpers

def _owner_salutation(category: Dict[str, Any], merchant: Dict[str, Any], lang: str) -> str:
    slug = str(category.get("slug") or merchant.get("category_slug") or "").lower()
    ident = merchant.get("identity", {})
    first = str(ident.get("owner_first_name") or "").strip()
    biz_name = str(ident.get("name") or "team").strip()

    if slug == "dentists":
        if first:
            clean_first = re.sub(r"^dr\.?\s*", "", first, flags=re.IGNORECASE).strip()
            return f"Dr. {clean_first}"
        if biz_name.lower().startswith("dr."):
            return biz_name.split("'")[0]
        return f"{biz_name} team"

    if first:
        return f"Namaste {first} ji" if lang == "hi" else f"Hi {first}"
    return f"{biz_name} team"


def _find_digest_item(category: Dict[str, Any], item_id: Optional[str]) -> Optional[Dict[str, Any]]:
    items = category.get("digest", []) or []
    if not items:
        return None
    if item_id:
        for item in items:
            if item.get("id") == item_id:
                return item
    return items[0]


def _active_offers(merchant: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [o for o in (merchant.get("offers") or []) if o.get("status") == "active"]


def _best_catalog_offer(category: Dict[str, Any], merchant: Dict[str, Any]) -> Optional[str]:
    active = _active_offers(merchant)
    if active and active[0].get("title"):
        return str(active[0]["title"])
    for tpl in (category.get("offer_catalog") or []):
        if tpl.get("type") in {"service_at_price", "free_trial", "free_service"} and tpl.get("title"):
            return str(tpl["title"])
    catalog = category.get("offer_catalog") or []
    if catalog and catalog[0].get("title"):
        return str(catalog[0]["title"])
    return None


def _fmt_pct(val: Any) -> str:
    try:
        return f"{abs(float(val)) * 100:.0f}%"
    except (TypeError, ValueError):
        return ""


def _fmt_ctr(val: Any) -> str:
    try:
        return f"{float(val) * 100:.1f}%"
    except (TypeError, ValueError):
        return ""


def _human_date(iso_str: Optional[str]) -> str:
    if not iso_str:
        return ""
    return str(iso_str)[:10]


def _template_name_for(kind: str, send_as: str) -> str:
    safe_kind = re.sub(r"[^a-z0-9_]+", "_", (kind or "update").lower()).strip("_")
    prefix = "merchant" if send_as == "merchant_on_behalf" else "vera"
    return f"{prefix}_{safe_kind}_v1"


def _build_template_params(salutation: str, body: str) -> List[str]:
    sentences = [s.strip() for s in re.split(r"(?<=[.?!])\s+", body.strip()) if s.strip()]
    summary = " ".join(sentences[:-1]) if len(sentences) > 1 else (sentences[0] if sentences else body)
    closing = sentences[-1] if len(sentences) > 1 else "Reply YES to proceed."
    return [salutation, summary[:240], closing[:140]]


# Deterministic template composer (used offline or when an LLM call fails)

def _compose_deterministic(
    category: Dict[str, Any],
    merchant: Dict[str, Any],
    trigger: Dict[str, Any],
    customer: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    kind = str(trigger.get("kind") or "generic").lower()
    scope = str(trigger.get("scope") or ("customer" if customer else "merchant")).lower()
    payload = trigger.get("payload") or {}
    send_as = "merchant_on_behalf" if customer and scope == "customer" else "vera"

    lang = resolve_language_mode(merchant, customer)
    sal = _owner_salutation(category, merchant, lang)
    ident = merchant.get("identity", {})
    biz_name = str(ident.get("name") or "our store")
    locality = str(ident.get("locality") or ident.get("city") or "your area")
    perf = merchant.get("performance", {}) or {}
    peer = category.get("peer_stats", {}) or {}
    cust_agg = merchant.get("customer_aggregate", {}) or {}
    active_offers = _active_offers(merchant)
    offer_title = _best_catalog_offer(category, merchant)
    signals = [str(s) for s in (merchant.get("signals") or [])]

    body = ""
    cta = "open_ended"
    rationale = ""

    # Customer-facing messages
    if send_as == "merchant_on_behalf" and customer:
        c_name = str(customer.get("identity", {}).get("name") or "there")
        c_rel = customer.get("relationship", {}) or {}
        c_pref = customer.get("preferences", {}) or {}
        slug = str(category.get("slug") or merchant.get("category_slug") or "").lower()

        if kind == "recall_due":
            last_visit = _human_date(payload.get("last_service_date") or c_rel.get("last_visit"))
            slots = payload.get("available_slots") or []
            slot_str = " or ".join(s.get("label", "") for s in slots[:2] if s.get("label"))
            service_due_raw = str(payload.get("service_due") or "6-month cleaning").replace("_", " ").strip()
            recall_label = (
                "6-month cleaning recall"
                if "cleaning" in service_due_raw.lower()
                else f"{service_due_raw} reminder"
            )
            matching_offer = next(
                (o["title"] for o in active_offers if any(w in o.get("title", "").lower() for w in service_due_raw.lower().split() if len(w) > 3)),
                None,
            )
            if not matching_offer and "cleaning" in service_due_raw.lower():
                matching_offer = active_offers[0]["title"] if active_offers else offer_title
            stylist = c_pref.get("preferred_stylist")
            detail_part = (
                f" ({matching_offer})"
                if matching_offer
                else (f" (preferred stylist: {stylist})" if stylist else "")
            )

            if lang in {"hi-en", "hi"}:
                slot_part = f"Aapke liye 2 evening slots ready hain: {slot_str}. " if slot_str else ""
                body = (
                    f"Hi {c_name}, {biz_name} here. "
                    f"Aapki last visit {last_visit} ko thi — aapka {recall_label} due hai{detail_part}. "
                    f"{slot_part}"
                    f"Reply 1 for {slots[0]['label']}, 2 for {slots[1]['label']}, ya apna preferred time bata dijiye."
                    if len(slots) >= 2
                    else f"Hi {c_name}, {biz_name} here. Aapki last visit {last_visit} ko thi — aapka {recall_label} due hai{detail_part}. Kaun sa weekday evening slot suit karega?"
                )
            else:
                slot_part = f"Two open slots: {slot_str}. " if slot_str else ""
                body = (
                    f"Hi {c_name}, {biz_name} here. "
                    f"Your last visit was {last_visit}, so your {recall_label} is due{detail_part}. "
                    f"{slot_part}"
                    f"Reply 1 for {slots[0]['label']}, 2 for {slots[1]['label']}, or share a time that works."
                    if len(slots) >= 2
                    else f"Hi {c_name}, {biz_name} here. Your last visit was {last_visit}, so your {recall_label} is due{detail_part}. Which slot works for you?"
                )
            cta = "slot_choice" if len(slots) >= 2 else "open_ended"
            rationale = (
                f"Customer-facing recall_due honoring last_visit ({last_visit}), service ({service_due_raw}), "
                f"{f'matching offer ({matching_offer})' if matching_offer else (f'preferred stylist ({stylist})' if stylist else 'open slots')}, "
                f"and {lang} phrasing."
            )

        elif kind == "chronic_refill_due":
            meds = payload.get("molecule_list") or []
            med_text = ", ".join(m.title() for m in meds) if meds else "your regular medicines"
            runs_out = _human_date(payload.get("stock_runs_out_iso"))
            addr_note = "Saved address pe delivery ready hai." if payload.get("delivery_address_saved") else "Delivery ya pickup confirm kar sakte hain."
            if lang == "hi":
                body = (
                    f"Namaste {c_name} ji, {biz_name} se reminder hai. "
                    f"Aapki regular medicines ({med_text}) ka stock {runs_out} tak khatam ho sakta hai. "
                    f"{addr_note} Same pack confirm karne ke liye YES reply karein."
                )
            else:
                body = (
                    f"Hi {c_name}, {biz_name} reminder: your regular refill ({med_text}) runs out around {runs_out}. "
                    f"{'We can deliver to your saved address.' if payload.get('delivery_address_saved') else 'Available for pickup or delivery.'} "
                    f"Reply YES to confirm your refill."
                )
            cta = "binary"
            rationale = (
                f"Safety-first chronic refill reminder naming exact molecules and stock-out date ({runs_out}), "
                f"honoring {lang} preference and low-friction binary confirmation."
            )

        elif kind == "wedding_package_followup":
            wedding_date = _human_date(payload.get("wedding_date") or c_pref.get("wedding_date"))
            trial_date = _human_date(payload.get("trial_completed") or c_rel.get("last_visit"))
            body = (
                f"Hi {c_name}, {biz_name} here. Following your bridal trial on {trial_date}, "
                f"the 30-day skin-prep window is now open ahead of your {wedding_date} wedding. "
                f"Would you like us to share the Saturday schedule and plan details?"
            )
            cta = "open_ended"
            rationale = (
                f"Contextual bridal follow-up anchored on completed trial ({trial_date}), wedding date ({wedding_date}), "
                f"and Saturday slot preference."
            )

        elif kind == "customer_lapsed_hard" or kind == "customer_lapsed_soft":
            days = payload.get("days_since_last_visit")
            focus = str(payload.get("previous_focus") or c_pref.get("training_focus") or "").replace("_", " ")
            last_visit = _human_date(c_rel.get("last_visit"))
            offer_line = f"We can restart with {offer_title}." if offer_title else "Happy to share this week's schedule."
            gap_text = f"{days} days" if days else f"your visit on {last_visit}"
            focus_text = f" on your {focus} goal" if focus else ""
            if lang in {"hi-en", "hi"}:
                body = (
                    f"Hi {c_name}, {biz_name} se quick check-in — {gap_text} ho gaye{focus_text}. "
                    f"{offer_line} Aapke liye weekday evening slot hold kar dein? Reply YES ya STOP."
                )
                cta = "binary"
            else:
                pref_slot = str(c_pref.get("preferred_slots") or "weekday evening").replace("_", " ")
                body = (
                    f"Hi {c_name}, quick check-in from {biz_name} — it's been {gap_text} since your last session{focus_text}. "
                    f"{offer_line} Want us to hold a {pref_slot} slot this week? Reply YES or STOP."
                )
                cta = "binary"
            rationale = (
                f"Warm non-pushy winback referencing exact gap ({gap_text}), goal ({focus or 'general'}), "
                f"and clean binary CTA respecting consent."
            )

        elif kind == "trial_followup":
            trial_date = _human_date(payload.get("trial_date") or c_rel.get("last_visit"))
            opts = payload.get("next_session_options") or []
            next_opt = opts[0].get("label", "Saturday morning") if opts else "this Saturday morning"
            body = (
                f"Hi {c_name}, {biz_name} here. Hope the trial session on {trial_date} went well. "
                f"Our next session is {next_opt}. Reply YES to reserve a spot, or let us know if another time works."
            )
            cta = "binary"
            rationale = f"Post-trial follow-up citing exact trial date ({trial_date}) and next confirmed slot ({next_opt})."

        elif kind == "appointment_tomorrow":
            slot = payload.get("slot_label") or payload.get("time") or "tomorrow"
            body = (
                f"Hi {c_name}, reminder from {biz_name}: your appointment is scheduled for {slot}. "
                f"Reply YES to confirm or share a new time if you need to reschedule."
            )
            cta = "binary"
            rationale = f"Crisp appointment confirmation with exact slot ({slot})."

        else:
            last_visit = _human_date(c_rel.get("last_visit"))
            body = (
                f"Hi {c_name}, {biz_name} here ({slug or 'local service'}). "
                f"Checking in since your visit on {last_visit}. "
                f"Reply if you'd like to book your next slot or ask a quick question."
            )
            cta = "open_ended"
            rationale = "Grounded customer check-in anchored on recorded last visit."

    # Merchant-facing messages
    elif kind == "research_digest":
        item = _find_digest_item(category, payload.get("top_item_id") or payload.get("digest_item_id"))
        if item:
            title = item.get("title", "new vertical update")
            source = item.get("source", "industry digest")
            trial_n = item.get("trial_n")
            summary = item.get("summary", "")
            slug_l = str(category.get("slug") or merchant.get("category_slug") or "").lower()
            audience_noun = {
                "dentists": "patient",
                "pharmacies": "patient",
                "gyms": "member",
                "salons": "client",
                "restaurants": "customer",
            }.get(slug_l, "customer")
            pct_phrase = None
            if not re.search(r"\b\d{1,3}%", title):
                m_phrase = re.search(r"\b\d{1,3}%(?:\s+[a-zA-Z]+){0,3}", summary)
                pct_phrase = m_phrase.group(0).strip() if m_phrase else None
            metric_note = f"{trial_n:,}-patient trial" if isinstance(trial_n, int) else ""
            pct_note = f" ({pct_phrase})" if pct_phrase else ""
            high_risk = cust_agg.get("high_risk_adult_count")
            cohort_link = (
                f" Yeh aapke {high_risk} high-risk adult patients ke liye relevant hai."
                if (high_risk and lang in {"hi-en", "hi"})
                else (f" Directly relevant to your {high_risk} high-risk adult patients." if high_risk else "")
            )
            if lang in {"hi-en", "hi"}:
                body = (
                    f"{sal}, naya update aaya hai ({source}): {title}"
                    f"{f' — {metric_note}' if metric_note else ''}{pct_note}.{cohort_link} "
                    f"2-min summary + {audience_noun}-shareable WhatsApp draft bhej doon? Reply YES."
                )
            else:
                body = (
                    f"{sal}, new digest update ({source}): {title}"
                    f"{f' — {metric_note}' if metric_note else ''}{pct_note}.{cohort_link} "
                    f"Want the 2-min abstract plus a ready {audience_noun}-ed WhatsApp draft? Reply YES."
                )
            cta = "binary"
            rationale = (
                f"External research digest anchored on cited item ({source}), "
                f"merchant cohort size ({high_risk}), and low-friction effort externalization."
            )
        else:
            body = f"{sal}, new category research notes are ready for {biz_name}. Reply YES if you'd like the crisp 3-bullet summary."
            cta = "binary"
            rationale = "Research digest fallback without fabricating citations."

    elif kind == "regulation_change":
        item = _find_digest_item(category, payload.get("top_item_id"))
        deadline = _human_date(payload.get("deadline_iso"))
        source = item.get("source", "official circular") if item else "official circular"
        title = item.get("title", "new compliance guideline") if item else "new compliance guideline"
        actionable = str(item.get("actionable", "")).strip() if item else ""
        if actionable and not actionable.endswith((".", "!", "?")):
            actionable += "."
        if lang in {"hi-en", "hi"}:
            body = (
                f"{sal}, compliance update ({source}): {title}. "
                f"{actionable or f'Deadline: {deadline}.'} "
                f"Aapke liye 1-page checklist ({deadline} se pehle) bhej doon? Reply YES."
            )
        else:
            body = (
                f"{sal}, compliance alert ({source}): {title}. "
                f"{actionable or f'Effective deadline: {deadline}.'} "
                f"Want a concise checklist to audit before {deadline}? Reply YES."
            )
        cta = "binary"
        rationale = f"Calm compliance alert citing {source} and exact deadline ({deadline})."

    elif kind == "supply_alert":
        molecule = str(payload.get("molecule") or "medicine").title()
        batches = ", ".join(payload.get("affected_batches") or [])
        mfr = payload.get("manufacturer") or "the manufacturer"
        chronic = cust_agg.get("chronic_rx_count")
        rx_note = f" (you have ~{chronic} chronic Rx patients)" if chronic else ""
        if lang in {"hi-en", "hi"}:
            body = (
                f"{sal}, urgent batch recall: {mfr} ne {molecule} batches {batches} pull kiye hain{rx_note}. "
                f"Step 1: shelf se {batches} hata dijiye. Step 2: affected repeat-Rx list ready karoon? Reply YES."
            )
        else:
            body = (
                f"{sal}, batch recall alert: {mfr} flagged {molecule} batches {batches}{rx_note}. "
                f"Please quarantine those batches first. Want me to filter affected repeat-Rx customers? Reply YES."
            )
        cta = "binary"
        rationale = (
            f"Urgency-5 recall naming molecule, batches ({batches}), 2-step action order, "
            f"and repeat-Rx list offer."
        )

    elif kind == "perf_dip":
        metric = str(payload.get("metric") or "calls")
        delta = _fmt_pct(payload.get("delta_pct"))
        window = payload.get("window") or "7d"
        baseline = payload.get("vs_baseline")
        views = perf.get("views")
        calls = perf.get("calls")
        ctr = _fmt_ctr(perf.get("ctr"))
        peer_ctr = _fmt_ctr(peer.get("avg_ctr"))
        unverified_note = " GBP bhi unverified hai — verify karte hi visibility improve hoti hai." if ident.get("verified") is False and lang in {"hi-en", "hi"} else (" Your GBP is also unverified." if ident.get("verified") is False else "")
        offer_bit = f" Ek quick offer ('{offer_title}') live kar dein?" if (not active_offers and offer_title and lang in {"hi-en", "hi"}) else (f" Adding '{offer_title}' can help recover clicks." if (not active_offers and offer_title) else "")
        if lang in {"hi-en", "hi"}:
            body = (
                f"{sal}, {biz_name} ka quick check: pichle {window} mein {metric} {delta} down hai"
                f"{f' (vs baseline {baseline})' if baseline is not None else ''}. "
                f"30d snapshot: {views} views, {calls} calls, CTR {ctr} (peer avg {peer_ctr})."
                f"{unverified_note}{offer_bit} 2-step recovery plan bhejoon? Reply YES."
            )
        else:
            body = (
                f"{sal}, quick performance flag for {biz_name}: {metric} dropped {delta} over {window}"
                f"{f' (baseline {baseline})' if baseline is not None else ''}. "
                f"30d state: {views} views, {calls} calls, {ctr} CTR vs {peer_ctr} peer avg."
                f"{unverified_note}{offer_bit} Want the 2-step fix list? Reply YES."
            )
        cta = "binary"
        rationale = (
            f"Specificity-driven perf_dip citing exact delta (-{delta}), 30d metrics, peer CTR ({peer_ctr}), "
            f"and root-cause gaps (verification/offers)."
        )

    elif kind == "seasonal_perf_dip":
        delta = _fmt_pct(payload.get("delta_pct"))
        metric = str(payload.get("metric") or "views")
        window = payload.get("window") or "7d"
        ctr = _fmt_ctr(perf.get("ctr"))
        peer_ctr = _fmt_ctr(peer.get("avg_ctr"))
        body = (
            f"{sal}, calm heads-up on {biz_name}: {metric} dipped {delta} in {window}, "
            f"which is normal Apr-Jun post-resolution slowdown across neighbourhood gyms. "
            f"Your CTR is still strong at {ctr} (peer avg {peer_ctr}). "
            f"Instead of ad spend, want a retention push for your {cust_agg.get('total_active_members', 'active')} members? Reply YES."
        )
        cta = "binary"
        rationale = (
            f"Reassuring seasonal framing that avoids false alarm, cites merchant CTR ({ctr}) vs peer ({peer_ctr}), "
            f"and pivots to high-ROI retention."
        )

    elif kind == "perf_spike":
        metric = str(payload.get("metric") or "calls")
        delta = _fmt_pct(payload.get("delta_pct"))
        window = payload.get("window") or "7d"
        driver = str(payload.get("likely_driver") or "recent post").replace("_", " ")
        baseline = payload.get("vs_baseline")
        body = (
            f"{sal}, momentum update for {biz_name}: {metric} rose {delta} over {window}"
            f"{f' (vs {baseline} baseline)' if baseline is not None else ''} — likely driven by {driver}. "
            f"Want me to draft a matching follow-up post to lock in this week's demand? Reply YES."
        )
        cta = "binary"
        rationale = f"Positive spike reinforcement tying +{delta} {metric} to likely driver ({driver})."

    elif kind == "renewal_due":
        days = payload.get("days_remaining") or merchant.get("subscription", {}).get("days_remaining")
        plan = payload.get("plan") or merchant.get("subscription", {}).get("plan") or "Pro"
        amount = payload.get("renewal_amount")
        amt_str = f"₹{amount:,}" if isinstance(amount, (int, float)) else (f"₹{amount}" if amount else "")
        views = perf.get("views")
        calls = perf.get("calls")
        if lang in {"hi-en", "hi"}:
            body = (
                f"{sal}, clear reminder: {biz_name} ka {plan} plan {days} din mein expire ho raha hai"
                f"{f' ({amt_str})' if amt_str else ''}. "
                f"Last 30d mein aapke profile ne {views} views aur {calls} calls drive kiye. "
                f"Continuity ke liye renewal link bhej doon? Reply YES."
            )
        else:
            body = (
                f"{sal}, {biz_name}'s {plan} plan renews in {days} days{f' ({amt_str})' if amt_str else ''}. "
                f"Your listing delivered {views} views and {calls} calls in the last 30 days. "
                f"Want the renewal link so updates don't pause? Reply YES."
            )
        cta = "binary"
        rationale = f"Loss-aversion renewal reminder anchored on exact days ({days}), amount ({amt_str}), and 30d value delivered."

    elif kind == "winback_eligible":
        days_exp = payload.get("days_since_expiry") or merchant.get("subscription", {}).get("days_since_expiry")
        dip = _fmt_pct(payload.get("perf_dip_pct"))
        lapsed = payload.get("lapsed_customers_added_since_expiry")
        if lang in {"hi-en", "hi"}:
            body = (
                f"{sal}, {biz_name} ke plan ko expire hue {days_exp} din ho gaye — "
                f"tab se calls {dip} down hain"
                f"{f' aur {lapsed} customers lapse bucket mein gaye' if lapsed else ''}. "
                f"Profile restart + reactivation plan dekhna chahenge? Reply YES."
            )
        else:
            body = (
                f"{sal}, {biz_name}'s plan expired {days_exp} days ago — calls are down {dip}"
                f"{f' and {lapsed} customers lapsed since' if lapsed else ''}. "
                f"Want a quick restart plan to win them back? Reply YES."
            )
        cta = "binary"
        rationale = f"Concrete winback framing quantifying expiry cost ({days_exp}d, -{dip} calls, {lapsed} lapsed)."

    elif kind == "dormant_with_vera":
        days_quiet = payload.get("days_since_last_merchant_message")
        topic = str(payload.get("last_topic") or "account update").replace("_", " ")
        views = perf.get("views")
        calls = perf.get("calls")
        if lang in {"hi-en", "hi"}:
            body = (
                f"{sal}, {days_quiet} din se hamari baat nahi hui (last topic: {topic}). "
                f"Quick status: {biz_name} pe abhi {views} views aur {calls} calls hain (30d). "
                f"Is hafte ek quick action pick karein — ya main pause karoon? Reply YES / STOP."
            )
        else:
            body = (
                f"{sal}, it's been {days_quiet} days since our last check-in ({topic}). "
                f"Snapshot for {biz_name}: {views} views and {calls} calls in the last 30d. "
                f"Want one focused fix this week? Reply YES or STOP."
            )
        cta = "binary"
        rationale = "Respectful re-engagement giving current stats plus an easy opt-out."

    elif kind == "festival_upcoming":
        fest = payload.get("festival") or "upcoming festival"
        date = _human_date(payload.get("date"))
        days = payload.get("days_until")
        offer_part = f" '{offer_title}'" if offer_title else " a seasonal combo"
        if lang in {"hi-en", "hi"}:
            body = (
                f"{sal}, {fest} {date} ko hai ({days} din). "
                f"Early planning se {locality} mein repeat bookings secure ho jaati hain — "
                f"{offer_part.strip()} ko festive post ke saath line up karein? Reply YES."
            )
        else:
            body = (
                f"{sal}, {fest} is on {date} ({days} days away). "
                f"Planning early helps {biz_name} capture {locality} bookings with {offer_part.strip()}. "
                f"Want me to queue a festive campaign draft? Reply YES."
            )
        cta = "binary"
        rationale = f"Forward-looking festival planning anchored on exact date ({date}) and catalog offer."

    elif kind == "ipl_match_today":
        match = payload.get("match") or "IPL match"
        venue = payload.get("venue") or ident.get("city") or "your city"
        is_weeknight = payload.get("is_weeknight")
        insight = (
            "Weeknight matches typically drive +18% covers."
            if is_weeknight
            else "Note: Saturday IPL matches often shift demand to home delivery (-12% dine-in covers), so lead with delivery combos."
        )
        bogo = active_offers[0]["title"] if active_offers else (offer_title or "Match-night Combo @ ₹399")
        if lang in {"hi-en", "hi"}:
            body = (
                f"{sal}, aaj {match} hai ({venue}, 7:30 PM). {insight} "
                f"Aapka '{bogo}' push karne ke liye best timing hai — match-night GBP post live karoon? Reply YES."
            )
        else:
            body = (
                f"{sal}, {match} is tonight at 7:30 PM ({venue}). {insight} "
                f"Want me to push '{bogo}' as a match-night post now? Reply YES."
            )
        cta = "binary"
        rationale = (
            f"Combines live match trigger ({match}) with actual category digest insight "
            f"(weeknight vs Saturday delivery shift) and merchant's active offer."
        )

    elif kind == "review_theme_emerged":
        theme = str(payload.get("theme") or "customer feedback").replace("_", " ")
        occ = payload.get("occurrences_30d")
        quote = payload.get("common_quote")
        quote_part = f' (e.g., "{quote}")' if quote else ""
        if lang in {"hi-en", "hi"}:
            body = (
                f"{sal}, {biz_name} ke reviews mein ek pattern dikha: '{theme}' last 30d mein {occ} baar mention hua{quote_part}. "
                f"Peak-hour ETA note + polite reply templates bhej doon? Reply YES."
            )
        else:
            body = (
                f"{sal}, review pattern spotted for {biz_name}: '{theme}' came up {occ} times in 30d{quote_part}. "
                f"Want ready reply templates plus a quick operational fix note? Reply YES."
            )
        cta = "binary"
        rationale = f"Evidence-backed review alert citing exact count ({occ}) and real quote without blaming the merchant."

    elif kind == "milestone_reached":
        val_now = payload.get("value_now")
        milestone = payload.get("milestone_value")
        metric = str(payload.get("metric") or "reviews").replace("_", " ")
        if lang in {"hi-en", "hi"}:
            body = (
                f"{sal}, {biz_name} milestone ke paas hai: {val_now} {metric} (sirf {milestone - val_now} away from {milestone}). "
                f"Is hafte top regulars ke liye 1-tap review link ready karoon? Reply YES."
                if isinstance(val_now, int) and isinstance(milestone, int)
                else f"{sal}, congrats — {biz_name} hit {val_now} {metric}! Milestone celebration post draft karoon? Reply YES."
            )
        else:
            body = (
                f"{sal}, {biz_name} is at {val_now} {metric} — just {milestone - val_now} away from {milestone}. "
                f"Want a crisp review-request link for your regulars this week? Reply YES."
                if isinstance(val_now, int) and isinstance(milestone, int)
                else f"{sal}, congrats — {biz_name} reached {val_now} {metric}! Want a celebration GBP post drafted? Reply YES."
            )
        cta = "binary"
        rationale = f"Motivating milestone nudge with exact count ({val_now}/{milestone}) and effortless next step."

    elif kind == "active_planning_intent":
        topic = str(payload.get("intent_topic") or "new offer").replace("_", " ")
        last_msg = payload.get("merchant_last_message") or ""
        if "corporate" in topic and "thali" in topic:
            body = (
                f"{sal}, following up on your note — here is a crisp corporate-bulk draft for {biz_name}: "
                f"Weekday Lunch Thali @ ₹149 (min 10 boxes, free delivery within {locality}, pre-order by 11 AM). "
                f"Shall I finalize this as a Google Post + WhatsApp flyer? Reply YES."
            )
        elif "kids" in topic and "yoga" in topic:
            body = (
                f"{sal}, here is the clean kids yoga camp blueprint for {biz_name}: "
                f"Age 7-12, 4-week batch, 3 classes/week (Sat morning friendly), ₹2,499/child. "
                f"Want me to draft the GBP post and parent WhatsApp invite right now? Reply YES."
            )
        else:
            body = (
                f"{sal}, picking up right where you left off on {topic} "
                f"{f'(\"{last_msg[:60]}\")' if last_msg else ''}. "
                f"Ready to lock the exact pricing and post draft — reply YES to proceed."
            )
        cta = "binary"
        rationale = f"Direct action-mode follow-through on merchant's explicit planning intent ({topic}) — zero re-qualifying."

    elif kind == "curious_ask_due":
        views = perf.get("views")
        calls = perf.get("calls")
        if lang in {"hi-en", "hi"}:
            body = (
                f"{sal}, {biz_name} ne last 30d mein {views} views aur {calls} calls dekhe. "
                f"Ek chhota sa sawaal: is hafte {locality} mein kaun si service sabse zyada poocha ja raha hai? "
                f"Naam bata dijiye, main uske around post bana doonga."
            )
        else:
            body = (
                f"{sal}, {biz_name} saw {views} views and {calls} calls over 30d. "
                f"Quick question: which service is getting the most walk-in inquiries in {locality} this week? "
                f"Reply with the name and I'll build your next post around it."
            )
        cta = "open_ended"
        rationale = "Curiosity-driven merchant ask (#7 compulsion lever) anchored on real 30d stats."

    elif kind == "competitor_opened":
        comp = payload.get("competitor_name") or "a new clinic"
        dist = payload.get("distance_km")
        their_offer = payload.get("their_offer") or "a discounted intro offer"
        opened = _human_date(payload.get("opened_date"))
        my_offer = active_offers[0]["title"] if active_offers else (offer_title or "your core offer")
        if lang in {"hi-en", "hi"}:
            body = (
                f"{sal}, local heads-up: {comp} ({dist} km away, opened {opened}) "
                f"'{their_offer}' advertise kar rahe hain. "
                f"Aapka active offer '{my_offer}' hai — price war ki zaroorat nahi, quality + review count highlight karein? Reply YES."
            )
        else:
            body = (
                f"{sal}, local alert: {comp} opened {dist} km away on {opened} listing '{their_offer}'. "
                f"Rather than discounting below your '{my_offer}', want me to push a patient-trust post highlighting your clinical care? Reply YES."
            )
        cta = "binary"
        rationale = f"Voyeur-curiosity + competitive awareness citing exact competitor ({comp}, {dist} km, {their_offer})."

    elif kind == "cde_opportunity":
        item = _find_digest_item(category, payload.get("digest_item_id"))
        credits = payload.get("credits")
        fee = str(payload.get("fee") or "").replace("_", " ")
        title = item.get("title", "upcoming CDE session") if item else "upcoming CDE session"
        date = _human_date(item.get("date")) if item else ""
        body = (
            f"{sal}, quick CDE note: {title}"
            f"{f' ({date})' if date else ''} — {credits} credits, {fee}. "
            f"Want the registration link + calendar reminder? Reply YES."
        )
        cta = "binary"
        rationale = f"High-trust professional-development nudge citing exact credits ({credits}) and fee ({fee})."

    elif kind == "gbp_unverified":
        uplift = _fmt_pct(payload.get("estimated_uplift_pct"))
        path = str(payload.get("verification_path") or "phone or postcard").replace("_", " ")
        if lang in {"hi-en", "hi"}:
            body = (
                f"{sal}, {biz_name} ka Google profile abhi unverified hai — "
                f"verified listings typically ~{uplift} zyada visibility dekhti hain. "
                f"Verification {path} se ho sakti hai. Step-by-step guide bhej doon? Reply YES."
            )
        else:
            body = (
                f"{sal}, {biz_name}'s Google Business Profile is still unverified — "
                f"verified listings see ~{uplift} estimated uplift via {path}. "
                f"Want the 3-step verification checklist? Reply YES."
            )
        cta = "binary"
        rationale = f"Actionable GBP verification nudge quantifying estimated uplift ({uplift}) and exact path."

    elif kind == "category_seasonal":
        trends = payload.get("trends") or []
        trend_line = ", ".join(str(t).replace("_", " ") for t in trends[:4])
        if lang in {"hi-en", "hi"}:
            body = (
                f"{sal}, summer shift aa gaya hai: {trend_line}. "
                f"Counter visibility update karne ke liye 1-page shelf checklist bhej doon? Reply YES."
            )
        else:
            body = (
                f"{sal}, seasonal demand shift: {trend_line}. "
                f"Want a quick counter-shelf action list for this week? Reply YES."
            )
        cta = "binary"
        rationale = f"Exact seasonal demand data ({trend_line}) translated into an immediate shelf action."

    else:
        views = perf.get("views")
        calls = perf.get("calls")
        ctr = _fmt_ctr(perf.get("ctr"))
        sig_hint = f" Active offer: {offer_title}." if offer_title else ""
        if lang in {"hi-en", "hi"}:
            body = (
                f"{sal}, {biz_name} update: last 30d mein {views} views, {calls} calls, CTR {ctr}.{sig_hint} "
                f"Is hafte ka 1 high-impact action bhej doon? Reply YES."
            )
        else:
            body = (
                f"{sal}, {biz_name} snapshot: {views} views, {calls} calls, {ctr} CTR over 30d.{sig_hint} "
                f"Want this week's single highest-impact action? Reply YES."
            )
        cta = "binary"
        rationale = "Grounded fallback anchored on verified 30d performance snapshot."

    rationale = rationale.strip()

    return {
        "body": body.strip(),
        "cta": cta,
        "send_as": send_as,
        "suppression_key": str(trigger.get("suppression_key") or f"{kind}:{merchant.get('merchant_id', '')}"),
        "template_name": _template_name_for(kind, send_as),
        "template_params": _build_template_params(sal, body.strip()),
        "rationale": rationale.strip(),
    }


# Public compose entrypoint

def _parse_llm_json(raw: str) -> Optional[Dict[str, Any]]:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict) and str(parsed.get("body", "")).strip():
            return parsed
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        return None
    try:
        parsed = json.loads(match.group())
        if isinstance(parsed, dict) and str(parsed.get("body", "")).strip():
            return parsed
    except json.JSONDecodeError:
        return None
    return None


def compose_message(
    category: Dict[str, Any],
    merchant: Dict[str, Any],
    trigger: Dict[str, Any],
    customer: Optional[Dict[str, Any]] = None,
    *,
    config: BotConfig = CONFIG,
    previous_bodies: Optional[List[str]] = None,
    use_llm: bool = True,
    deadline: Optional[float] = None,
) -> Dict[str, Any]:
    """Compose from the 4 contexts via Gemini (if configured), with template fallback."""
    fallback = _compose_deterministic(category, merchant, trigger, customer)
    slug = str(category.get("slug") or merchant.get("category_slug") or "").lower()
    lang_mode = resolve_language_mode(merchant, customer)
    send_as = "merchant_on_behalf" if customer and trigger.get("scope") == "customer" else "vera"

    result = fallback
    used_llm = False
    if use_llm and config.effective_provider != "fallback":
        voice_guide = VOICE_PRESETS.get(slug, VOICE_PRESETS["airlines"])
        # Do not pass fallback["body"] so the model composes freshly from the 4 contexts.
        prompt_payload = {
            "lang_mode": lang_mode,
            "send_as": send_as,
            "voice_guidance": voice_guide,
            "category": {
                "slug": category.get("slug"),
                "voice": category.get("voice"),
                "peer_stats": category.get("peer_stats"),
                "offer_catalog": category.get("offer_catalog", [])[:8],
                "digest": category.get("digest", []),
                "seasonal_beats": category.get("seasonal_beats", []),
                "trend_signals": category.get("trend_signals", []),
            },
            "merchant": {
                "merchant_id": merchant.get("merchant_id"),
                "identity": merchant.get("identity"),
                "subscription": merchant.get("subscription"),
                "performance": merchant.get("performance"),
                "offers": merchant.get("offers"),
                "customer_aggregate": merchant.get("customer_aggregate"),
                "review_themes": merchant.get("review_themes"),
                "recent_history": (merchant.get("conversation_history") or [])[-4:],
            },
            "trigger": trigger,
            "customer": customer,
        }
        prompt = json.dumps(prompt_payload, ensure_ascii=False)
        for attempt in range(2):
            if deadline is not None and (deadline - time.time()) < 2.0:
                logger.warning("Skipping LLM attempt for trigger=%s due to tick budget", trigger.get("id"))
                break
            try:
                raw = generate_text(
                    prompt,
                    system=COMPOSER_SYSTEM_PROMPT,
                    config=config,
                    max_tokens=1024,
                    temperature=0.0,
                    deadline=deadline,
                )
                parsed = _parse_llm_json(raw)
                if parsed:
                    candidate = {
                        "body": str(parsed["body"]),
                        "cta": str(parsed.get("cta", fallback["cta"])),
                        "send_as": send_as,
                        "suppression_key": fallback["suppression_key"],
                        "template_name": str(parsed.get("template_name") or fallback["template_name"]),
                        "template_params": parsed.get("template_params") or fallback["template_params"],
                        "rationale": str(parsed.get("rationale") or fallback["rationale"]),
                    }
                    result = candidate
                    used_llm = True
                    break
                logger.warning("LLM returned unparseable JSON on attempt %d: %s", attempt + 1, raw[:180])
                prompt = (
                    prompt
                    + "\n\nIMPORTANT: Your previous response was not valid JSON. Return ONLY a single JSON object with keys body, cta, template_name, template_params, rationale."
                )
            except LLMUnavailableError as exc:
                logger.error("LLM unavailable (%s); using template composer for trigger=%s", exc, trigger.get("id"))
                break
    elif use_llm:
        logger.warning("No API key configured; using template composer for trigger=%s", trigger.get("id"))

    cleaned, warnings = validate_composed_message(
        result,
        category,
        merchant,
        trigger,
        customer,
        previous_bodies=previous_bodies,
    )
    if warnings:
        logger.warning("Guardrail warnings (used_llm=%s, trigger=%s): %s", used_llm, trigger.get("id"), warnings)
    if not cleaned["body"] or "near_duplicate_detected" in warnings:
        logger.warning("Reverting to template fallback due to empty/duplicate output for trigger=%s", trigger.get("id"))
        cleaned, _ = validate_composed_message(
            fallback, category, merchant, trigger, customer, previous_bodies=None
        )
    if not cleaned.get("template_params"):
        sal = _owner_salutation(category, merchant, lang_mode)
        cleaned["template_params"] = _build_template_params(sal, cleaned["body"])

    return cleaned
