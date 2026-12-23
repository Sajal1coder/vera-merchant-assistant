# Vera Bot — Sajal Studio

**Author:** Sajal Kumar Baranwal (`sajalkumarbaranwal13@gmail.com`)  
**Team:** Sajal Studio  
**Model:** Gemini (`gemini-2.5-flash`, `temperature=0.0`) by default; also supports OpenAI, Anthropic, DeepSeek, Groq, OpenRouter, Ollama, and deterministic fallback mode.

## Approach

- **Natural Hindi-English code-mixing:** Picks register from the merchant/customer profile (`languages`, `language_pref`) and re-checks each incoming turn so replies adapt smoothly if a merchant switches between English and Hinglish mid-thread.
- **Direct, airline-style clarity:** Leads with the concrete fact or status, skips filler openings, uses short sentences with exact numbers/dates/prices, stays calm on urgent recalls or hostile messages, and ends with one clear CTA. Includes an `airlines`/`travel` voice preset alongside the 5 core categories (`dentists`, `salons`, `restaurants`, `gyms`, `pharmacies`).
- **4-context routing (`composer.py`):** Handles merchant-facing (`send_as="vera"`) and customer-facing (`send_as="merchant_on_behalf"`) messages separately by `trigger.kind`. Uses Gemini when `GEMINI_API_KEY` is set and drops back to grounded templates if the key is missing or a request fails.
- **Output checks (`guardrails.py`):** Strips category taboo terms and leaked internal signal keys (`ctr_below_peer_median`, `lapsed_soft`, etc.), checks numeric grounding against the 4 contexts, and blocks repeat copy.
- **Multi-turn handling (`conversation_handlers.py`):** Tracks incoming text per merchant (not just per `conversation_id`) so repeated WA Business auto-replies are caught even when a test harness rotates thread IDs (`conv_auto_1..4`). Moves straight to action mode after commitment, closes cleanly on stop/hostility, redirects off-topic requests (e.g. GST), and backs off on deferrals.

## Project Layout

- [`bot.py`](bot.py) — `compose(category, merchant, trigger, customer=None)` plus FastAPI endpoints (`/v1/healthz`, `/v1/metadata`, `/v1/context`, `/v1/tick`, `/v1/reply`, `/v1/teardown`)
- [`conversation_handlers.py`](conversation_handlers.py) — `ConversationState` and `respond(state, merchant_message)`
- [`composer.py`](composer.py) — Trigger-routed composer (Gemini + template fallback)
- [`llm_adapters.py`](llm_adapters.py) — Stdlib-only HTTP adapters for supported model APIs
- [`guardrails.py`](guardrails.py) — Language resolver, copy cleanup, taboo/jargon/grounding checks
- [`config.py`](config.py) — Env loader and team metadata
- [`generate_submission.py`](generate_submission.py) — Rebuilds `submission.jsonl` (30 rows) from the seed dataset
- [`submission.jsonl`](submission.jsonl) — 30 validated outputs (`T01`–`T25` from `triggers_seed.json`, `T26`–`T30` cross-merchant seed cases)
- [`tests/test_bot.py`](tests/test_bot.py) — Unit tests

## Running Locally (Windows PowerShell)

```powershell
cd sajal-studio-vera
copy .env.example .env      # optionally add GEMINI_API_KEY
pip install -r requirements.txt
uvicorn bot:app --host 0.0.0.0 --port 8080
```

Run tests and regenerate `submission.jsonl`:

```powershell
python -m unittest discover -s tests -v
python generate_submission.py
```

## Tradeoffs & Helpful Future Context

- **Predictability & SLA over open-ended creativity:** `temperature=0.0`, an 18s upstream timeout, and template fallback keep every call well inside the 30s judge limit and avoid invented stats.
- **Restraint per tick:** At most one outbound send per merchant per tick, plus suppression-key dedup and consent checks on customer messages.
- **What context would help most next:** Per-merchant reply-hour history and winning copy examples, live appointment slot availability, explicit script preference (Romanized Hinglish vs Devanagari/regional scripts), and a unified cross-channel opt-out list.
