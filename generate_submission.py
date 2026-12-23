#!/usr/bin/env python3
"""Build submission.jsonl (30 rows) using the dataset and composer module.

Usage:
    python generate_submission.py
    python generate_submission.py --dataset ../magicpin-ai-challenge/dataset --out submission.jsonl
    python generate_submission.py --use-llm
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from composer import compose_message
from config import CONFIG


DEFAULT_DATASET = Path(__file__).parent.parent / "magicpin-ai-challenge" / "dataset"


def _load_seed_dataset(dataset_dir: Path) -> Tuple[Dict[str, dict], Dict[str, dict], Dict[str, dict], List[dict]]:
    categories: Dict[str, dict] = {}
    for f in sorted((dataset_dir / "categories").glob("*.json")):
        data = json.loads(f.read_text(encoding="utf-8"))
        categories[data["slug"]] = data

    merchants_raw = json.loads((dataset_dir / "merchants_seed.json").read_text(encoding="utf-8"))["merchants"]
    merchants = {m["merchant_id"]: m for m in merchants_raw}

    customers_raw = json.loads((dataset_dir / "customers_seed.json").read_text(encoding="utf-8"))["customers"]
    customers = {c["customer_id"]: c for c in customers_raw}

    triggers = json.loads((dataset_dir / "triggers_seed.json").read_text(encoding="utf-8"))["triggers"]
    return categories, merchants, customers, triggers


def _build_30_pairs(
    merchants: Dict[str, dict],
    customers: Dict[str, dict],
    triggers: List[dict],
) -> List[Dict[str, Any]]:
    """
    Build 30 rich, non-placeholder test pairs:
    - T01–T25: all 25 fully-populated triggers from `triggers_seed.json`
    - T26–T30: 5 additional grounded cross-merchant scenarios drawn from the real seeds
    """
    pairs: List[Dict[str, Any]] = []
    for idx, trg in enumerate(triggers, start=1):
        pairs.append(
            {
                "test_id": f"T{idx:02d}",
                "merchant": merchants[trg["merchant_id"]],
                "customer": customers.get(trg["customer_id"]) if trg.get("customer_id") else None,
                "trigger": trg,
            }
        )

    extras: List[Dict[str, Any]] = [
        {
            "test_id": "T26",
            "merchant": merchants["m_003_studio11_salon_hyderabad"],
            "customer": customers["c_004_sneha_for_m003"],
            "trigger": {
                "id": "trg_026_recall_due_sneha",
                "scope": "customer",
                "kind": "recall_due",
                "source": "internal",
                "merchant_id": "m_003_studio11_salon_hyderabad",
                "customer_id": "c_004_sneha_for_m003",
                "payload": {
                    "service_due": "balayage_touchup",
                    "last_service_date": "2026-04-19",
                    "due_date": "2026-06-19",
                    "available_slots": [
                        {"iso": "2026-06-20T15:00:00+05:30", "label": "Sat 20 Jun, 3pm"},
                        {"iso": "2026-06-27T16:00:00+05:30", "label": "Sat 27 Jun, 4pm"},
                    ],
                },
                "urgency": 2,
                "suppression_key": "recall:c_004_sneha_for_m003:balayage",
                "expires_at": "2026-07-10T00:00:00Z",
            },
        },
        {
            "test_id": "T27",
            "merchant": merchants["m_005_pizzajunction_restaurant_delhi"],
            "customer": None,
            "trigger": {
                "id": "trg_027_gbp_unverified_pizzajunction",
                "scope": "merchant",
                "kind": "gbp_unverified",
                "source": "internal",
                "merchant_id": "m_005_pizzajunction_restaurant_delhi",
                "customer_id": None,
                "payload": {
                    "verified": False,
                    "verification_path": "postcard_or_phone_call",
                    "estimated_uplift_pct": 0.30,
                },
                "urgency": 3,
                "suppression_key": "unverified:m_005",
                "expires_at": "2026-05-30T00:00:00Z",
            },
        },
        {
            "test_id": "T28",
            "merchant": merchants["m_007_powerhouse_gym_bangalore"],
            "customer": None,
            "trigger": {
                "id": "trg_028_research_digest_gyms",
                "scope": "merchant",
                "kind": "research_digest",
                "source": "external",
                "merchant_id": "m_007_powerhouse_gym_bangalore",
                "customer_id": None,
                "payload": {"category": "gyms", "top_item_id": "d_2026W17_pt_demand"},
                "urgency": 2,
                "suppression_key": "research:gyms:2026-W17:m_007",
                "expires_at": "2026-05-10T00:00:00Z",
            },
        },
        {
            "test_id": "T29",
            "merchant": merchants["m_009_apollo_pharmacy_jaipur"],
            "customer": None,
            "trigger": {
                "id": "trg_029_compliance_h1_apollo",
                "scope": "merchant",
                "kind": "regulation_change",
                "source": "external",
                "merchant_id": "m_009_apollo_pharmacy_jaipur",
                "customer_id": None,
                "payload": {
                    "category": "pharmacies",
                    "top_item_id": "d_2026W17_schedule_h1_compliance",
                    "deadline_iso": "2026-06-30",
                },
                "urgency": 4,
                "suppression_key": "compliance:h1_antibiotics:m_009:2026-Q2",
                "expires_at": "2026-06-30T00:00:00Z",
            },
        },
        {
            "test_id": "T30",
            "merchant": merchants["m_006_southindiancafe_restaurant_bangalore"],
            "customer": None,
            "trigger": {
                "id": "trg_030_curious_ask_mylari",
                "scope": "merchant",
                "kind": "curious_ask_due",
                "source": "internal",
                "merchant_id": "m_006_southindiancafe_restaurant_bangalore",
                "customer_id": None,
                "payload": {"ask_template": "what_dish_in_demand_this_week", "last_ask_at": None},
                "urgency": 1,
                "suppression_key": "curious_ask:m_006:2026-W17",
                "expires_at": "2026-05-03T00:00:00Z",
            },
        },
    ]
    pairs.extend(extras)
    return pairs[:30]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET), help="Path to dataset directory")
    parser.add_argument("--out", default=str(Path(__file__).parent / "submission.jsonl"), help="Output JSONL path")
    parser.add_argument("--use-llm", action="store_true", help="Use configured LLM instead of deterministic mode")
    args = parser.parse_args()

    categories, merchants, customers, triggers = _load_seed_dataset(Path(args.dataset))
    pairs = _build_30_pairs(merchants, customers, triggers)

    out_path = Path(args.out)
    lines: List[str] = []
    for pair in pairs:
        merchant = pair["merchant"]
        category = categories[merchant["category_slug"]]
        trigger = pair["trigger"]
        customer: Optional[dict] = pair["customer"]

        composed = compose_message(
            category,
            merchant,
            trigger,
            customer,
            config=CONFIG,
            use_llm=args.use_llm,
        )
        row = {
            "test_id": pair["test_id"],
            "body": composed["body"],
            "cta": composed["cta"],
            "send_as": composed["send_as"],
            "suppression_key": composed["suppression_key"],
            "rationale": composed["rationale"],
        }
        lines.append(json.dumps(row, ensure_ascii=False))

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(lines)} lines to {out_path}")


if __name__ == "__main__":
    main()
