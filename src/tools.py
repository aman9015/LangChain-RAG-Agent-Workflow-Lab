from __future__ import annotations

import re

from langchain_core.tools import tool


@tool
def estimate_refund_window(days_since_purchase: int, amount_paid: float = 0.0) -> str:
    """Estimate policy eligibility from a purchase age and amount; never performs a refund."""
    if days_since_purchase < 0:
        return "The number of days cannot be negative."
    if days_since_purchase <= 30:
        amount_note = f" for an amount of {amount_paid:.2f}" if amount_paid else ""
        return (
            f"The purchase is {days_since_purchase} day(s) old and is within the standard 30-day policy window{amount_note}. "
            "Eligibility still requires an agent to verify the order and payment method."
        )
    return (
        f"The purchase is {days_since_purchase} day(s) old, which is outside the standard 30-day policy window. "
        "A human support agent can review documented exceptions."
    )


@tool
def draft_support_ticket(category: str, summary: str) -> str:
    """Create a human-review ticket draft only; it does not submit or change any customer record."""
    clean_summary = " ".join(summary.split())[:280]
    return (
        "Ticket draft created for human review — "
        f"category: {category}; summary: {clean_summary}. "
        "No external system was changed."
    )


def choose_tool_note(question: str, route: str) -> tuple[str, str]:
    """Show controlled tool choice in the UI and call only safe local tools."""
    text = question.lower()
    if route == "billing" and any(word in text for word in ("refund", "eligible", "window")):
        days_match = re.search(r"(\d+)\s*day", text)
        amount_match = re.search(r"(?:₹|\$)\s*(\d+(?:\.\d{1,2})?)", question)
        days = int(days_match.group(1)) if days_match else 0
        amount = float(amount_match.group(1)) if amount_match else 0.0
        result = estimate_refund_window.invoke(
            {"days_since_purchase": days, "amount_paid": amount}
        )
        return "estimate_refund_window", result

    return "knowledge_base_search", "No side-effect tool selected; the workflow will retrieve policy evidence from Chroma."
