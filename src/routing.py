from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class RouteDecision:
    route: str
    needs_human: bool
    reason: str


RISKY_ACTION_PATTERNS = (
    r"\b(delete|close|remove)\b.*\b(account|profile)\b",
    r"\b(cancel|change|update)\b.*\b(subscription|plan|payment|order)\b",
    r"\b(refund|chargeback)\b.*\b(process|issue|send|make)\b",
    r"\b(password|otp|one[- ]?time code|cvv|card number)\b",
)


def needs_human_review(question: str) -> tuple[bool, str]:
    """Block account-changing or credential-sensitive requests from automation."""
    normalized = question.lower().strip()
    for pattern in RISKY_ACTION_PATTERNS:
        if re.search(pattern, normalized):
            return True, "The request could change an account, payment, or expose sensitive credentials."
    return False, "No direct account-changing or credential-sensitive action detected."


def classify_route(question: str) -> RouteDecision:
    """Small deterministic router for a controlled, inspectable support workflow."""
    human, reason = needs_human_review(question)
    if human:
        return RouteDecision(route="human_escalation", needs_human=True, reason=reason)

    text = question.lower()
    if any(term in text for term in ("refund", "invoice", "receipt", "billing", "charged", "payment", "price")):
        return RouteDecision(route="billing", needs_human=False, reason="Billing or refund language detected.")
    if any(term in text for term in ("login", "sign in", "error", "bug", "crash", "api", "slow", "not working")):
        return RouteDecision(route="technical", needs_human=False, reason="Technical troubleshooting language detected.")
    if any(term in text for term in ("password", "profile", "email address", "account", "security")):
        return RouteDecision(route="account", needs_human=False, reason="Account or security language detected.")
    if any(term in text for term in ("shipping", "delivery", "order", "tracking")):
        return RouteDecision(route="orders", needs_human=False, reason="Order or delivery language detected.")

    return RouteDecision(route="general", needs_human=False, reason="No specialised route matched; use the general knowledge base.")


def make_retrieval_query(question: str, route: str, attempt: int) -> str:
    """Create an explicit retry query rather than silently repeating retrieval."""
    if attempt <= 0:
        return question
    route_hint = {
        "billing": "billing refund invoice policy",
        "technical": "technical troubleshooting login error",
        "account": "account security profile policy",
        "orders": "orders shipping delivery tracking policy",
        "general": "help policy",
    }.get(route, "help policy")
    return f"{question}. Relevant category: {route_hint}."
