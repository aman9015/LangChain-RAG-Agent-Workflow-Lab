from src.routing import classify_route, make_retrieval_query, needs_human_review


def test_sensitive_account_deletion_is_escalated():
    needs_human, _ = needs_human_review("Please delete my account right now")
    assert needs_human is True


def test_refund_question_routes_to_billing():
    decision = classify_route("What is the refund policy for a payment?")
    assert decision.route == "billing"
    assert decision.needs_human is False


def test_retry_query_adds_route_context():
    query = make_retrieval_query("My payment failed", "billing", attempt=1)
    assert "billing" in query.lower()
