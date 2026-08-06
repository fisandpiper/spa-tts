from spa_tts.reproducibility import request_fingerprint


def test_request_fingerprint_is_order_independent_for_mappings():
    first = request_fingerprint(model="m", system_prompt="p", payload={"b": 2, "a": 1}, parameters={"temperature": 0})
    second = request_fingerprint(model="m", system_prompt="p", payload={"a": 1, "b": 2}, parameters={"temperature": 0})
    assert first == second


def test_request_fingerprint_changes_with_payload():
    common = {"model": "m", "system_prompt": "p", "parameters": {"temperature": 0}}
    assert request_fingerprint(payload=[1], **common) != request_fingerprint(payload=[2], **common)
