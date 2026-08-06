from work import run_deepseek_eval


def test_tn_pipeline_preserves_raw_and_repairs_once(monkeypatch):
    calls = []

    def fake_api_call(api_key, system_prompt, user_payload, cache_key, cache):
        calls.append(cache_key)
        if cache_key.startswith("tn-repair:"):
            items = [{"id": "PCT-1", "normalized": "Subió veinticinco por ciento."}]
        else:
            items = [{"id": "PCT-1", "normalized": "Subió veinticinco."}]
        return {"parsed": {"items": items}, "usage": {}, "trace": {"cache_hit": False}}

    monkeypatch.setattr(run_deepseek_eval, "api_call", fake_api_call)
    cases = [
        {
            "id": "PCT-1",
            "category": "percentage",
            "raw_text": "Subió 25%.",
            "expected_tn_es_419": "Subió veinticinco por ciento.",
            "needs_context": "no",
            "difficulty": "low",
        }
    ]
    rows, run_data = run_deepseek_eval.run_tn("unused", {}, cases)

    assert calls == ["tn:v4-unified:0", "tn-repair:v4-unified:0"]
    assert rows[0]["deepseek_tn_raw"] == "Subió veinticinco."
    assert rows[0]["deepseek_tn"] == "Subió veinticinco por ciento."
    assert rows[0]["raw_validation"]["valid"] is False
    assert rows[0]["final_validation"]["valid"] is True
    assert rows[0]["raw_exact_match"] is False
    assert rows[0]["exact_match"] is True
    assert rows[0]["repair_attempted"] is True
    assert len(run_data["traces"]) == 2
