from experiment import compare_deck_orders


def test_deck_experiment_is_local_only():
    result = compare_deck_orders(["Ah", "Kh"], ["Qc", "Qd"], ["2c", "7d", "9s"], ["2c", "7d", "Ts"])
    assert result["scope"] == "local-simulator-only"
    assert "не переносится" in result["warning"]
    assert "hero_equity" in result["fair"]
    assert "delta" in result["stacked"]
