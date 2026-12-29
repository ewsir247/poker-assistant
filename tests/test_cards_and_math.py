from models import Card, CardError, parse_cards
from math_engine import (
    call_ev_bb,
    equity_vs_hands,
    equity_vs_range,
    evaluate_best,
    evaluate_five,
    pot_odds,
)


def test_parse_and_unique_cards():
    cards = parse_cards("Ah Kh")
    assert [card.code for card in cards] == ["Ah", "Kh"]
    try:
        parse_cards("Ah Ah")
        assert False, "duplicate should fail"
    except CardError as exc:
        assert "повторяется" in str(exc)


def test_unicode_and_ten():
    cards = parse_cards("A♥ 10s")
    assert cards[0].code == "Ah"
    assert cards[1].code == "Ts"


def test_hand_ranking_order():
    royal = evaluate_five(parse_cards("Ah Kh Qh Jh Th"))
    quads = evaluate_five(parse_cards("Ah Ad Ac As Kd"))
    full = evaluate_five(parse_cards("Ah Ad Ac Kh Kd"))
    flush = evaluate_five(parse_cards("Ah Kh 9h 4h 2h"))
    straight = evaluate_five(parse_cards("9c 8d 7h 6s 5c"))
    wheel = evaluate_five(parse_cards("Ah 2c 3d 4s 5h"))
    pair = evaluate_five(parse_cards("Ah Ad 9c 4s 2h"))
    high = evaluate_five(parse_cards("Ah Kd 9c 4s 2h"))
    assert royal > quads > full > flush > straight > wheel > pair > high
    assert wheel.category == 4
    assert wheel.kickers == (5,)


def test_best_of_seven():
    rank = evaluate_best(parse_cards("Ah Kh Qh Jh Th 2c 3d"))
    assert rank.category == 8


def test_pot_odds_includes_bet():
    result = pot_odds(6.5, 2.5, True)
    assert abs(result.threshold - (2.5 / 9.0)) < 1e-9
    assert "уже включает" in result.formula


def test_call_ev_sign():
    assert call_ev_bb(0.5, 6.5, 2.5) > 0
    assert call_ev_bb(0.1, 6.5, 2.5) < 0


def test_river_exact_winner_and_split():
    win = equity_vs_hands(parse_cards("Ah Ad"), [parse_cards("Kc Kd")], parse_cards("2c 7d 9s Jh 3s"))
    assert win.exact
    assert win.hero_equity == 1.0
    split = equity_vs_hands(parse_cards("Ah Kd"), [parse_cards("Ac Kh")], parse_cards("2c 7d 9s Jh 3s"))
    assert split.hero_equity == 0.5
    assert split.seats[0]["tie"] == 1.0


def test_flop_exact_premium_pair_ahead():
    result = equity_vs_hands(parse_cards("As Ac"), [parse_cards("Kh Qd")], parse_cards("7c 2d 8s"))
    assert result.exact
    assert result.hero_equity > 0.7
    total = sum(stats["equity"] for stats in result.seats.values())
    assert abs(total - 1.0) < 1e-9


def test_flush_draw_equity_positive():
    # 7h6h на QhJhTd против AA: флеш-дро и стрит-дро, но AA всё ещё впереди.
    result = equity_vs_hands(parse_cards("7h 6h"), [parse_cards("Ac As")], parse_cards("Qh Jh Td"))
    assert result.exact
    assert 0.30 < result.hero_equity < 0.45
    total = sum(stats["equity"] for stats in result.seats.values())
    assert abs(total - 1.0) < 1e-9


def test_monte_carlo_seed_reproducible():
    first = equity_vs_range(parse_cards("Ah Kh"), parse_cards("2c 7d 9s"), "random", iterations=400, seed=42)
    second = equity_vs_range(parse_cards("Ah Kh"), parse_cards("2c 7d 9s"), "random", iterations=400, seed=42)
    assert first.hero_equity == second.hero_equity
    assert first.exact is False


def test_range_parser_blocks_known_cards():
    result = equity_vs_range(parse_cards("Ah Kh"), [], "AA,KK", iterations=200, seed=1)
    assert 0.0 <= result.hero_equity <= 1.0


def test_duplicate_known_cards_rejected():
    try:
        equity_vs_hands(parse_cards("Ah Kh"), [parse_cards("Ah Qd")], parse_cards("2c 7d 9s"))
        assert False
    except CardError:
        pass
