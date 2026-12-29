"""Оценка комбинаций, pot odds, equity и базовый EV."""

from __future__ import annotations

import itertools
import random
import time
from collections import Counter
from dataclasses import dataclass, field

from models import Card, CardError, ensure_unique, full_deck, parse_cards

HAND_NAMES = {
    8: "стрит-флеш",
    7: "каре",
    6: "фулл-хаус",
    5: "флеш",
    4: "стрит",
    3: "сет/тройка",
    2: "две пары",
    1: "пара",
    0: "старшая карта",
}


@dataclass(frozen=True, order=True)
class HandRank:
    category: int
    kickers: tuple[int, ...]

    @property
    def name(self) -> str:
        return HAND_NAMES[self.category]


@dataclass
class EquityResult:
    seats: dict[int, dict[str, float]]
    method: str
    iterations: int
    elapsed_ms: float
    seed: int | None
    exact: bool
    hero_equity: float
    notes: list[str] = field(default_factory=list)

    def as_text(self) -> str:
        lines = []
        for seat, stats in sorted(self.seats.items()):
            lines.append(
                f"Место {seat}: победа {stats['win'] * 100:.1f}%, "
                f"ничья {stats['tie'] * 100:.1f}%, доля банка {stats['equity'] * 100:.1f}%"
            )
        method = "точный перебор" if self.exact else "Monte Carlo"
        lines.append(f"Метод: {method}, итераций: {self.iterations}, время: {self.elapsed_ms:.1f} мс")
        return "\n".join(lines)


@dataclass
class PotOddsResult:
    pot_bb: float
    to_call_bb: float
    pot_includes_opponent_bet: bool
    threshold: float
    formula: str


@dataclass
class NextCardImpact:
    card: str
    probability: float
    hero_equity: float
    delta: float
    method: str = "exact"
    exact: bool = True


@dataclass
class DrawReport:
    draws: list[str]
    outs: list[str]
    out_count: int
    rule_of_2_pct: float | None
    rule_of_4_pct: float | None
    notes: list[str]


def evaluate_five(cards: list[Card]) -> HandRank:
    if len(cards) != 5:
        raise ValueError("Для оценки нужно ровно 5 карт")
    ranks = sorted((card.rank for card in cards), reverse=True)
    suits = [card.suit for card in cards]
    counts = Counter(ranks)
    by_count = sorted(counts.items(), key=lambda item: (item[1], item[0]), reverse=True)
    unique_ranks = sorted(counts, reverse=True)
    flush = len(set(suits)) == 1
    straight_high = _straight_high(unique_ranks)

    if flush and straight_high:
        return HandRank(8, (straight_high,))
    if by_count[0][1] == 4:
        four = by_count[0][0]
        kicker = max(rank for rank in ranks if rank != four)
        return HandRank(7, (four, kicker))
    if by_count[0][1] == 3 and by_count[1][1] == 2:
        return HandRank(6, (by_count[0][0], by_count[1][0]))
    if flush:
        return HandRank(5, tuple(ranks))
    if straight_high:
        return HandRank(4, (straight_high,))
    if by_count[0][1] == 3:
        trips = by_count[0][0]
        kickers = tuple(rank for rank in ranks if rank != trips)
        return HandRank(3, (trips, *kickers))
    if by_count[0][1] == 2 and by_count[1][1] == 2:
        high_pair, low_pair = sorted((by_count[0][0], by_count[1][0]), reverse=True)
        kicker = max(rank for rank in ranks if rank not in (high_pair, low_pair))
        return HandRank(2, (high_pair, low_pair, kicker))
    if by_count[0][1] == 2:
        pair = by_count[0][0]
        kickers = tuple(rank for rank in ranks if rank != pair)
        return HandRank(1, (pair, *kickers))
    return HandRank(0, tuple(ranks))


def evaluate_best(cards: list[Card]) -> HandRank:
    if len(cards) < 5:
        raise ValueError("Для оценки комбинации нужно минимум 5 карт")
    if len(cards) == 5:
        return evaluate_five(cards)
    best: HandRank | None = None
    for combo in itertools.combinations(cards, 5):
        rank = evaluate_five(list(combo))
        if best is None or rank > best:
            best = rank
    assert best is not None
    return best


def _straight_high(unique_ranks_desc: list[int]) -> int | None:
    ranks = set(unique_ranks_desc)
    if {14, 2, 3, 4, 5}.issubset(ranks):
        wheel = 5
    else:
        wheel = None
    ordered = sorted(ranks)
    best = None
    run = 1
    for index in range(1, len(ordered)):
        if ordered[index] == ordered[index - 1] + 1:
            run += 1
            if run >= 5:
                best = ordered[index]
        else:
            run = 1
    if best:
        return best
    return wheel


def pot_odds(pot_bb: float, to_call_bb: float, pot_includes_opponent_bet: bool = True) -> PotOddsResult:
    if pot_bb < 0 or to_call_bb < 0:
        raise ValueError("Банк и колл не могут быть отрицательными")
    if to_call_bb == 0:
        return PotOddsResult(pot_bb, to_call_bb, pot_includes_opponent_bet, 0.0, "колл не требуется")
    if pot_includes_opponent_bet:
        threshold = to_call_bb / (pot_bb + to_call_bb)
        formula = "call / (pot + call), банк уже включает ставку соперника"
    else:
        threshold = to_call_bb / (pot_bb + to_call_bb + to_call_bb)
        formula = "call / (pot + ставка соперника + call); ставка соперника принята равной коллу"
    return PotOddsResult(pot_bb, to_call_bb, pot_includes_opponent_bet, threshold, formula)


def call_ev_bb(equity: float, pot_bb: float, to_call_bb: float) -> float:
    """EV колла без учёта будущих улиц: equity * (pot + call) - call."""
    return equity * (pot_bb + to_call_bb) - to_call_bb


def stack_to_pot_ratio(effective_stack_bb: float, pot_bb: float) -> float | None:
    if pot_bb <= 0 or effective_stack_bb < 0:
        return None
    return effective_stack_bb / pot_bb


def describe_draws(hero: list[Card], board: list[Card]) -> DrawReport:
    """Ауты и дро. Правило 2/4 — учебное приближение, не точная вероятность."""
    notes = [
        "Ауты считаются по улучшению комбинации героя, без диапазона соперника.",
        "Правило 2 и 4 — приближение: 1 аут ≈ 2% на одну улицу и ≈ 4% с флопа до ривера.",
    ]
    if len(hero) != 2 or len(board) not in {3, 4}:
        return DrawReport([], [], 0, None, None, notes + ["Ауты считаются только на флопе и тёрне."])
    known = list(hero) + list(board)
    deck = remaining_deck(known)
    current = evaluate_best(hero + board) if len(hero + board) >= 5 else None
    outs: list[Card] = []
    for card in deck:
        nxt_cards = hero + board + [card]
        if len(nxt_cards) < 5:
            continue
        nxt = evaluate_best(nxt_cards)
        if current is None or nxt > current:
            if _improves_as_draw(hero, board, card, current, nxt):
                outs.append(card)
    draws = _draw_labels(hero, board, outs)
    out_count = len(outs)
    rule2 = min(100.0, out_count * 2.0)
    rule4 = min(100.0, out_count * 4.0) if len(board) == 3 else None
    return DrawReport(
        draws=draws,
        outs=[card.code for card in outs],
        out_count=out_count,
        rule_of_2_pct=rule2,
        rule_of_4_pct=rule4,
        notes=notes,
    )


def remaining_deck(known: list[Card]) -> list[Card]:
    ensure_unique(known)
    known_codes = {card.code for card in known}
    return [card for card in full_deck() if card.code not in known_codes]


def parse_range(spec: str, blocked: list[Card]) -> list[tuple[Card, Card]]:
    blocked_codes = {card.code for card in blocked}
    text = (spec or "random").strip()
    combos = _all_hole_combos(blocked_codes)
    if text.lower() in {"", "random", "случайная", "любая"}:
        return combos
    wanted: set[tuple[str, str]] = set()
    for token in [part.strip() for part in text.replace(";", ",").split(",") if part.strip()]:
        wanted.update(_expand_range_token(token))
    selected = []
    wanted_tokens = {item[0] for item in wanted}
    for left, right in combos:
        if _combo_key(left, right)[0] in wanted_tokens:
            selected.append((left, right))
    if not selected:
        raise ValueError(f"Диапазон пуст после исключения известных карт: {spec}")
    return selected


def equity_vs_hands(
    hero: list[Card],
    opponents: list[list[Card]],
    board: list[Card],
    seed: int | None = 42,
    max_exact_boards: int = 20000,
) -> EquityResult:
    started = time.perf_counter()
    _validate_known(hero, opponents, board)
    known = list(hero) + list(board)
    for hand in opponents:
        known.extend(hand)
    deck = remaining_deck(known)
    need = 5 - len(board)
    seats = {0: _empty_stats()}
    for index in range(len(opponents)):
        seats[index + 1] = _empty_stats()

    boards: list[tuple[Card, ...]]
    exact = True
    method_iterations: int
    if need == 0:
        boards = [tuple()]
        method_iterations = 1
    else:
        total = _n_choose_k(len(deck), need)
        if total <= max_exact_boards:
            boards = list(itertools.combinations(deck, need))
            method_iterations = len(boards)
        else:
            exact = False
            rng = random.Random(seed)
            boards = []
            sample = min(max_exact_boards, total)
            for _ in range(sample):
                boards.append(tuple(rng.sample(deck, need)))
            method_iterations = sample

    for extra in boards:
        _accumulate_showdown(hero, opponents, list(board) + list(extra), seats)

    _finalize_stats(seats, method_iterations)
    elapsed = (time.perf_counter() - started) * 1000
    notes = []
    if not exact:
        notes.append("Пространство бордов слишком велико, использован Monte Carlo.")
    return EquityResult(
        seats=seats,
        method="exact" if exact else "monte_carlo",
        iterations=method_iterations,
        elapsed_ms=elapsed,
        seed=None if exact else seed,
        exact=exact,
        hero_equity=seats[0]["equity"],
        notes=notes,
    )


def equity_vs_range(
    hero: list[Card],
    board: list[Card],
    range_spec: str = "random",
    opponents: int = 1,
    iterations: int = 4000,
    seed: int = 42,
) -> EquityResult:
    started = time.perf_counter()
    if len(hero) != 2:
        raise CardError("У героя должно быть ровно 2 карты")
    if len(board) not in {0, 3, 4, 5}:
        raise CardError("Борд должен содержать 0, 3, 4 или 5 карт")
    ensure_unique(hero + board)
    if opponents < 1:
        raise ValueError("Нужен хотя бы один соперник")
    rng = random.Random(seed)
    blocked = hero + board
    combos = parse_range(range_spec, blocked)
    seats = {index: _empty_stats() for index in range(opponents + 1)}
    done = 0
    attempts = 0
    max_attempts = iterations * 20
    while done < iterations and attempts < max_attempts:
        attempts += 1
        used = {card.code for card in blocked}
        villain_hands: list[list[Card]] = []
        ok = True
        for _ in range(opponents):
            candidates = [combo for combo in combos if combo[0].code not in used and combo[1].code not in used]
            if not candidates:
                ok = False
                break
            left, right = rng.choice(candidates)
            villain_hands.append([left, right])
            used.add(left.code)
            used.add(right.code)
        if not ok:
            continue
        deck = [card for card in full_deck() if card.code not in used]
        need = 5 - len(board)
        extra = rng.sample(deck, need) if need else []
        _accumulate_showdown(hero, villain_hands, board + extra, seats)
        done += 1
    if done == 0:
        raise ValueError("Не удалось разыграть ни одной итерации Monte Carlo")
    _finalize_stats(seats, done)
    elapsed = (time.perf_counter() - started) * 1000
    assumption = (
        "Диапазон не задан, принята случайная рука соперника."
        if (range_spec or "random").strip().lower() in {"", "random", "случайная", "любая"}
        else f"Диапазон соперника: {range_spec}"
    )
    return EquityResult(
        seats=seats,
        method="monte_carlo",
        iterations=done,
        elapsed_ms=elapsed,
        seed=seed,
        exact=False,
        hero_equity=seats[0]["equity"],
        notes=[assumption, "Оценка Monte Carlo, не точное значение."],
    )


def next_card_impacts(
    hero: list[Card],
    opponents: list[list[Card]],
    board: list[Card],
    seed: int | None = 42,
) -> list[NextCardImpact]:
    if len(board) not in {3, 4}:
        return []
    known = list(hero) + list(board)
    for hand in opponents:
        known.extend(hand)
    deck = remaining_deck(known)
    current = equity_vs_hands(hero, opponents, board, seed=seed)
    probability = 1.0 / len(deck)
    impacts: list[NextCardImpact] = []
    for card in deck:
        nxt = equity_vs_hands(hero, opponents, board + [card], seed=seed)
        impacts.append(
            NextCardImpact(
                card=card.code,
                probability=probability,
                hero_equity=nxt.hero_equity,
                delta=nxt.hero_equity - current.hero_equity,
                method="exact" if nxt.exact else "monte_carlo",
                exact=nxt.exact,
            )
        )
    impacts.sort(key=lambda item: item.delta, reverse=True)
    return impacts


def next_card_impacts_vs_range(
    hero: list[Card],
    board: list[Card],
    range_spec: str = "random",
    opponents: int = 1,
    iterations: int = 250,
    seed: int = 42,
) -> list[NextCardImpact]:
    """Распределение следующих карт против диапазона. Monte Carlo, не точное значение."""
    if len(board) not in {3, 4}:
        return []
    current = equity_vs_range(
        hero,
        board,
        range_spec=range_spec,
        opponents=opponents,
        iterations=iterations,
        seed=seed,
    )
    deck = remaining_deck(list(hero) + list(board))
    probability = 1.0 / len(deck)
    impacts: list[NextCardImpact] = []
    for index, card in enumerate(deck):
        nxt = equity_vs_range(
            hero,
            board + [card],
            range_spec=range_spec,
            opponents=opponents,
            iterations=iterations,
            seed=seed + index + 1,
        )
        impacts.append(
            NextCardImpact(
                card=card.code,
                probability=probability,
                hero_equity=nxt.hero_equity,
                delta=nxt.hero_equity - current.hero_equity,
                method="monte_carlo_range",
                exact=False,
            )
        )
    impacts.sort(key=lambda item: item.delta, reverse=True)
    return impacts


def describe_made_hand(hero: list[Card], board: list[Card]) -> str:
    cards = hero + board
    if len(cards) < 5:
        ranks = sorted((card.rank for card in hero), reverse=True)
        if hero[0].rank == hero[1].rank:
            return f"карманная пара {hero[0].pretty()[0]}"
        suited = "одномастные" if hero[0].suit == hero[1].suit else "разномастные"
        return f"старшие карты {''.join(card.pretty()[0] for card in hero)} ({suited})"
    rank = evaluate_best(cards)
    return rank.name


def _validate_known(hero: list[Card], opponents: list[list[Card]], board: list[Card]) -> None:
    if len(hero) != 2:
        raise CardError("У героя должно быть ровно 2 карты")
    if len(board) not in {0, 3, 4, 5}:
        raise CardError("Борд должен содержать 0, 3, 4 или 5 карт")
    cards = list(hero) + list(board)
    for hand in opponents:
        if len(hand) != 2:
            raise CardError("У соперника должно быть ровно 2 карты")
        cards.extend(hand)
    ensure_unique(cards)


def _empty_stats() -> dict[str, float]:
    return {"win": 0.0, "tie": 0.0, "lose": 0.0, "equity": 0.0}


def _accumulate_showdown(
    hero: list[Card],
    opponents: list[list[Card]],
    board: list[Card],
    seats: dict[int, dict[str, float]],
) -> None:
    ranks = [evaluate_best(hero + board)]
    ranks.extend(evaluate_best(hand + board) for hand in opponents)
    best = max(ranks)
    winners = [index for index, rank in enumerate(ranks) if rank == best]
    share = 1.0 / len(winners)
    for index in range(len(ranks)):
        if index in winners and len(winners) == 1:
            seats[index]["win"] += 1
            seats[index]["equity"] += 1
        elif index in winners:
            seats[index]["tie"] += 1
            seats[index]["equity"] += share
        else:
            seats[index]["lose"] += 1


def _finalize_stats(seats: dict[int, dict[str, float]], iterations: int) -> None:
    for stats in seats.values():
        stats["win"] /= iterations
        stats["tie"] /= iterations
        stats["lose"] /= iterations
        stats["equity"] /= iterations


def _n_choose_k(n: int, k: int) -> int:
    if k < 0 or k > n:
        return 0
    result = 1
    for index in range(k):
        result = result * (n - index) // (index + 1)
    return result


def _all_hole_combos(blocked: set[str]) -> list[tuple[Card, Card]]:
    deck = [card for card in full_deck() if card.code not in blocked]
    return [(deck[i], deck[j]) for i in range(len(deck)) for j in range(i + 1, len(deck))]


def _combo_key(left: Card, right: Card) -> tuple[str, str]:
    high, low = (left, right) if left.rank > right.rank or (left.rank == right.rank and left.suit > right.suit) else (right, left)
    suited = "s" if high.suit == low.suit else "o"
    if high.rank == low.rank:
        token = f"{VALUE(high.rank)}{VALUE(low.rank)}"
    else:
        token = f"{VALUE(high.rank)}{VALUE(low.rank)}{suited}"
    return token, f"{high.code}{low.code}"


def VALUE(rank: int) -> str:
    from models import VALUE_TO_RANK

    return VALUE_TO_RANK[rank]


def _expand_range_token(token: str) -> set[tuple[str, str]]:
    raw = token.strip().replace(" ", "")
    plus = raw.endswith("+")
    core = raw[:-1] if plus else raw
    keys: set[tuple[str, str]] = set()
    if len(core) == 2 and core[0] == core[1]:
        start = RANK_INDEX(core[0])
        end = 12 if plus else start
        for index in range(start, end + 1):
            rank = "23456789TJQKA"[index]
            keys.add((f"{rank}{rank}", ""))
        return {(item[0], item[1]) for item in keys}
    if len(core) == 3 and core[2] in {"s", "o", "S", "O"}:
        high = core[0].upper()
        low = core[1].upper()
        suited = core[2].lower()
        start = RANK_INDEX(low)
        end = RANK_INDEX(high) - 1 if plus else start
        for index in range(start, end + 1):
            other = "23456789TJQKA"[index]
            keys.add((f"{high}{other}{suited}", ""))
        return keys
    if len(core) == 2:
        high, low = core[0].upper(), core[1].upper()
        keys.add((f"{high}{low}s", ""))
        keys.add((f"{high}{low}o", ""))
        return keys
    raise ValueError(f"Непонятный элемент диапазона: {token}")


def RANK_INDEX(char: str) -> int:
    alphabet = "23456789TJQKA"
    value = char.upper()
    if value not in alphabet:
        raise ValueError(f"Неизвестный ранг диапазона: {char}")
    return alphabet.index(value)


def _improves_as_draw(
    hero: list[Card],
    board: list[Card],
    card: Card,
    current: HandRank | None,
    nxt: HandRank,
) -> bool:
    if current is None:
        return True
    if nxt.category > current.category:
        return True
    hero_ranks = {item.rank for item in hero}
    if card.rank in hero_ranks and nxt.category >= current.category:
        return True
    return False


def _draw_labels(hero: list[Card], board: list[Card], outs: list[Card]) -> list[str]:
    labels: list[str] = []
    cards = hero + board
    suit_counts = Counter(card.suit for card in cards)
    flush_suit = next((suit for suit, count in suit_counts.items() if count == 4), None)
    if flush_suit:
        labels.append("флеш-дро")
    straight_ranks = _straight_out_ranks(hero, board)
    if len(straight_ranks) >= 2:
        labels.append("двустороннее стрит-дро")
    elif len(straight_ranks) == 1:
        labels.append("гатшот")
    board_ranks = [card.rank for card in board]
    if board_ranks and all(card.rank > max(board_ranks) for card in hero) and hero[0].rank != hero[1].rank:
        labels.append("оверкарты")
    if not labels and outs:
        labels.append("карты усиления")
    return labels


def _straight_out_ranks(hero: list[Card], board: list[Card]) -> set[int]:
    current_cards = hero + board
    current_straight = False
    if len(current_cards) >= 5:
        current_straight = evaluate_best(current_cards).category in {4, 8}
    if current_straight:
        return set()
    ranks: set[int] = set()
    known = {card.code for card in current_cards}
    for card in remaining_deck(current_cards):
        nxt = hero + board + [card]
        if len(nxt) >= 5 and evaluate_best(nxt).category in {4, 8} and card.code not in known:
            ranks.add(card.rank)
    return ranks


# parse_cards is re-exported for callers that already import math_engine.
__all__ = [
    "DrawReport",
    "EquityResult",
    "HandRank",
    "NextCardImpact",
    "PotOddsResult",
    "call_ev_bb",
    "describe_draws",
    "describe_made_hand",
    "equity_vs_hands",
    "equity_vs_range",
    "evaluate_best",
    "evaluate_five",
    "next_card_impacts",
    "next_card_impacts_vs_range",
    "parse_cards",
    "parse_range",
    "pot_odds",
    "remaining_deck",
    "stack_to_pot_ratio",
]
