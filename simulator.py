"""Локальный стол No-Limit Texas Hold'em: раздача, ставки, банк, вскрытие."""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from math_engine import evaluate_best
from models import (
    POSITIONS_6MAX,
    POSITIONS_HU,
    ActionRecord,
    ActionType,
    AppMode,
    Card,
    HandState,
    LegalAction,
    PlayerState,
    Street,
    full_deck,
    new_hand_id,
)


class SimulatorError(ValueError):
    """Недопустимое действие или неподдерживаемая ситуация."""


@dataclass
class Pot:
    amount_bb: float
    eligible_seats: list[int]


@dataclass
class ShowdownResult:
    winners: dict[int, float]
    pots: list[Pot]
    ranks: dict[int, str]
    board: list[str]


@dataclass
class TableConfig:
    player_count: int = 2
    starting_stack_bb: float = 100.0
    small_blind_bb: float = 0.5
    big_blind_bb: float = 1.0
    seed: int | None = 42
    open_opponent_cards: bool = True


class Table:
    def __init__(self, config: TableConfig | None = None) -> None:
        self.config = config or TableConfig()
        if self.config.player_count not in {2, 6}:
            raise SimulatorError("Симулятор поддерживает heads-up и 6-max")
        self.rng = random.Random(self.config.seed)
        self.button_seat = 0
        self.hand_counter = 0
        self.state: HandState | None = None
        self.deck: list[Card] = []
        self.log: list[str] = []
        self.forced_deck: list[Card] | None = None

    def start_hand(self, hero_seat: int = 0, stacks: list[float] | None = None) -> HandState:
        self.hand_counter += 1
        count = self.config.player_count
        positions = POSITIONS_HU if count == 2 else POSITIONS_6MAX
        stacks = stacks or [self.config.starting_stack_bb] * count
        if len(stacks) != count:
            raise SimulatorError("Число стеков не совпадает с числом игроков")
        players: list[PlayerState] = []
        for seat in range(count):
            offset = (seat - self.button_seat) % count
            if count == 2:
                position = "BTN" if seat == self.button_seat else "BB"
            else:
                position = positions[offset]
            players.append(
                PlayerState(
                    seat=seat,
                    name="Hero" if seat == hero_seat else f"Bot {seat}",
                    stack_bb=float(stacks[seat]),
                    position=position,
                    is_hero=seat == hero_seat,
                    cards_visible=seat == hero_seat or self.config.open_opponent_cards,
                )
            )
        self.deck = list(self.forced_deck) if self.forced_deck else full_deck()
        if not self.forced_deck:
            self.rng.shuffle(self.deck)
        for _ in range(2):
            for player in players:
                player.hole_cards.append(self._draw())
        self.state = HandState(
            hand_id=f"sim-{self.hand_counter}-{new_hand_id()}",
            players=players,
            board=[],
            pot_bb=0.0,
            street=Street.PREFLOP,
            button_seat=self.button_seat,
            small_blind_bb=self.config.small_blind_bb,
            big_blind_bb=self.config.big_blind_bb,
            current_bet_bb=0.0,
            min_raise_bb=self.config.big_blind_bb,
            mode=AppMode.SIMULATOR,
            pot_includes_current_bets=True,
        )
        self.log = [f"Новая рука {self.state.hand_id}"]
        self._post_blinds()
        self.state.actor_seat = self._first_actor()
        self._skip_if_needed()
        return self.state

    def legal_actions(self, seat: int | None = None) -> list[LegalAction]:
        state = self._require_state()
        actor = state.player(state.actor_seat if seat is None else seat)
        if actor.folded or actor.all_in or state.street == Street.SHOWDOWN:
            return []
        to_call = state.to_call_bb(actor.seat)
        actions: list[LegalAction] = []
        if to_call > 0:
            actions.append(LegalAction(ActionType.FOLD))
            call_amount = min(to_call, actor.stack_bb)
            actions.append(LegalAction(ActionType.CALL, call_amount, call_amount))
        else:
            actions.append(LegalAction(ActionType.CHECK))
        if actor.stack_bb > to_call:
            max_total = actor.street_committed_bb + actor.stack_bb
            if state.current_bet_bb == 0:
                min_bet = min(state.big_blind_bb, actor.stack_bb)
                actions.append(LegalAction(ActionType.BET, min_bet, max_total))
            else:
                min_raise_to = min(state.current_bet_bb + state.min_raise_bb, max_total)
                if max_total > state.current_bet_bb:
                    actions.append(LegalAction(ActionType.RAISE, min_raise_to, max_total))
            actions.append(LegalAction(ActionType.ALL_IN, actor.stack_bb, actor.stack_bb))
        elif actor.stack_bb > 0 and to_call >= actor.stack_bb:
            actions.append(LegalAction(ActionType.ALL_IN, actor.stack_bb, actor.stack_bb))
        return actions

    def apply(self, action: ActionType | str, amount_bb: float | None = None, seat: int | None = None) -> HandState:
        state = self._require_state()
        actor_seat = state.actor_seat if seat is None else seat
        if actor_seat is None:
            raise SimulatorError("Сейчас нет игрока, который должен ходить")
        if actor_seat != state.actor_seat:
            raise SimulatorError("Ход другого игрока")
        actor = state.player(actor_seat)
        chosen = ActionType(action)
        legal = {item.action: item for item in self.legal_actions(actor_seat)}
        if chosen not in legal and not (chosen == ActionType.ALL_IN and ActionType.ALL_IN in legal):
            if chosen == ActionType.CALL and ActionType.ALL_IN in legal and actor.stack_bb <= state.to_call_bb(actor_seat):
                chosen = ActionType.ALL_IN
            else:
                raise SimulatorError(f"Действие {chosen.value} сейчас недоступно")
        to_call = state.to_call_bb(actor_seat)
        if chosen == ActionType.FOLD:
            actor.folded = True
            self._record(actor, chosen, None)
        elif chosen == ActionType.CHECK:
            if to_call > 0:
                raise SimulatorError("Нельзя чекнуть, пока есть ставка")
            self._record(actor, chosen, 0.0)
        elif chosen == ActionType.CALL:
            paid = self._put(actor, min(to_call, actor.stack_bb))
            if actor.stack_bb == 0:
                actor.all_in = True
            self._record(actor, chosen, paid)
        elif chosen in {ActionType.BET, ActionType.RAISE}:
            if amount_bb is None:
                raise SimulatorError("Для bet/raise нужно указать amount_bb как итоговую ставку на улице")
            target = float(amount_bb)
            spec = legal[chosen]
            if target + 1e-9 < (spec.min_amount_bb or 0) or target - 1e-9 > (spec.max_amount_bb or 0):
                raise SimulatorError(
                    f"Размер {target} вне диапазона {spec.min_amount_bb}–{spec.max_amount_bb} BB"
                )
            need = target - actor.street_committed_bb
            if need <= 0:
                raise SimulatorError("Ставка должна увеличивать вклад игрока")
            previous_bet = state.current_bet_bb
            self._put(actor, need)
            if actor.street_committed_bb > previous_bet:
                raise_size = actor.street_committed_bb - previous_bet
                if raise_size + 1e-9 >= state.min_raise_bb:
                    state.min_raise_bb = raise_size
                state.current_bet_bb = actor.street_committed_bb
            if actor.stack_bb == 0:
                actor.all_in = True
            self._record(actor, chosen, actor.street_committed_bb)
        elif chosen == ActionType.ALL_IN:
            previous_bet = state.current_bet_bb
            paid = self._put(actor, actor.stack_bb)
            actor.all_in = True
            if actor.street_committed_bb > previous_bet:
                raise_size = actor.street_committed_bb - previous_bet
                if raise_size + 1e-9 >= state.min_raise_bb:
                    state.min_raise_bb = raise_size
                state.current_bet_bb = max(state.current_bet_bb, actor.street_committed_bb)
            self._record(actor, chosen, paid)
        else:
            raise SimulatorError(f"Неизвестное действие: {chosen}")
        self._after_action()
        return state

    def step_bot_if_needed(self, policy) -> HandState:
        state = self._require_state()
        if state.actor_seat is None or state.street == Street.SHOWDOWN:
            return state
        actor = state.player(state.actor_seat)
        if actor.is_hero:
            return state
        action, amount = policy(state, actor, self.legal_actions())
        return self.apply(action, amount)

    def finish_if_ready(self) -> ShowdownResult | None:
        state = self._require_state()
        alive = state.active_players()
        if len(alive) == 1:
            winner = alive[0]
            amount = state.pot_bb
            winner.stack_bb += amount
            state.pot_bb = 0.0
            state.street = Street.SHOWDOWN
            state.actor_seat = None
            self.log.append(f"{winner.name} забирает банк {amount:.2f} BB без вскрытия")
            return ShowdownResult({winner.seat: amount}, [Pot(amount, [winner.seat])], {}, [c.code for c in state.board])
        if state.street != Street.SHOWDOWN:
            return None
        return self._showdown()

    def rotate_button(self) -> None:
        self.button_seat = (self.button_seat + 1) % self.config.player_count

    def set_forced_deck(self, cards: list[Card] | None) -> None:
        """Только для учебного эксперимента внутри локального симулятора."""
        self.forced_deck = list(cards) if cards else None

    def _showdown(self) -> ShowdownResult:
        state = self._require_state()
        pots = build_pots(state.players)
        winners: dict[int, float] = {player.seat: 0.0 for player in state.players}
        ranks: dict[int, str] = {}
        for player in state.active_players():
            ranks[player.seat] = evaluate_best(player.hole_cards + state.board).name
        for pot in pots:
            contenders = [state.player(seat) for seat in pot.eligible_seats if not state.player(seat).folded]
            if not contenders:
                continue
            scored = [(player, evaluate_best(player.hole_cards + state.board)) for player in contenders]
            best = max(rank for _, rank in scored)
            pot_winners = [player for player, rank in scored if rank == best]
            share = pot.amount_bb / len(pot_winners)
            for player in pot_winners:
                player.stack_bb += share
                winners[player.seat] += share
        state.pot_bb = 0.0
        names = ", ".join(
            f"{state.player(seat).name} +{amount:.2f}" for seat, amount in winners.items() if amount
        )
        self.log.append(f"Вскрытие: {names}")
        return ShowdownResult(winners, pots, ranks, [card.code for card in state.board])

    def _post_blinds(self) -> None:
        state = self._require_state()
        count = self.config.player_count
        if count == 2:
            sb_seat = self.button_seat
            bb_seat = (self.button_seat + 1) % count
        else:
            sb_seat = (self.button_seat + 1) % count
            bb_seat = (self.button_seat + 2) % count
        self._put_blind(state.player(sb_seat), state.small_blind_bb)
        self._put_blind(state.player(bb_seat), state.big_blind_bb)
        state.current_bet_bb = max(player.street_committed_bb for player in state.players)
        self.log.append(f"Блайнды: SB {state.small_blind_bb} BB, BB {state.big_blind_bb} BB")

    def _put_blind(self, player: PlayerState, amount: float) -> None:
        paid = self._put(player, min(amount, player.stack_bb))
        if player.stack_bb == 0:
            player.all_in = True
        self.log.append(f"{player.name} ставит блайнд {paid:.2f} BB")

    def _put(self, player: PlayerState, amount: float) -> float:
        state = self._require_state()
        paid = min(max(amount, 0.0), player.stack_bb)
        player.stack_bb = round(player.stack_bb - paid, 4)
        player.street_committed_bb = round(player.street_committed_bb + paid, 4)
        player.committed_bb = round(player.committed_bb + paid, 4)
        state.pot_bb = round(state.pot_bb + paid, 4)
        return paid

    def _record(self, player: PlayerState, action: ActionType, amount: float | None) -> None:
        state = self._require_state()
        state.actions.append(
            ActionRecord(player.seat, state.street, action, amount, state.pot_bb)
        )
        extra = "" if amount is None else f" {amount:.2f} BB"
        self.log.append(f"{player.name}: {action.value}{extra}")

    def _after_action(self) -> None:
        state = self._require_state()
        alive = state.active_players()
        if len(alive) == 1:
            self.finish_if_ready()
            return
        if self._betting_complete():
            self._advance_street()
            return
        state.actor_seat = self._next_actor(state.actor_seat)
        self._skip_if_needed()

    def _betting_complete(self) -> bool:
        state = self._require_state()
        pending = [
            player
            for player in state.players
            if not player.folded and not player.all_in
        ]
        if not pending:
            return True
        for player in pending:
            if player.street_committed_bb + 1e-9 < state.current_bet_bb:
                return False
            acted = any(
                record.seat == player.seat and record.street == state.street for record in state.actions
            )
            if not acted:
                return False
        return True

    def _advance_street(self) -> None:
        state = self._require_state()
        for player in state.players:
            player.street_committed_bb = 0.0
        state.current_bet_bb = 0.0
        state.min_raise_bb = state.big_blind_bb
        if state.street == Street.PREFLOP:
            state.board.extend([self._draw(), self._draw(), self._draw()])
            state.street = Street.FLOP
        elif state.street == Street.FLOP:
            state.board.append(self._draw())
            state.street = Street.TURN
        elif state.street == Street.TURN:
            state.board.append(self._draw())
            state.street = Street.RIVER
        elif state.street == Street.RIVER:
            state.street = Street.SHOWDOWN
            state.actor_seat = None
            self.finish_if_ready()
            return
        self.log.append(f"Улица {state.street.value}: {' '.join(card.code for card in state.board)}")
        active_can_act = [player for player in state.active_players() if not player.all_in]
        if len(active_can_act) <= 1:
            self._advance_street()
            return
        state.actor_seat = self._first_actor()
        self._skip_if_needed()

    def _first_actor(self) -> int:
        state = self._require_state()
        count = self.config.player_count
        if state.street == Street.PREFLOP:
            start = self.button_seat if count == 2 else (self.button_seat + 3) % count
        else:
            start = (self.button_seat + 1) % count
        return self._next_live(start, include_start=True)

    def _next_actor(self, seat: int | None) -> int:
        count = self.config.player_count
        start = 0 if seat is None else (seat + 1) % count
        return self._next_live(start, include_start=True)

    def _next_live(self, start: int, include_start: bool = True) -> int:
        state = self._require_state()
        count = self.config.player_count
        seat = start if include_start else (start + 1) % count
        for _ in range(count):
            player = state.player(seat)
            if not player.folded and not player.all_in:
                return seat
            seat = (seat + 1) % count
        return start

    def _skip_if_needed(self) -> None:
        state = self._require_state()
        if state.street == Street.SHOWDOWN or state.actor_seat is None:
            return
        actor = state.player(state.actor_seat)
        if actor.folded or actor.all_in:
            state.actor_seat = self._next_actor(state.actor_seat)

    def _draw(self) -> Card:
        if not self.deck:
            raise SimulatorError("В колоде закончились карты")
        return self.deck.pop()

    def _require_state(self) -> HandState:
        if self.state is None:
            raise SimulatorError("Рука ещё не начата")
        return self.state


def build_pots(players: list[PlayerState]) -> list[Pot]:
    remaining = {player.seat: player.committed_bb for player in players if player.committed_bb > 0}
    pots: list[Pot] = []
    while remaining:
        live_contributors = [seat for seat, amount in remaining.items() if amount > 1e-9]
        if not live_contributors:
            break
        level = min(remaining[seat] for seat in live_contributors)
        eligible = [
            player.seat
            for player in players
            if player.seat in remaining and remaining[player.seat] + 1e-9 >= level and not player.folded
        ]
        amount = 0.0
        for seat in list(remaining):
            take = min(level, remaining[seat])
            amount += take
            remaining[seat] = round(remaining[seat] - take, 4)
            if remaining[seat] <= 1e-9:
                remaining.pop(seat)
        if amount > 0:
            pots.append(Pot(round(amount, 4), eligible or [player.seat for player in players if not player.folded]))
    return pots


def heuristic_policy(state: HandState, actor: PlayerState, legal: list[LegalAction]) -> tuple[ActionType, float | None]:
    """Простая политика ботов симулятора, без претензии на GTO."""
    kinds = {item.action: item for item in legal}
    strength = _preflop_strength(actor.hole_cards)
    to_call = state.to_call_bb(actor.seat)
    if to_call == 0:
        if ActionType.BET in kinds and strength >= 0.72:
            spec = kinds[ActionType.BET]
            size = min(spec.max_amount_bb or 2.0, max(spec.min_amount_bb or 1.0, state.pot_bb * 0.6))
            return ActionType.BET, round(size, 2)
        return ActionType.CHECK, None
    pot_odds = to_call / (state.pot_bb + to_call) if state.pot_bb + to_call else 1
    if strength + 0.05 < pot_odds and ActionType.FOLD in kinds:
        return ActionType.FOLD, None
    if strength >= 0.8 and ActionType.RAISE in kinds:
        spec = kinds[ActionType.RAISE]
        size = min(spec.max_amount_bb or 0, max(spec.min_amount_bb or 0, state.current_bet_bb * 2.5))
        return ActionType.RAISE, round(size, 2)
    if ActionType.CALL in kinds:
        return ActionType.CALL, None
    if ActionType.ALL_IN in kinds:
        return ActionType.ALL_IN, None
    return ActionType.FOLD, None


def _preflop_strength(cards: list[Card]) -> float:
    if len(cards) != 2:
        return 0.3
    high, low = sorted((cards[0].rank, cards[1].rank), reverse=True)
    pair = high == low
    suited = cards[0].suit == cards[1].suit
    score = (high + low) / 28
    if pair:
        score += 0.35
    if suited:
        score += 0.05
    if high - low == 1:
        score += 0.04
    return min(score, 0.98)
