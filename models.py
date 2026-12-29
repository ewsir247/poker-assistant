"""Типизированное состояние раздачи No-Limit Texas Hold'em."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Iterable
from uuid import uuid4

RANK_CHARS = "23456789TJQKA"
SUIT_CHARS = "cdhs"
RANK_TO_VALUE = {char: index + 2 for index, char in enumerate(RANK_CHARS)}
VALUE_TO_RANK = {value: char for char, value in RANK_TO_VALUE.items()}
SUIT_ALIASES = {
    "c": "c",
    "d": "d",
    "h": "h",
    "s": "s",
    "♣": "c",
    "♦": "d",
    "♥": "h",
    "♠": "s",
    "C": "c",
    "D": "d",
    "H": "h",
    "S": "s",
}
POSITIONS_6MAX = ("UTG", "HJ", "CO", "BTN", "SB", "BB")
POSITIONS_HU = ("BTN", "BB")


class Street(str, Enum):
    PREFLOP = "preflop"
    FLOP = "flop"
    TURN = "turn"
    RIVER = "river"
    SHOWDOWN = "showdown"


class ActionType(str, Enum):
    FOLD = "fold"
    CHECK = "check"
    CALL = "call"
    BET = "bet"
    RAISE = "raise"
    ALL_IN = "all-in"


class AppMode(str, Enum):
    REVIEW = "review"
    TRAINER = "trainer"
    SIMULATOR = "simulator"
    EXTERNAL = "external"


class CardError(ValueError):
    """Ошибка разбора или уникальности карт."""


@dataclass(frozen=True, order=True)
class Card:
    rank: int
    suit: str

    def __post_init__(self) -> None:
        if self.rank < 2 or self.rank > 14:
            raise CardError(f"Недопустимый ранг карты: {self.rank}")
        if self.suit not in SUIT_CHARS:
            raise CardError(f"Недопустимая масть карты: {self.suit}")

    @property
    def code(self) -> str:
        return f"{VALUE_TO_RANK[self.rank]}{self.suit}"

    def pretty(self) -> str:
        symbols = {"c": "♣", "d": "♦", "h": "♥", "s": "♠"}
        return f"{VALUE_TO_RANK[self.rank]}{symbols[self.suit]}"

    def __str__(self) -> str:
        return self.code

    @classmethod
    def parse(cls, raw: str) -> "Card":
        text = (raw or "").strip()
        if not text:
            raise CardError("Пустая карта")
        text = text.replace("10", "T")
        if len(text) < 2:
            raise CardError(f"Не удалось разобрать карту: {raw}")
        rank_char = text[0].upper()
        suit_char = text[1]
        if rank_char not in RANK_TO_VALUE:
            raise CardError(f"Неизвестный ранг в карте: {raw}")
        if suit_char not in SUIT_ALIASES:
            raise CardError(f"Неизвестная масть в карте: {raw}")
        return cls(RANK_TO_VALUE[rank_char], SUIT_ALIASES[suit_char])


def parse_cards(raw: str | Iterable[str]) -> list[Card]:
    if isinstance(raw, str):
        tokens = [part for part in raw.replace(",", " ").split() if part]
    else:
        tokens = [str(part) for part in raw]
    cards = [Card.parse(token) for token in tokens]
    ensure_unique(cards)
    return cards


def ensure_unique(cards: Iterable[Card]) -> None:
    seen: set[str] = set()
    for card in cards:
        if card.code in seen:
            raise CardError(f"Карта повторяется: {card.code}")
        seen.add(card.code)


def full_deck() -> list[Card]:
    return [Card(rank, suit) for suit in SUIT_CHARS for rank in range(2, 15)]


@dataclass
class PlayerState:
    seat: int
    name: str
    stack_bb: float
    position: str
    hole_cards: list[Card] = field(default_factory=list)
    committed_bb: float = 0.0
    street_committed_bb: float = 0.0
    folded: bool = False
    all_in: bool = False
    is_hero: bool = False
    cards_visible: bool = False

    def clone(self) -> "PlayerState":
        return replace(self, hole_cards=list(self.hole_cards))


@dataclass
class ActionRecord:
    seat: int
    street: Street
    action: ActionType
    amount_bb: float | None = None
    pot_after_bb: float | None = None


@dataclass
class LegalAction:
    action: ActionType
    min_amount_bb: float | None = None
    max_amount_bb: float | None = None


@dataclass
class HandState:
    hand_id: str
    players: list[PlayerState]
    board: list[Card] = field(default_factory=list)
    pot_bb: float = 0.0
    street: Street = Street.PREFLOP
    actor_seat: int | None = None
    button_seat: int = 0
    small_blind_bb: float = 0.5
    big_blind_bb: float = 1.0
    current_bet_bb: float = 0.0
    min_raise_bb: float = 1.0
    actions: list[ActionRecord] = field(default_factory=list)
    pot_includes_current_bets: bool = True
    mode: AppMode = AppMode.TRAINER
    notes: str = ""

    def hero(self) -> PlayerState:
        for player in self.players:
            if player.is_hero:
                return player
        raise ValueError("В состоянии нет героя")

    def player(self, seat: int) -> PlayerState:
        for item in self.players:
            if item.seat == seat:
                return item
        raise ValueError(f"Нет игрока с местом {seat}")

    def active_players(self) -> list[PlayerState]:
        return [player for player in self.players if not player.folded]

    def known_cards(self, include_hidden: bool = False) -> list[Card]:
        cards = list(self.board)
        for player in self.players:
            if player.cards_visible or include_hidden or player.is_hero:
                cards.extend(player.hole_cards)
        ensure_unique(cards)
        return cards

    def to_call_bb(self, seat: int | None = None) -> float:
        target = self.player(self.actor_seat if seat is None else seat)
        return max(0.0, round(self.current_bet_bb - target.street_committed_bb, 4))

    def snapshot_id(self, seq: int = 0) -> str:
        return f"{self.hand_id}_{self.street.value}_{seq}"

    def public_view(self) -> dict:
        """Состояние без скрытых карт соперников."""
        opponents = []
        for player in self.players:
            if player.is_hero:
                continue
            payload = {
                "seat": player.seat,
                "name": player.name,
                "stack_bb": player.stack_bb,
                "position": player.position,
                "committed_bb": player.committed_bb,
                "folded": player.folded,
                "all_in": player.all_in,
            }
            if player.cards_visible:
                payload["cards"] = [card.code for card in player.hole_cards]
            opponents.append(payload)
        hero = self.hero()
        return {
            "hand_id": self.hand_id,
            "street": self.street.value,
            "board": [card.code for card in self.board],
            "pot_bb": self.pot_bb,
            "to_call_bb": self.to_call_bb(hero.seat) if self.actor_seat is not None else 0.0,
            "current_bet_bb": self.current_bet_bb,
            "hero": {
                "seat": hero.seat,
                "cards": [card.code for card in hero.hole_cards],
                "stack_bb": hero.stack_bb,
                "position": hero.position,
                "committed_bb": hero.committed_bb,
            },
            "opponents": opponents,
            "actions": [
                {
                    "seat": item.seat,
                    "street": item.street.value,
                    "action": item.action.value,
                    "amount_bb": item.amount_bb,
                }
                for item in self.actions
            ],
        }


def new_hand_id() -> str:
    return uuid4().hex[:10]


def street_from_board(board: list[Card]) -> Street:
    size = len(board)
    if size == 0:
        return Street.PREFLOP
    if size == 3:
        return Street.FLOP
    if size == 4:
        return Street.TURN
    if size == 5:
        return Street.RIVER
    raise ValueError("На борде должно быть 0, 3, 4 или 5 карт")
