from models import ActionType, parse_cards
from simulator import SimulatorError, Table, TableConfig, build_pots, heuristic_policy
from models import PlayerState


def test_heads_up_blinds_and_order():
    table = Table(TableConfig(player_count=2, seed=1))
    state = table.start_hand()
    assert state.player(0).position == "BTN"
    assert state.actor_seat == 0
    assert abs(state.pot_bb - 1.5) < 1e-9
    table.apply(ActionType.CALL)
    assert state.actor_seat == 1
    table.apply(ActionType.CHECK)
    assert state.street.value == "flop"
    assert len(state.board) == 3


def test_illegal_check_facing_bet():
    table = Table(TableConfig(player_count=2, seed=2))
    table.start_hand()
    try:
        table.apply(ActionType.CHECK)
        assert False
    except SimulatorError:
        pass


def test_fold_awards_pot():
    table = Table(TableConfig(player_count=2, seed=3))
    table.start_hand()
    table.apply(ActionType.FOLD)
    assert table.state.street.value == "showdown"
    assert table.state.player(1).stack_bb > 100


def test_raise_amount_is_street_total():
    table = Table(TableConfig(player_count=2, seed=4))
    table.start_hand()
    table.apply(ActionType.RAISE, 3.0)
    assert table.state.current_bet_bb == 3.0
    try:
        table.apply(ActionType.RAISE, 3.2)
        assert False
    except SimulatorError:
        pass


def test_six_max_starts():
    table = Table(TableConfig(player_count=6, seed=5))
    state = table.start_hand()
    assert len(state.players) == 6
    assert state.actor_seat is not None
    legal = table.legal_actions()
    assert any(item.action == ActionType.FOLD for item in legal)


def test_side_pots_and_split_eligibility():
    players = [
        PlayerState(0, "A", 0, "BTN", parse_cards("Ah Ad"), committed_bb=10, folded=False),
        PlayerState(1, "B", 0, "BB", parse_cards("Kh Kd"), committed_bb=6, folded=False),
        PlayerState(2, "C", 10, "SB", parse_cards("Qh Qd"), committed_bb=6, folded=True),
    ]
    pots = build_pots(players)
    assert abs(sum(pot.amount_bb for pot in pots) - 22) < 1e-9
    assert pots[0].eligible_seats == [0, 1]
    assert pots[1].eligible_seats == [0]


def test_forced_deck_stays_in_simulator():
    table = Table(TableConfig(player_count=2, seed=1))
    table.start_hand()
    assert table.state is not None
    action, amount = heuristic_policy(table.state, table.state.hero(), table.legal_actions())
    assert action in {item.action for item in table.legal_actions()}
