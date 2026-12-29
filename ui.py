"""Интерфейс PySide6 учебного покерного ассистента."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import QObject, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QPlainTextEdit,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from adapters import ExternalAdapter
from config import AppConfig
from experiment import compare_deck_orders
from history import HistoryError, hero_result_from_notes, load_history
from llm import LLMError, LMStudioClient
from models import ActionRecord, ActionType, AppMode, HandState, PlayerState, Street, parse_cards, street_from_board
from orchestrator import Orchestrator
from simulator import Table, TableConfig, heuristic_policy
from storage import Storage

STYLESHEET = """
QMainWindow, QWidget { background: #10151c; color: #e8eef5; font-size: 14px; }
QTabWidget::pane { border: 1px solid #2a3848; }
QTabBar::tab { background: #1a2330; color: #d5deea; padding: 8px 14px; }
QTabBar::tab:selected { background: #243244; color: #ffffff; }
QLineEdit, QComboBox, QPlainTextEdit, QTextEdit, QListWidget {
  background: #18212c; color: #f3f7fb; border: 1px solid #334558; padding: 6px;
}
QPushButton { background: #2f6fed; color: white; border: 0; padding: 8px 12px; }
QPushButton:disabled { background: #3a4654; color: #9aa8b8; }
QPushButton#danger { background: #b42318; }
QLabel#muted { color: #9fb0c3; }
QLabel#warn { color: #f5c16c; }
"""


class Worker(QObject):
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, fn) -> None:
        super().__init__()
        self.fn = fn

    def run(self) -> None:
        try:
            self.finished.emit(self.fn())
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Poker Assistant — учебный разбор NLHE")
        self.resize(1180, 760)
        self.config = AppConfig.load()
        self.client = LMStudioClient(self.config)
        self.storage = Storage()
        self.orchestrator = Orchestrator(
            self.client,
            self.storage,
            iterations=self.config.equity_iterations,
            seed=self.config.equity_seed,
        )
        self.table = Table(
            TableConfig(
                player_count=self.config.simulator_players,
                seed=self.config.equity_seed,
                open_opponent_cards=True,
            )
        )
        self.imported_hands: list[HandState] = []
        self.current_request_id: str | None = None
        self.busy = False
        self.thread: QThread | None = None
        self.worker: Worker | None = None
        self.autoplay = False
        self.last_recommendation: dict | None = None
        self.analysis_target = "trainer"
        self.hand_start_stacks: dict[int, float] = {}
        self.recorded_result_ids: set[str] = set()
        self.autoplay_timer = QTimer(self)
        self.autoplay_timer.setInterval(60)
        self.autoplay_timer.timeout.connect(self._autoplay_tick)

        tabs = QTabWidget()
        tabs.addTab(self._trainer_tab(), "Учебный помощник")
        tabs.addTab(self._simulator_tab(), "Симулятор")
        tabs.addTab(self._history_tab(), "История")
        tabs.addTab(self._settings_tab(), "Настройки")
        self.setCentralWidget(tabs)
        self.statusBar().showMessage("Режим: учебный помощник. Внешние интеграции выключены.")

    def _trainer_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        form = QFormLayout()
        self.hero_cards = QLineEdit("Ah Kh")
        self.board_cards = QLineEdit("2c 7d 9s")
        self.position = QComboBox()
        self.position.addItems(["BTN", "SB", "BB", "UTG", "HJ", "CO"])
        self.stack = QLineEdit("100")
        self.opp_stack = QLineEdit("97.5")
        self.pot = QLineEdit("6.5")
        self.to_call = QLineEdit("2.5")
        self.range_spec = QLineEdit("random")
        self.action_history = QLineEdit("0 preflop raise 2.5; 1 preflop call 2.5; 1 flop bet 2.5")
        self.pot_includes = QCheckBox("Банк уже включает ставку соперника")
        self.pot_includes.setChecked(True)
        form.addRow("Карты героя", self.hero_cards)
        form.addRow("Борд", self.board_cards)
        form.addRow("Позиция", self.position)
        form.addRow("Стек героя, BB", self.stack)
        form.addRow("Стек соперника, BB", self.opp_stack)
        form.addRow("Банк, BB", self.pot)
        form.addRow("Колл, BB", self.to_call)
        form.addRow("Диапазон соперника", self.range_spec)
        form.addRow("История действий", self.action_history)
        form.addRow("", self.pot_includes)
        layout.addLayout(form)
        hint = QLabel("История действий: seat street action [amount], записи через ; или новую строку.")
        hint.setObjectName("muted")
        layout.addWidget(hint)
        buttons = QHBoxLayout()
        self.analyze_btn = QPushButton("Разобрать")
        self.cancel_btn = QPushButton("Отмена")
        self.cancel_btn.setObjectName("danger")
        self.demo_btn = QPushButton("Демо-раздача")
        buttons.addWidget(self.analyze_btn)
        buttons.addWidget(self.cancel_btn)
        buttons.addWidget(self.demo_btn)
        layout.addLayout(buttons)
        self.math_view = QPlainTextEdit()
        self.math_view.setReadOnly(True)
        self.llm_view = QPlainTextEdit()
        self.llm_view.setReadOnly(True)
        self.trace_view = QPlainTextEdit()
        self.trace_view.setReadOnly(True)
        layout.addWidget(QLabel("Математика движка"))
        layout.addWidget(self.math_view)
        layout.addWidget(QLabel("Рекомендация движка"))
        layout.addWidget(self.llm_view)
        layout.addWidget(QLabel("Трасса оркестратора"))
        layout.addWidget(self.trace_view)
        self.analyze_btn.clicked.connect(self.analyze_manual)
        self.cancel_btn.clicked.connect(self.cancel_request)
        self.demo_btn.clicked.connect(self.fill_demo)
        return page

    def _simulator_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        warn = QLabel(
            "Автоигра идёт только в собственном симуляторе. "
            "Учебный режим открывает карты соперников только здесь и не действует на импорт истории."
        )
        warn.setObjectName("warn")
        layout.addWidget(warn)
        self.study_mode = QCheckBox("Учебный режим: открыть карты соперников и считать equity точно")
        self.study_mode.setChecked(True)
        self.study_mode.toggled.connect(self._on_study_mode_toggled)
        layout.addWidget(self.study_mode)
        row = QHBoxLayout()
        self.players_box = QComboBox()
        self.players_box.addItems(["2", "6"])
        self.new_hand_btn = QPushButton("Новая рука")
        self.step_btn = QPushButton("Шаг")
        self.auto_btn = QPushButton("Запуск автоигры")
        self.stop_btn = QPushButton("Стоп")
        self.hero_act_btn = QPushButton("Совет и ход героя")
        row.addWidget(QLabel("Игроки"))
        row.addWidget(self.players_box)
        row.addWidget(self.new_hand_btn)
        row.addWidget(self.step_btn)
        row.addWidget(self.hero_act_btn)
        row.addWidget(self.auto_btn)
        row.addWidget(self.stop_btn)
        layout.addLayout(row)
        actions = QHBoxLayout()
        self.fold_btn = QPushButton("Fold")
        self.check_btn = QPushButton("Check")
        self.call_btn = QPushButton("Call")
        self.bet_btn = QPushButton("Bet")
        self.raise_btn = QPushButton("Raise")
        self.allin_btn = QPushButton("All-in")
        self.bet_amount = QLineEdit("2.5")
        self.bet_amount.setPlaceholderText("Сумма bet/raise, BB")
        for button in (
            self.fold_btn,
            self.check_btn,
            self.call_btn,
            self.bet_btn,
            self.raise_btn,
            self.allin_btn,
        ):
            actions.addWidget(button)
        actions.addWidget(QLabel("Сумма"))
        actions.addWidget(self.bet_amount)
        layout.addLayout(actions)
        self.sim_view = QPlainTextEdit()
        self.sim_view.setReadOnly(True)
        self.sim_advice = QPlainTextEdit()
        self.sim_advice.setReadOnly(True)
        self.sim_log = QPlainTextEdit()
        self.sim_log.setReadOnly(True)
        layout.addWidget(self.sim_view)
        layout.addWidget(QLabel("Совет движка"))
        layout.addWidget(self.sim_advice)
        layout.addWidget(QLabel("Журнал"))
        layout.addWidget(self.sim_log)
        exp = QHBoxLayout()
        self.exp_btn = QPushButton("Учебный эксперимент с колодой")
        exp.addWidget(self.exp_btn)
        layout.addLayout(exp)
        self.new_hand_btn.clicked.connect(self.start_sim_hand)
        self.step_btn.clicked.connect(self.step_sim)
        self.auto_btn.clicked.connect(self.start_autoplay)
        self.stop_btn.clicked.connect(self.stop_autoplay)
        self.hero_act_btn.clicked.connect(self.hero_auto_action)
        self.exp_btn.clicked.connect(self.run_experiment)
        self.fold_btn.clicked.connect(lambda: self.hero_manual_action("fold"))
        self.check_btn.clicked.connect(lambda: self.hero_manual_action("check"))
        self.call_btn.clicked.connect(lambda: self.hero_manual_action("call"))
        self.bet_btn.clicked.connect(lambda: self.hero_manual_action("bet"))
        self.raise_btn.clicked.connect(lambda: self.hero_manual_action("raise"))
        self.allin_btn.clicked.connect(lambda: self.hero_manual_action("all-in"))
        return page

    def _history_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        row = QHBoxLayout()
        self.import_btn = QPushButton("Импорт JSON / PokerStars")
        self.refresh_btn = QPushButton("Обновить сохранённые разборы")
        self.report_btn = QPushButton("Отчёт сессии")
        self.analyze_hand_btn = QPushButton("Разобрать выбранную руку")
        row.addWidget(self.import_btn)
        row.addWidget(self.analyze_hand_btn)
        row.addWidget(self.refresh_btn)
        row.addWidget(self.report_btn)
        layout.addLayout(row)
        self.history_list = QListWidget()
        layout.addWidget(self.history_list)
        self.history_view = QTextEdit()
        self.history_view.setReadOnly(True)
        layout.addWidget(self.history_view)
        self.history_analysis = QPlainTextEdit()
        self.history_analysis.setReadOnly(True)
        layout.addWidget(QLabel("Разбор выбранной руки"))
        layout.addWidget(self.history_analysis)
        self.analysis_target = "trainer"
        self.import_btn.clicked.connect(self.import_history)
        self.refresh_btn.clicked.connect(self.refresh_history)
        self.report_btn.clicked.connect(self.show_report)
        self.analyze_hand_btn.clicked.connect(self.analyze_selected_hand)
        self.history_list.currentRowChanged.connect(self._show_selected_hand)
        return page

    def _settings_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        form = QFormLayout()
        self.url_edit = QLineEdit(self.config.lm_base_url)
        self.model_box = QComboBox()
        self.model_box.setEditable(True)
        self.model_box.setCurrentText(self.config.model)
        self.timeout_edit = QLineEdit(str(self.config.timeout_sec))
        self.tokens_edit = QLineEdit(str(self.config.max_tokens))
        form.addRow("Адрес LM Studio", self.url_edit)
        form.addRow("Модель", self.model_box)
        form.addRow("Таймаут, сек", self.timeout_edit)
        form.addRow("Макс. токенов", self.tokens_edit)
        layout.addLayout(form)
        row = QHBoxLayout()
        self.check_btn = QPushButton("Проверить соединение")
        self.save_btn = QPushButton("Сохранить настройки")
        row.addWidget(self.check_btn)
        row.addWidget(self.save_btn)
        layout.addLayout(row)
        self.settings_status = QLabel("Модель может быть частично в VRAM и частично в RAM.")
        self.settings_status.setObjectName("muted")
        layout.addWidget(self.settings_status)
        ext = ExternalAdapter().status()
        warn = QLabel(ext["warning"])
        warn.setObjectName("warn")
        layout.addWidget(warn)
        self.check_btn.clicked.connect(self.check_connection)
        self.save_btn.clicked.connect(self.save_settings)
        return page

    def fill_demo(self) -> None:
        self.hero_cards.setText("Ah Kh")
        self.board_cards.setText("2c 7d 9s")
        self.stack.setText("100")
        self.opp_stack.setText("97.5")
        self.pot.setText("6.5")
        self.to_call.setText("2.5")
        self.range_spec.setText("random")
        self.action_history.setText("0 preflop raise 2.5; 1 preflop call 2.5; 1 flop bet 2.5")

    def analyze_manual(self) -> None:
        try:
            state = self._manual_state()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Ошибка ввода", str(exc))
            return
        self.analysis_target = "trainer"
        self._run_analysis(state, self.range_spec.text().strip() or "random")

    def _manual_state(self) -> HandState:
        hero_cards = parse_cards(self.hero_cards.text())
        if len(hero_cards) != 2:
            raise ValueError("Поле hero.cards: укажите две карты героя")
        board = parse_cards(self.board_cards.text()) if self.board_cards.text().strip() else []
        stack = float(self.stack.text())
        opp_stack = float(self.opp_stack.text())
        pot = float(self.pot.text())
        to_call = float(self.to_call.text())
        hero = PlayerState(0, "Hero", stack, self.position.currentText(), hero_cards, is_hero=True, cards_visible=True)
        villain = PlayerState(1, "Villain", opp_stack, "BB", [], committed_bb=to_call, street_committed_bb=to_call)
        return HandState(
            hand_id=f"manual-{uuid4().hex[:8]}",
            players=[hero, villain],
            board=board,
            pot_bb=pot,
            street=street_from_board(board),
            actor_seat=0,
            current_bet_bb=to_call,
            pot_includes_current_bets=self.pot_includes.isChecked(),
            mode=AppMode.TRAINER,
            actions=parse_action_history(self.action_history.text()),
        )

    def _run_analysis(self, state: HandState, range_spec: str) -> None:
        if self.busy:
            QMessageBox.information(self, "Занято", "Предыдущий запрос ещё выполняется.")
            return
        self.busy = True
        self.analyze_btn.setEnabled(False)
        request_id = uuid4().hex
        self.current_request_id = request_id
        self.statusBar().showMessage("Идёт разбор...")

        def job():
            return self.orchestrator.analyze(state, range_spec=range_spec, use_llm=True, request_id=request_id)

        self._start_worker(job, self._on_analysis_done)

    def _on_analysis_done(self, result) -> None:
        if self.current_request_id and result.request_id != self.current_request_id:
            return
        math_text, decision_text = format_analysis(result)
        if self.analysis_target == "history":
            self.history_analysis.setPlainText(math_text + "\n\n" + decision_text)
        else:
            self.math_view.setPlainText(math_text)
            self.llm_view.setPlainText(decision_text)
            self.trace_view.setPlainText("\n".join(f"{item['name']}: {item['summary']}" for item in result.trace))
        decision = result.decision
        math = result.math
        self.last_recommendation = {
            "action": decision.get("action"),
            "amount_bb": decision.get("amount_bb"),
            "call_ev_bb": math.get("call_ev_bb"),
        }
        self.statusBar().showMessage("Разбор завершён")

    def cancel_request(self) -> None:
        self.orchestrator.cancel()
        self.current_request_id = None
        self.statusBar().showMessage("Запрос отменён")

    def start_sim_hand(self) -> None:
        count = int(self.players_box.currentText())
        start_stack = self.config.starting_stack_bb
        self.hand_start_stacks = {seat: start_stack for seat in range(count)}
        self.table = Table(
            TableConfig(
                player_count=count,
                starting_stack_bb=start_stack,
                seed=None,
                open_opponent_cards=self.study_mode.isChecked(),
            )
        )
        self.table.start_hand()
        self.last_recommendation = None
        self.sim_advice.setPlainText("Учебный режим включён: equity будет точной, если перебор бордов укладывается в лимит."
            if self.study_mode.isChecked()
            else "Карты соперников скрыты: equity — оценка Monte Carlo, не точное значение.")
        self._render_sim()

    def step_sim(self) -> None:
        if self.busy:
            return
        if not self.table.state:
            self.start_sim_hand()
        state = self.table.state
        if state and state.actor_seat is not None:
            actor = state.player(state.actor_seat)
            if actor.is_hero:
                self.hero_auto_action()
                return
            self.table.step_bot_if_needed(heuristic_policy)
        self._after_sim_update()

    def hero_auto_action(self) -> None:
        if not self.table.state or self.busy:
            return
        state = self.table.state
        if state.actor_seat is None:
            return
        actor = state.player(state.actor_seat)
        if not actor.is_hero:
            self.step_sim()
            return
        self.busy = True
        request_id = uuid4().hex
        self.current_request_id = request_id
        snapshot = state

        def job():
            return self.orchestrator.analyze(snapshot, range_spec="random", use_llm=True, request_id=request_id)

        self._start_worker(job, self._on_hero_advice_done)

    def _on_hero_advice_done(self, result) -> None:
        if self.current_request_id and result.request_id != self.current_request_id:
            return
        if not self.table.state:
            return
        decision = result.decision
        math_text, decision_text = format_analysis(result)
        self.sim_advice.setPlainText(math_text + "\n\n" + decision_text)
        self.last_recommendation = {
            "action": decision.get("action"),
            "amount_bb": decision.get("amount_bb"),
            "call_ev_bb": result.math.get("call_ev_bb"),
        }
        try:
            self._apply_hero_action(decision.get("action", "fold"), decision.get("amount_bb"))
        except Exception:
            from engine import engine_decision
            from strategy import legal_actions_for_state

            fallback = engine_decision(self.table.state, result.math, legal_actions_for_state(self.table.state))
            self._apply_hero_action(fallback.action.value, fallback.amount_bb)
        self._after_sim_update()

    def hero_manual_action(self, action: str) -> None:
        if self.busy:
            QMessageBox.information(self, "Занято", "Дождитесь текущего разбора.")
            return
        if not self.table.state:
            self.start_sim_hand()
        state = self.table.state
        if not state or state.actor_seat is None:
            QMessageBox.information(self, "Симулятор", "Сейчас нет хода.")
            return
        actor = state.player(state.actor_seat)
        if not actor.is_hero:
            QMessageBox.information(self, "Симулятор", "Сейчас ход бота. Нажмите «Шаг».")
            return
        amount = None
        if action in {"bet", "raise"}:
            try:
                amount = float(self.bet_amount.text())
            except ValueError:
                QMessageBox.warning(self, "Симулятор", "Укажите числовую сумму bet/raise.")
                return
        try:
            self._apply_hero_action(action, amount)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Симулятор", str(exc))
            return
        self._after_sim_update()

    def _apply_hero_action(self, action: str, amount: float | None) -> None:
        recommended = (self.last_recommendation or {}).get("action")
        rec_ev = None
        act_ev = None
        call_ev = (self.last_recommendation or {}).get("call_ev_bb")
        if recommended == "call" and isinstance(call_ev, (int, float)):
            rec_ev = float(call_ev)
        if action == "call" and isinstance(call_ev, (int, float)):
            act_ev = float(call_ev)
        self.table.apply(action, amount)
        if recommended:
            payload = {
                "hand_id": self.table.state.hand_id if self.table.state else "",
                "actual_action": action,
                "recommended_action": recommended,
            }
            if act_ev is not None:
                payload["actual_ev_bb"] = act_ev
            if rec_ev is not None:
                payload["recommended_ev_bb"] = rec_ev
            self.storage.log_event("action_compare", payload)
        self.last_recommendation = None

    def start_autoplay(self) -> None:
        self.autoplay = True
        if not self.table.state:
            self.start_sim_hand()
        self.autoplay_timer.start()
        self.statusBar().showMessage("Автоигра запущена")

    def stop_autoplay(self) -> None:
        self.autoplay = False
        self.autoplay_timer.stop()
        self.statusBar().showMessage("Автоигра остановлена")

    def _autoplay_tick(self) -> None:
        if not self.autoplay or self.busy:
            return
        if not self.table.state:
            self.start_sim_hand()
            return
        if self.table.state.street.value == "showdown" or self.table.state.actor_seat is None:
            self._record_hand_result_if_needed()
            self.autoplay = False
            self.autoplay_timer.stop()
            self._render_sim()
            return
        actor = self.table.state.player(self.table.state.actor_seat)
        if actor.is_hero:
            self.hero_auto_action()
            return
        self.table.step_bot_if_needed(heuristic_policy)
        self._after_sim_update()

    def run_experiment(self) -> None:
        payload = compare_deck_orders(["Ah", "Kh"], ["Qc", "Qd"], ["2c", "7d", "9s"], ["2c", "7d", "Ts"])
        self.sim_log.appendPlainText(str(payload))

    def _after_sim_update(self) -> None:
        self._record_hand_result_if_needed()
        self._render_sim()

    def _record_hand_result_if_needed(self) -> None:
        state = self.table.state
        if not state or state.street != Street.SHOWDOWN:
            return
        if state.hand_id in self.recorded_result_ids:
            return
        hero = state.hero()
        start = self.hand_start_stacks.get(hero.seat, self.config.starting_stack_bb)
        net = round(hero.stack_bb - start, 4)
        self.storage.log_event(
            "hand_result",
            {"hand_id": state.hand_id, "net_bb": net, "won": net > 0, "source": "simulator"},
        )
        self.recorded_result_ids.add(state.hand_id)

    def _render_sim(self) -> None:
        state = self.table.state
        if not state:
            return
        hero = state.hero()
        lines = [
            f"Рука {state.hand_id}",
            f"Улица: {state.street.value}",
            f"Борд: {' '.join(card.pretty() for card in state.board) or '—'}",
            f"Банк: {state.pot_bb:.2f} BB",
            f"Герой {hero.position}: {' '.join(card.pretty() for card in hero.hole_cards)} стек {hero.stack_bb:.2f}",
        ]
        for player in state.players:
            if player.is_hero:
                continue
            cards = " ".join(card.pretty() for card in player.hole_cards) if player.cards_visible else "скрыты"
            status = "фолд" if player.folded else f"стек {player.stack_bb:.2f}"
            lines.append(f"{player.name} {player.position}: {cards} ({status})")
        if state.actor_seat is not None:
            lines.append(f"Ход: {state.player(state.actor_seat).name}")
        mode = "учебный режим, карты открыты" if self.study_mode.isChecked() else "карты соперников скрыты, equity — оценка"
        lines.append(f"Режим: {mode}")
        self.sim_view.setPlainText("\n".join(lines))
        self.sim_log.setPlainText("\n".join(self.table.log))
        self._refresh_action_buttons()

    def _refresh_action_buttons(self) -> None:
        legal = set()
        state = self.table.state
        hero_turn = False
        if state and state.actor_seat is not None:
            actor = state.player(state.actor_seat)
            hero_turn = actor.is_hero and not self.busy
            if hero_turn:
                legal = {item.action.value for item in self.table.legal_actions()}
        mapping = {
            "fold": self.fold_btn,
            "check": self.check_btn,
            "call": self.call_btn,
            "bet": self.bet_btn,
            "raise": self.raise_btn,
            "all-in": self.allin_btn,
        }
        for name, button in mapping.items():
            button.setEnabled(hero_turn and name in legal)

    def import_history(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Импорт истории",
            str(Path("examples")),
            "История (*.json *.txt);;JSON (*.json);;PokerStars (*.txt)",
        )
        if not path:
            return
        try:
            self.imported_hands = load_history(path)
        except (HistoryError, OSError) as exc:
            QMessageBox.warning(self, "Импорт", str(exc))
            return
        self.history_list.clear()
        chunks = []
        for hand in self.imported_hands:
            label = f"{hand.hand_id}: {hand.hero().hole_cards} борд {[c.code for c in hand.board]} банк {hand.pot_bb}"
            self.history_list.addItem(label)
            chunks.append(label)
            self.storage.save_hand(hand)
            result = hero_result_from_notes(hand.notes)
            if result is not None:
                self.storage.log_event(
                    "hand_result",
                    {"hand_id": hand.hand_id, "net_bb": result, "won": result > 0, "source": "import"},
                )
        self.history_view.setPlainText("\n".join(chunks))
        if self.imported_hands:
            self.history_list.setCurrentRow(0)

    def _show_selected_hand(self, row: int) -> None:
        if row < 0 or row >= len(self.imported_hands):
            return
        hand = self.imported_hands[row]
        lines = [
            f"Рука {hand.hand_id}",
            f"Герой: {' '.join(card.code for card in hand.hero().hole_cards)}",
            f"Борд: {' '.join(card.code for card in hand.board) or '—'}",
            f"Банк: {hand.pot_bb} BB, улица: {hand.street.value}",
            f"Стек героя: {hand.hero().stack_bb} BB",
            "Действия:",
        ]
        for item in hand.actions:
            amount = "" if item.amount_bb is None else f" {item.amount_bb}"
            lines.append(f"  seat {item.seat} {item.street.value} {item.action.value}{amount}")
        if hand.notes:
            lines.append(hand.notes)
        self.history_view.setPlainText("\n".join(lines))

    def analyze_selected_hand(self) -> None:
        row = self.history_list.currentRow()
        if row < 0 or row >= len(self.imported_hands):
            QMessageBox.information(self, "История", "Сначала импортируйте и выберите руку.")
            return
        hand = self.imported_hands[row]
        if hand.actor_seat is None:
            hand.actor_seat = hand.hero().seat
        self.analysis_target = "history"
        self._run_analysis(hand, "random")

    def refresh_history(self) -> None:
        rows = self.storage.list_analyses()
        lines = [f"{item['created_at']} {item['hand_id']}: {item['payload'].get('decision')}" for item in rows]
        self.history_view.setPlainText("\n".join(lines) or "Пока нет сохранённых разборов.")

    def show_report(self) -> None:
        report = self.storage.session_report()
        lines = [
            f"Раздач сохранено: {report.get('hands')}",
            f"Разборов: {report.get('analyses')}",
            f"Событий: {report.get('events')}",
        ]
        if "equity_avg" in report:
            lines.append(f"Средняя equity по записанным разборам: {report['equity_avg'] * 100:.1f}%")
        if "winrate" in report:
            lines.append(f"Winrate по записанным результатам: {report['winrate'] * 100:.1f}% ({report['result_hands']} рук)")
            lines.append(f"BB/100: {report['bb_per_100']:.2f}")
            lines.append(f"Суммарный результат: {report['net_bb']:.2f} BB")
        elif report.get("results_note"):
            lines.append(report["results_note"])
        if "action_match_rate" in report:
            lines.append(
                f"Совпадение фактического и рекомендованного действия: {report['action_match_rate'] * 100:.1f}% "
                f"({report['action_compares']} сравнений)"
            )
        if "avg_actual_ev_bb" in report:
            lines.append(
                f"EV факт/рекомендация: {report['avg_actual_ev_bb']:.2f} / {report['avg_recommended_ev_bb']:.2f} BB"
            )
        elif report.get("compare_note"):
            lines.append(report["compare_note"])
        if report.get("note"):
            lines.append(report["note"])
        self.history_view.setPlainText("\n".join(lines))

    def check_connection(self) -> None:
        self.save_settings()
        try:
            info = self.client.check_connection()
            self.model_box.clear()
            self.model_box.addItems(info["models"] or [self.config.model])
            self.model_box.setCurrentText(self.config.model)
            self.settings_status.setText(f"{info['message']}: {', '.join(info['models']) or 'нет моделей'}")
        except LLMError as exc:
            self.settings_status.setText(str(exc))

    def save_settings(self) -> None:
        self.config.lm_base_url = self.url_edit.text().strip()
        self.config.model = self.model_box.currentText().strip()
        self.config.timeout_sec = float(self.timeout_edit.text())
        self.config.max_tokens = int(self.tokens_edit.text())
        self.config.save()
        self.client.update_config(self.config)
        self.orchestrator = Orchestrator(
            self.client,
            self.storage,
            iterations=self.config.equity_iterations,
            seed=self.config.equity_seed,
        )
        self.settings_status.setText("Настройки сохранены")

    def _start_worker(self, fn, on_done) -> None:
        self.thread = QThread()
        self.worker = Worker(fn)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.finished.connect(on_done)
        self.worker.failed.connect(self._on_worker_fail)
        self.worker.finished.connect(self.thread.quit)
        self.worker.failed.connect(self.thread.quit)
        self.thread.finished.connect(self._clear_busy)
        self.thread.start()

    def _on_worker_fail(self, message: str) -> None:
        QMessageBox.warning(self, "Ошибка", message)
        self.statusBar().showMessage(message)

    def _clear_busy(self) -> None:
        self.busy = False
        self.analyze_btn.setEnabled(True)
        self._refresh_action_buttons()

    def _on_study_mode_toggled(self, checked: bool) -> None:
        self.table.config.open_opponent_cards = checked
        if self.table.state:
            for player in self.table.state.players:
                if not player.is_hero:
                    player.cards_visible = checked
            self._render_sim()
        if checked:
            self.statusBar().showMessage("Учебный режим симулятора: карты соперников открыты.")
        else:
            self.statusBar().showMessage("Карты соперников скрыты: equity считается как оценка.")


def format_analysis(result) -> tuple[str, str]:
    math = result.math or {}
    exact = bool(math.get("equity_exact"))
    equity_kind = "точная equity" if exact else "оценка equity, не точное значение"
    lines = [
        f"Комбинация: {math.get('made_hand')}",
        f"Банк: {math.get('pot_bb')} BB, колл: {math.get('to_call_bb')} BB",
        f"Pot odds: {math.get('pot_odds', 0) * 100:.1f}% ({math.get('pot_odds_formula')})",
        f"Equity героя: {math.get('hero_equity', 0) * 100:.1f}% ({equity_kind})",
        math.get("equity_text", ""),
        f"EV колла без будущих улиц: {math.get('call_ev_bb', 0):.2f} BB",
    ]
    if math.get("spr") is not None:
        lines.append(
            f"SPR: {math['spr']:.2f} (эффективный стек {math.get('effective_stack_bb'):.2f} BB / банк)"
        )
    if math.get("out_count") is not None and math.get("draws") is not None:
        draws = ", ".join(math.get("draws") or []) or "нет явного дро"
        lines.append(f"Дро: {draws}; ауты: {math.get('out_count')} ({', '.join(math.get('outs') or []) or '—'})")
        if math.get("rule_of_2_pct") is not None:
            lines.append(f"Правило 2 (приближение): {math['rule_of_2_pct']:.1f}%")
        if math.get("rule_of_4_pct") is not None:
            lines.append(f"Правило 4 (приближение): {math['rule_of_4_pct']:.1f}%")
        for note in math.get("draw_notes") or []:
            lines.append(note)
    if math.get("next_cards"):
        lines.append(math.get("next_card_note") or "Полезные следующие карты:")
        for item in math["next_cards"][:5]:
            method = "точно" if item.get("exact") else "Monte Carlo / диапазон"
            lines.append(f"  {item['card']}: {item['delta'] * 100:+.1f} п.п. ({method})")
    decision = result.decision or {}
    amount = decision.get("amount_bb")
    amount_text = "" if amount is None else f" {amount}"
    action_text = decision.get("action") or "нет хода"
    decision_lines = [
        f"Рекомендуемое действие: {action_text}{amount_text}",
        f"Источник: {decision.get('source')}",
        f"Equity: {decision.get('hero_equity', math.get('hero_equity', 0)) * 100:.1f}% ({decision.get('equity_label') or math.get('equity_label') or ('точная' if exact else 'оценка')})",
        f"Порог колла: {decision.get('pot_odds', math.get('pot_odds', 0)) * 100:.1f}%",
        f"EV колла: {decision.get('call_ev_bb', math.get('call_ev_bb', 0)):.2f} BB",
        decision.get("explanation", ""),
        "Допущения: " + "; ".join(decision.get("assumptions") or []),
        result.error,
    ]
    return "\n".join(lines), "\n".join(item for item in decision_lines if item)


def parse_action_history(text: str) -> list[ActionRecord]:
    records: list[ActionRecord] = []
    if not text.strip():
        return records
    chunks = [part.strip() for part in text.replace("\n", ";").split(";") if part.strip()]
    for chunk in chunks:
        tokens = chunk.split()
        if len(tokens) < 3:
            raise ValueError(f"Непонятная запись истории действий: {chunk}")
        seat = int(tokens[0])
        street = Street(tokens[1])
        action = ActionType(tokens[2])
        amount = float(tokens[3]) if len(tokens) > 3 else None
        records.append(ActionRecord(seat, street, action, amount))
    return records


def run_ui() -> None:
    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(STYLESHEET)
    window = MainWindow()
    window.show()
    app.exec()
