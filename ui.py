"""Интерфейс PySide6 учебного покерного ассистента."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import QObject, QThread, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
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
from history import HistoryError, load_history
from llm import LLMError, LMStudioClient
from models import ActionType, AppMode, HandState, PlayerState, parse_cards, street_from_board
from orchestrator import Orchestrator
from simulator import Table, TableConfig, heuristic_policy
from storage import Storage

STYLESHEET = """
QMainWindow, QWidget { background: #10151c; color: #e8eef5; font-size: 14px; }
QTabWidget::pane { border: 1px solid #2a3848; }
QTabBar::tab { background: #1a2330; color: #d5deea; padding: 8px 14px; }
QTabBar::tab:selected { background: #243244; color: #ffffff; }
QLineEdit, QComboBox, QPlainTextEdit, QTextEdit {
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
        self.table = Table(TableConfig(player_count=self.config.simulator_players, seed=self.config.equity_seed))
        self.imported_hands: list[HandState] = []
        self.current_request_id: str | None = None
        self.busy = False
        self.thread: QThread | None = None
        self.worker: Worker | None = None
        self.autoplay = False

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
        self.pot = QLineEdit("6.5")
        self.to_call = QLineEdit("2.5")
        self.range_spec = QLineEdit("random")
        self.pot_includes = QCheckBox("Банк уже включает ставку соперника")
        self.pot_includes.setChecked(True)
        form.addRow("Карты героя", self.hero_cards)
        form.addRow("Борд", self.board_cards)
        form.addRow("Позиция", self.position)
        form.addRow("Стек, BB", self.stack)
        form.addRow("Банк, BB", self.pot)
        form.addRow("Колл, BB", self.to_call)
        form.addRow("Диапазон соперника", self.range_spec)
        form.addRow("", self.pot_includes)
        layout.addLayout(form)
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
        layout.addWidget(QLabel("Объяснение модели / эвристики"))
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
        warn = QLabel("Автоигра идёт только в собственном симуляторе. Карты соперников открыты лишь здесь.")
        warn.setObjectName("warn")
        layout.addWidget(warn)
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
        self.sim_view = QPlainTextEdit()
        self.sim_view.setReadOnly(True)
        self.sim_log = QPlainTextEdit()
        self.sim_log.setReadOnly(True)
        layout.addWidget(self.sim_view)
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
        return page

    def _history_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        row = QHBoxLayout()
        self.import_btn = QPushButton("Импорт JSON")
        self.refresh_btn = QPushButton("Обновить сохранённые разборы")
        self.report_btn = QPushButton("Отчёт сессии")
        row.addWidget(self.import_btn)
        row.addWidget(self.refresh_btn)
        row.addWidget(self.report_btn)
        layout.addLayout(row)
        self.history_view = QTextEdit()
        self.history_view.setReadOnly(True)
        layout.addWidget(self.history_view)
        self.import_btn.clicked.connect(self.import_history)
        self.refresh_btn.clicked.connect(self.refresh_history)
        self.report_btn.clicked.connect(self.show_report)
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
        self.pot.setText("6.5")
        self.to_call.setText("2.5")
        self.range_spec.setText("random")

    def analyze_manual(self) -> None:
        try:
            state = self._manual_state()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Ошибка ввода", str(exc))
            return
        self._run_analysis(state, self.range_spec.text().strip() or "random")

    def _manual_state(self) -> HandState:
        hero_cards = parse_cards(self.hero_cards.text())
        if len(hero_cards) != 2:
            raise ValueError("Поле hero.cards: укажите две карты героя")
        board = parse_cards(self.board_cards.text()) if self.board_cards.text().strip() else []
        stack = float(self.stack.text())
        pot = float(self.pot.text())
        to_call = float(self.to_call.text())
        hero = PlayerState(0, "Hero", stack, self.position.currentText(), hero_cards, is_hero=True, cards_visible=True)
        villain = PlayerState(1, "Villain", stack, "BB", [], committed_bb=to_call, street_committed_bb=to_call)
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
        math = result.math
        lines = [
            f"Комбинация: {math.get('made_hand')}",
            f"Банк: {math.get('pot_bb')} BB, колл: {math.get('to_call_bb')} BB",
            f"Pot odds: {math.get('pot_odds', 0) * 100:.1f}% ({math.get('pot_odds_formula')})",
            math.get("equity_text", ""),
            f"EV колла без будущих улиц: {math.get('call_ev_bb', 0):.2f} BB",
        ]
        if math.get("next_cards"):
            lines.append("Полезные следующие карты:")
            for item in math["next_cards"][:5]:
                lines.append(f"  {item['card']}: {item['delta'] * 100:+.1f} п.п.")
        self.math_view.setPlainText("\n".join(lines))
        decision = result.decision
        self.llm_view.setPlainText(
            "\n".join(
                [
                    f"Источник: {decision.get('source')}",
                    f"Действие: {decision.get('action')} {decision.get('amount_bb') or ''}",
                    decision.get("explanation", ""),
                    "Допущения: " + "; ".join(decision.get("assumptions") or []),
                    result.error,
                ]
            )
        )
        self.trace_view.setPlainText("\n".join(f"{item['name']}: {item['summary']}" for item in result.trace))
        self.statusBar().showMessage("Разбор завершён")

    def cancel_request(self) -> None:
        self.orchestrator.cancel()
        self.current_request_id = None
        self.statusBar().showMessage("Запрос отменён")

    def start_sim_hand(self) -> None:
        count = int(self.players_box.currentText())
        self.table = Table(TableConfig(player_count=count, starting_stack_bb=self.config.starting_stack_bb, seed=None))
        self.table.start_hand()
        self._render_sim()

    def step_sim(self) -> None:
        if not self.table.state:
            self.start_sim_hand()
        state = self.table.state
        if state and state.actor_seat is not None:
            actor = state.player(state.actor_seat)
            if actor.is_hero:
                self.hero_auto_action()
                return
            self.table.step_bot_if_needed(heuristic_policy)
        self._render_sim()
        if self.autoplay:
            self._continue_autoplay()

    def hero_auto_action(self) -> None:
        if not self.table.state:
            return
        state = self.table.state
        if state.actor_seat is None:
            return
        actor = state.player(state.actor_seat)
        if not actor.is_hero:
            self.step_sim()
            return
        result = self.orchestrator.analyze(state, range_spec="random", use_llm=True)
        decision = result.decision
        try:
            self.table.apply(decision.get("action", "fold"), decision.get("amount_bb"))
        except Exception:
            legal = self.table.legal_actions()
            action, amount = heuristic_policy(state, actor, legal)
            self.table.apply(action, amount)
        self._render_sim()

    def start_autoplay(self) -> None:
        self.autoplay = True
        if not self.table.state:
            self.start_sim_hand()
        self._continue_autoplay()

    def stop_autoplay(self) -> None:
        self.autoplay = False
        self.statusBar().showMessage("Автоигра остановлена")

    def _continue_autoplay(self) -> None:
        if not self.autoplay or not self.table.state:
            return
        if self.table.state.street.value == "showdown" or self.table.state.actor_seat is None:
            self.autoplay = False
            self._render_sim()
            return
        self.step_sim()

    def run_experiment(self) -> None:
        payload = compare_deck_orders(["Ah", "Kh"], ["Qc", "Qd"], ["2c", "7d", "9s"], ["2c", "7d", "Ts"])
        self.sim_log.appendPlainText(str(payload))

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
        self.sim_view.setPlainText("\n".join(lines))
        self.sim_log.setPlainText("\n".join(self.table.log))

    def import_history(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Импорт истории", str(Path("examples")), "JSON (*.json)")
        if not path:
            return
        try:
            self.imported_hands = load_history(path)
        except (HistoryError, OSError) as exc:
            QMessageBox.warning(self, "Импорт", str(exc))
            return
        chunks = []
        for hand in self.imported_hands:
            chunks.append(f"{hand.hand_id}: {hand.hero().hole_cards} борд {[c.code for c in hand.board]} банк {hand.pot_bb}")
            self.storage.save_hand(hand)
        self.history_view.setPlainText("\n".join(chunks))

    def refresh_history(self) -> None:
        rows = self.storage.list_analyses()
        lines = [f"{item['created_at']} {item['hand_id']}: {item['payload'].get('decision')}" for item in rows]
        self.history_view.setPlainText("\n".join(lines) or "Пока нет сохранённых разборов.")

    def show_report(self) -> None:
        report = self.storage.session_report()
        self.history_view.setPlainText(str(report))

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


def run_ui() -> None:
    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(STYLESHEET)
    window = MainWindow()
    window.show()
    app.exec()
