"""Адаптеры источников состояния. Внешние интеграции по умолчанию выключены."""

from __future__ import annotations

from models import AppMode, HandState


class AdapterError(RuntimeError):
    pass


class ManualAdapter:
    name = "manual"

    def read(self, state: HandState) -> HandState:
        return state


class SimulatorAdapter:
    name = "simulator"

    def __init__(self, table) -> None:
        self.table = table

    def read(self) -> HandState:
        if self.table.state is None:
            raise AdapterError("Симулятор ещё не начал руку")
        return self.table.state


class ExternalAdapter:
    """Заготовка официального API. Не читает чужие клиенты и не обходит защиту."""

    name = "external"
    enabled = False

    def __init__(self, allowed: bool = False) -> None:
        self.allowed = allowed

    def read(self) -> HandState:
        raise AdapterError(
            "Внешние интеграции выключены. Сначала проверьте правила площадки: "
            "разрешены ли боты, сбор данных и подсказки в реальном времени. "
            "Если подсказки запрещены, используйте только постсессионный анализ. "
            "Приложение не подключается к чужим сессиям и не маскирует автоматизацию."
        )

    def status(self) -> dict:
        return {
            "mode": AppMode.EXTERNAL.value,
            "enabled": False,
            "allowed": self.allowed,
            "warning": (
                "Интеграция не разрешена. Доступны учебный ввод, импорт истории "
                "и собственный симулятор."
            ),
        }
