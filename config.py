"""Настройки сервера LM Studio, модели, таймаутов и режима."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.json"
EXAMPLE_PATH = ROOT / "config.example.json"
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "poker_assistant.sqlite3"


@dataclass
class AppConfig:
    lm_base_url: str = "http://localhost:1234/v1"
    lm_api_key: str = "lm-studio"
    model: str = "poker-local"
    timeout_sec: float = 60.0
    max_tokens: int = 400
    temperature: float = 0.2
    equity_iterations: int = 4000
    equity_seed: int = 42
    default_mode: str = "trainer"
    language: str = "ru"
    simulator_players: int = 2
    starting_stack_bb: float = 100.0
    external_integrations_enabled: bool = False

    def save(self, path: Path | None = None) -> None:
        target = path or CONFIG_PATH
        target.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | None = None) -> "AppConfig":
        target = path or CONFIG_PATH
        if not target.exists():
            config = cls()
            if EXAMPLE_PATH.exists() and path is None:
                return cls.load(EXAMPLE_PATH)
            return config
        payload = json.loads(target.read_text(encoding="utf-8"))
        known = {key: payload[key] for key in asdict(cls()) if key in payload}
        return cls(**known)


def ensure_data_dir() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR
