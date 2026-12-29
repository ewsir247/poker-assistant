"""Клиент LM Studio через OpenAI-совместимый API."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

from config import AppConfig


class LLMError(RuntimeError):
    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


@dataclass
class LLMResponse:
    text: str
    model: str
    request_id: str


class LMStudioClient:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._inflight = False
        self._cancel = threading.Event()
        self._current_id: str | None = None

    def update_config(self, config: AppConfig) -> None:
        self.config = config

    def list_models(self) -> list[str]:
        url = self.config.lm_base_url.rstrip("/") + "/models"
        request = Request(url, headers={"Authorization": f"Bearer {self.config.lm_api_key}"})
        try:
            with urlopen(request, timeout=min(10.0, self.config.timeout_sec)) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except URLError as exc:
            raise LLMError("connection", f"Нет соединения с LM Studio: {exc}") from exc
        except TimeoutError as exc:
            raise LLMError("timeout", "Таймаут при запросе списка моделей") from exc
        models = []
        for item in payload.get("data", []):
            model_id = item.get("id")
            if model_id and "embed" not in model_id.lower():
                models.append(model_id)
        return models

    def check_connection(self) -> dict[str, Any]:
        models = self.list_models()
        loaded = self.config.model in models or any(self.config.model in item for item in models)
        return {
            "ok": True,
            "models": models,
            "selected": self.config.model,
            "selected_available": bool(models) and (loaded or self.config.model == ""),
            "message": (
                "Соединение установлено"
                if models
                else "Сервер доступен, но загруженных моделей нет"
            ),
        }

    def cancel(self) -> None:
        self._cancel.set()

    def complete(self, system_prompt: str, user_prompt: str, request_id: str) -> LLMResponse:
        with self._lock:
            if self._inflight:
                raise LLMError("busy", "Предыдущий запрос к модели ещё выполняется")
            self._inflight = True
            self._cancel.clear()
            self._current_id = request_id
        try:
            if not self.config.model:
                raise LLMError("no_model", "Модель не выбрана")
            client = OpenAI(
                base_url=self.config.lm_base_url,
                api_key=self.config.lm_api_key or "lm-studio",
                timeout=self.config.timeout_sec,
            )
            try:
                completion = client.chat.completions.create(
                    model=self.config.model,
                    temperature=self.config.temperature,
                    max_tokens=self.config.max_tokens,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    response_format={"type": "json_object"},
                )
            except APIStatusError:
                completion = client.chat.completions.create(
                    model=self.config.model,
                    temperature=self.config.temperature,
                    max_tokens=self.config.max_tokens,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )
            if self._cancel.is_set() or self._current_id != request_id:
                raise LLMError("cancelled", "Запрос отменён, запоздалый ответ отброшен")
            text = (completion.choices[0].message.content or "").strip()
            if not text:
                raise LLMError("bad_response", "Модель вернула пустой ответ")
            return LLMResponse(text=text, model=self.config.model, request_id=request_id)
        except LLMError:
            raise
        except APITimeoutError as exc:
            raise LLMError("timeout", "Таймаут запроса к LM Studio") from exc
        except APIConnectionError as exc:
            raise LLMError("connection", f"Ошибка соединения с LM Studio: {exc}") from exc
        except APIStatusError as exc:
            message = str(exc)
            if "model" in message.lower() or exc.status_code == 404:
                raise LLMError("no_model", "Модель не загружена или недоступна") from exc
            raise LLMError("bad_response", f"Некорректный ответ сервера: {exc}") from exc
        except Exception as exc:  # noqa: BLE001
            raise LLMError("bad_response", f"Некорректный ответ модели: {exc}") from exc
        finally:
            with self._lock:
                self._inflight = False
                self._current_id = None
