# Poker Assistant

Локальный учебный ассистент для No-Limit Texas Hold'em, 6-max / heads-up, суммы в BB.

Приложение разбирает учебные руки, считает pot odds и equity, объясняет решения локальной моделью LM Studio и умеет автоигру только в собственном симуляторе.

## Что умеет MVP

- ручной ввод карт героя, борда, банка и колла;
- pot odds с явной формулой;
- equity: точный перебор на известных картах симулятора и Monte Carlo против диапазона;
- распределение следующих карт в симуляторе;
- JSON-ответ модели с проверкой допустимости действия;
- импорт истории `poker-assistant-v1`;
- SQLite-журнал разборов и отчёт сессии;
- heads-up и 6-max симулятор, side pots;
- мультиагентный оркестратор: state → math → strategy → critic → report;
- учебный эксперимент с порядком колоды только внутри локального симулятора.

## Чего нет специально

- чтения чужих сессий и скрытых карт на реальных площадках;
- обхода античита и маскировки автоматизации;
- подключения к онлайн-клиентам;
- обещаний прибыли, GTO или «гарантированных 65%».

Внешние интеграции выключены. Если правила площадки запрещают подсказки в реальном времени, используйте только постсессионный разбор.

## Требования

- Windows 10/11, Python 3.11+
- LM Studio с локальным сервером на `http://localhost:1234`
- Для этой машины: Mistral Small 3.2 24B Instruct Q4_K_M, контекст 4096

Размер файла модели не равен пиковому потреблению памяти. Не отключайте защиту загрузки LM Studio без проверки фактического расхода.

## Установка Windows

```powershell
cd C:\Users\djrci\workspace\poker-assistant
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
copy config.example.json config.json
```

## LM Studio

1. Откройте LM Studio.
2. Загрузите инструктивную модель, например Mistral Small 3.2 24B Instruct Q4_K_M.
3. Context Length: 4096. GPU Offload: Auto. Flash Attention — если доступно.
4. Запустите локальный сервер: порт `1234`, OpenAI-compatible API.
5. Либо из CLI:

```powershell
lms server start
lms load huihui-mistral-small-3.2-24b-instruct-2506-abliterated --context-length 4096 --identifier poker-local -y
```

Проверка:

```powershell
curl http://localhost:1234/v1/models
```

API key для локальной заглушки: `lm-studio`.

## Запуск

```powershell
python app.py
python app.py --cli
python app.py --cli --no-llm
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp config.example.json config.json
python app.py
```

## Тесты

```powershell
python -m pytest -q
```

Тесты не требуют запущенного LM Studio: клиент модели подменяется.

## Демо для показа

1. Запустите LM Studio и модель.
2. `python app.py`
3. Вкладка «Учебный помощник» → «Демо-раздача» → «Разобрать».
4. Покажите отдельно блок математики и объяснение модели.
5. Вкладка «Симулятор» → «Новая рука» → «Шаг» / «Запуск автоигры».
6. Импортируйте `examples/demo_hands.json`.

Ожидаемый расчёт демо: банк 6.5 BB уже включает ставку 2.5 BB, колл 2.5 BB, pot odds = 27.8%.

## Архитектура агентов

1. `StateAgent` проверяет карты, банк и полноту состояния.
2. `MathAgent` считает pot odds, equity, EV колла и следующие карты.
3. `StrategyAgent` спрашивает LM Studio или берёт эвристику движка.
4. `CriticAgent` отбрасывает недопустимое действие и утечку скрытых карт.
5. `ReportAgent` собирает трассу для интерфейса.

Модель не считает equity и не проверяет законность ставок. Это делает движок.

## Ограничения

- Monte Carlo — оценка, не точное значение.
- EV колла в учебном режиме считается без будущих улиц.
- Если диапазон не задан, принимается случайная рука, и это пишется в допущениях.
- 65% — учебный ориентир эксперимента, не цель реальной игры.
- Автоигра не подключается к сторонним клиентам.
