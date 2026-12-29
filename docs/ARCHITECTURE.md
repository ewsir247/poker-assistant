# Архитектура

Вычислительное ядро отделено от GUI и LLM.

```
UI / CLI
  -> Orchestrator
       -> StateAgent
       -> MathAgent (math_engine)
       -> StrategyAgent (llm + strategy)
       -> CriticAgent
       -> ReportAgent
  -> Simulator / History / Storage
```

Публичные контракты:

- `HandState.public_view()` не отдаёт скрытые карты соперников.
- `amount_bb` для bet/raise — итоговая ставка игрока на текущей улице.
- `pot_odds(..., pot_includes_opponent_bet=True)` использует `call / (pot + call)`.
- Equity помечается `exact=true` только при полном переборе.

Симулятор проверяет каждое действие до применения. Некорректный JSON модели не исполняется.
