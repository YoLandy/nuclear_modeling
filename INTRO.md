# Однородная релаксация смеси

В каждой компоненте газа частицы распределены по импульсам. Столкновения перераспределяют их между узлами сетки. Число частиц каждой компоненты сохраняется. Импульс и энергию при обмене между газами нужно проверять в сумме.

После [установки](README.md#запуск) можно выполнить короткий расчёт.

```python
from gas_relaxation import SimulationConfig, simulate

config = SimulationConfig(steps=10, samples=6000, seed=7, include_self_collisions=True)
result = simulate(config)
initial, final = result.history[0], result.history[-1]
print(final.total_energy - initial.total_energy)
```

- Параметры эксперимента задаются в `SimulationConfig`. По умолчанию учитываются столкновения A–B. При `include_self_collisions=True` в каждом шаге последовательно выполняются A–A, B–B и A–B.
- `result.a` и `result.b` содержат итоговые распределения. В `result.history` хранятся моменты и число принятых обновлений.
- [Цикл расчёта](src/gas_relaxation/solvers/homogeneous.py) связывает [сетку](src/gas_relaxation/grids/), [операторы столкновений](src/gas_relaxation/collisions/) и [диагностику](src/gas_relaxation/diagnostics.py). Численные циклы компилирует Numba, поэтому первый запуск обычно дольше последующих.
