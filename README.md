# Polynomial Regression with NumPy

[Русская версия ↓](#на-русском)

A five-point learning exercise that fits `y = t² − t − 2` with a linear model over the polynomial features `[t², t]`. The script updates the weights and bias one training example at a time using the gradient of squared error.

## Run locally

```sh
python -m pip install numpy
python main.py
```

The script prints each prediction and its loss, followed by the updated parameters. It stops after at most 5,000 passes through the data, or earlier when the mean of the per-example losses in a pass falls below `1e-12`.

## Scope

Initialization is random. The logged trajectory and stopping point can vary. All five points are used for training; there is no held-out evaluation or performance benchmark.

---

## На русском

Учебный пример на пяти точках: линейная модель с признаками `[t², t]` приближает функцию `y = t² − t − 2`. Веса и свободный член обновляются после каждого примера по градиенту квадратичной ошибки.

### Локальный запуск

```sh
python -m pip install numpy
python main.py
```

Скрипт печатает прогноз, ошибку и обновлённые параметры. Он заканчивает работу максимум через 5000 проходов по данным или раньше, если средняя ошибка по примерам за очередной проход меньше `1e-12`.

Начальные параметры выбираются случайно. Все пять точек используются для обучения. Отложенной выборки и сравнения моделей нет.
