# Polynomial Regression with NumPy

A five-point learning exercise that fits `y = t² − t − 2` with a linear model over the polynomial features `[t², t]`. The script updates the weights and bias one training example at a time using the gradient of squared error.

## Run locally

```sh
python -m pip install numpy
python main.py
```

The script prints each prediction and its loss, followed by the updated parameters. It stops after at most 5,000 passes through the data, or earlier when the mean of the per-example losses in a pass falls below `1e-12`.

## Scope

Initialization is random. The logged trajectory and stopping point can vary. All five points are used for training; there is no held-out evaluation or performance benchmark.
