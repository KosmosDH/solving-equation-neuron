import numpy as np

rng = np.random.default_rng()

# Берём несколько значений x
t = np.array([-1., 0., 1., 2., 3.])

# Для каждого t строим вход [x, x^2]
x = np.array([[value**2, value] for value in t], dtype=float)

# Правильные ответы по формуле y = x^2 - x - 2
y = np.array([value**2 - value - 2 for value in t], dtype=float)

w = rng.random(size=2)
b = np.random.randn()
# //
learning_rate = 0.01

for i in range(5000):
    total_loss = 0
    for j in range(len(x)):
        z = 0.0
        for k in range(len(x[j])):
            z += x[j][k]*w[k]
        z += b

        # Потеря между нужным ответом и полученным
        loss = pow(z-y[j],2)
        total_loss += loss
        # Производная потери по w
        for k in range(len(x[j])):
            dw = 2*(z-y[j])*x[j][k]
            w[k] -= learning_rate*dw

        # Производная потери по b
        db = 2 * (z - y[j])
        b = b-learning_rate*db

        result = f"{i}: z={z:.4f}, loss={loss:.10f}, b={b:.10f}"
        for ws in w:
            result += f" w={ws:.10f}"
        print(result)
    if total_loss/len(x) < 1e-12:
        break



