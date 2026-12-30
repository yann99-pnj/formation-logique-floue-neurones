import numpy as np
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)

def perceptron(y, tours=50):
    w, b = np.zeros(2), 0.0
    for t in range(tours):
        faux = 0
        for x, c in zip(X, y):
            s = float(w @ x + b > 0); w += (c - s) * x; b += c - s; faux += s != c
        if not faux: return f"appris en {t + 1} tours : {w[0]:+.0f} x1 {w[1]:+.0f} x2 {b:+.0f} > 0"
    return "jamais juste, même après 50 tours"
for nom, y in (("ET", [0, 0, 0, 1]), ("OU", [0, 1, 1, 1]), ("OU exclusif", [0, 1, 1, 0])): print(f"{nom:12s} {perceptron(y)}")

h = lambda x: np.array([x[0] + x[1] > .5, x[0] + x[1] > 1.5], float)        # deux neurones cachés, choisis à la main
print("deux couches :", [int(h(x)[0] - h(x)[1] > .5) for x in X], "← le OU exclusif")
