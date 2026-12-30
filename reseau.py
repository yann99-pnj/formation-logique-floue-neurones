"""Un réseau de neurones écrit à la main : propagation, rétropropagation, Adam."""
import numpy as np
ACT = {"tanh": (np.tanh, lambda y: 1 - y ** 2), "relu": (lambda z: np.maximum(z, 0), lambda y: (y > 0).astype(float)), "lin": (lambda z: z, lambda y: np.ones_like(y))}

class Reseau:
    def __init__(self, tailles, act="tanh", graine=0):
        r = np.random.default_rng(graine); self.act = [act] * (len(tailles) - 2) + ["lin"]
        self.W = [r.normal(0, np.sqrt((2 if act == "relu" else 1) / a), (a, b)) for a, b in zip(tailles, tailles[1:])]; self.b = [np.zeros(b) for b in tailles[1:]]
        self.m = [np.zeros_like(p) for p in self.W + self.b]; self.v = [np.zeros_like(p) for p in self.W + self.b]; self.t = 0
    def avant(self, x):
        self.a = [np.atleast_2d(x)]
        for W, b, f in zip(self.W, self.b, self.act): self.a.append(ACT[f][0](self.a[-1] @ W + b))
        return self.a[-1]
    __call__ = avant
    def arriere(self, dy):
        """dy : dérivée du coût par rapport à la sortie. Rend les gradients, de la dernière couche à la première."""
        gW, gb = [], []
        for i in reversed(range(len(self.W))):
            d = dy * ACT[self.act[i]][1](self.a[i + 1])          # à travers la fonction d'activation
            gW.insert(0, self.a[i].T @ d); gb.insert(0, d.sum(0)); dy = d @ self.W[i].T              # puis à travers les poids
        self.dx = dy; return gW + gb
    def pas(self, g, lr=1e-2, l2=0.0):                           # Adam
        self.t += 1; P = self.W + self.b
        for k, (p, d) in enumerate(zip(P, g)):
            if l2 and k < len(self.W): d = d + l2 * p
            self.m[k] = .9 * self.m[k] + .1 * d; self.v[k] = .999 * self.v[k] + .001 * d * d
            p -= lr * self.m[k] / (1 - .9 ** self.t) / (np.sqrt(self.v[k] / (1 - .999 ** self.t)) + 1e-8)
    def apprendre(self, x, y, tours=1000, lr=1e-2, lot=32, l2=0.0, graine=0):
        r = np.random.default_rng(graine); n = len(x)
        for _ in range(tours):
            i = r.permutation(n)[:lot]; s = self.avant(x[i]); self.pas(self.arriere(2 * (s - y[i]) / s.size), lr, l2)
        return self
