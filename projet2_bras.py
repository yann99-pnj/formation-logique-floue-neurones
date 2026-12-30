"""Cinématique inverse d'un bras à deux axes par un réseau de neurones, avec son piège."""
import numpy as np
from reseau import Reseau
L1, L2 = .4, .3
def direct(q): return np.c_[L1 * np.cos(q[:, 0]) + L2 * np.cos(q[:, 0] + q[:, 1]), L1 * np.sin(q[:, 0]) + L2 * np.sin(q[:, 0] + q[:, 1])]
def jac(q):
    s1, c1, s2, c2 = np.sin(q[:, 0]), np.cos(q[:, 0]), np.sin(q.sum(1)), np.cos(q.sum(1)); return np.stack([np.c_[-L1 * s1 - L2 * s2, -L2 * s2], np.c_[L1 * c1 + L2 * c2, L2 * c2]], 1)
r = np.random.default_rng(0); N = 6000
def tirer(coudes):
    q = np.c_[r.uniform(0, 1.6, N), r.uniform(.4, 2.4, N)]; p = direct(q)
    if coudes == 2:                                      # la moitié des exemples avec l'autre coude : même point, autres angles
        a = np.arctan2(L2 * np.sin(q[:, 1]), L1 + L2 * np.cos(q[:, 1])); m = r.random(N) < .5; q = np.where(m[:, None], np.c_[q[:, 0] + 2 * a, -q[:, 1]], q)
    return p, q
test = direct(np.c_[r.uniform(.1, 1.5, 1000), r.uniform(.5, 2.3, 1000)]); norm = lambda p: (p - .25) / .25
err = lambda n: 1000 * np.linalg.norm(direct(n(norm(test))) - test, axis=1)
def bilan(nom, n): e = err(n); print(f"{nom:42s} médiane {np.median(e):6.1f} mm, 95 % sous {np.percentile(e, 95):6.1f} mm")

p, q = tirer(2); n = Reseau([2, 64, 64, 2]).apprendre(norm(p), q, 6000, 3e-3, 128); bilan("exemples avec les deux coudes mélangés", n)
p, q = tirer(1); n = Reseau([2, 64, 64, 2]).apprendre(norm(p), q, 6000, 3e-3, 128); bilan("un seul coude", n)
# Mieux : punir l'erreur de POSITION, en propageant à travers le modèle du bras
for t in range(6000):
    i = r.integers(0, N, 128); s = n(norm(p[i])); e = direct(s) - p[i]; n.pas(n.arriere(np.einsum("ij,ijk->ik", e, jac(s)) * 2 / 128), 1e-3 * .5 ** (t / 1500))
bilan("puis coût sur la position du bout du bras", n)
def newton(p, q, k):
    for _ in range(k): J = jac(q); q = q - np.linalg.solve(J, (direct(q) - p)[..., None])[..., 0]
    return q
e = 1000 * np.linalg.norm(direct(newton(test, n(norm(test)), 1)) - test, axis=1); print(f"{'réseau, puis un pas de Newton':42s} médiane {np.median(e):6.4f} mm, 95 % sous {np.percentile(e, 95):6.3f} mm")
e = 1000 * np.linalg.norm(direct(newton(test, np.tile([.8, 1.4], (1000, 1)), 1)) - test, axis=1); print(f"{'un pas de Newton seul, départ fixe':42s} médiane {np.median(e):6.1f} mm")
loin = np.array([[.9, .2]]); print(f"point hors de portée (0,92 m) : le réseau répond {np.degrees(n(norm(loin))[0]).round()} degrés, sans prévenir")
