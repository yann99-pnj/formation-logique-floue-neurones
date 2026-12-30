import numpy as np
from reseau import Reseau
f = lambda x: np.sin(3 * x) * np.exp(-x * x / 3) + .3 * x
r = np.random.default_rng(0); x = r.uniform(-2, 2, (200, 1)); y = f(x) + r.normal(0, .08, x.shape); T = np.linspace(-2, 2, 401)[:, None]; loin = np.linspace(3, 5, 50)[:, None]
print("neurones   poids   erreur sur [-2, 2]")
for n in (2, 4, 8, 32):
    e = [np.sqrt(np.mean((Reseau([1, n, n, 1], graine=g).apprendre(x, y, 4000)(T) - f(T)) ** 2)) for g in range(3)]; print(f"{n:5d} {n * n + 4 * n + 1:9d}      {np.median(e):.3f}")
net = Reseau([1, 32, 32, 1]).apprendre(x, y, 4000); print(f"\nhors du domaine appris, entre 3 et 5 : erreur {np.sqrt(np.mean((net(loin) - f(loin)) ** 2)):.2f}, contre {np.sqrt(np.mean((net(T) - f(T)) ** 2)):.3f} dedans")
p = r.uniform(-2, 2, (12, 1)); q = f(p) + r.normal(0, .15, p.shape)
for l2 in (0, 1e-3): n = Reseau([1, 50, 50, 1]).apprendre(p, q, 6000, 5e-3, 12, l2); print(f"12 exemples bruités, régularisation {l2:<6g}: erreur sur les exemples {np.sqrt(np.mean((n(p) - q) ** 2)):.3f}, ailleurs {np.sqrt(np.mean((n(T) - f(T)) ** 2)):.3f}")
