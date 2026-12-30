import numpy as np
from reseau import Reseau

print("à la main : x = 1, poids w1 = 0,5 et w2 = 2, activation tanh, cible 0")
w1, w2, x, y = .5, 2., 1., 0.; h = np.tanh(w1 * x); s = w2 * h
print(f"  aller  : h = {h:.4f}, s = {s:.4f}, coût = {(s - y) ** 2:.4f}")
ds = 2 * (s - y); print(f"  retour : dJ/ds = {ds:.4f}, dJ/dw2 = {ds * h:.4f}, dJ/dw1 = {ds * w2 * (1 - h * h) * x:.4f}")

r = np.random.default_rng(1); X, Y = r.normal(size=(5, 3)), r.normal(size=(5, 2)); net = Reseau([3, 6, 4, 2]); cout = lambda: ((net(X) - Y) ** 2).sum()
g = net.arriere(2 * (net(X) - Y)); pire = 0
for p, d in zip(net.W + net.b, g):                       # comparer à la définition de la dérivée, poids par poids
    for i in np.ndindex(p.shape):
        p[i] += 1e-5; a = cout(); p[i] -= 2e-5; b = cout(); p[i] += 1e-5; pire = max(pire, abs((a - b) / 2e-5 - d[i]))
print(f"\nvérification numérique sur {sum(p.size for p in net.W + net.b)} poids : écart maximal {pire:.0e}")

print("\n30 couches tanh : que devient le gradient en remontant de la dernière à la première ?")
for nom, k in (("poids initiaux deux fois trop petits", .5), ("bien choisis, variance 1/n", 1.), ("deux fois trop grands", 2.)):
    n = Reseau([10] + [20] * 30 + [1]); n.W = [w * k for w in n.W]; n(r.normal(size=(50, 10))); gr = n.arriere(np.ones((50, 1)))
    print(f"  {nom:37s} rapport {np.abs(gr[31]).mean() / np.abs(gr[60]).mean():.1e}, neurones saturés {100 * np.mean(np.abs(n.a[15]) > .95):3.0f} %")
