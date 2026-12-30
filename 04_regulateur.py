"""Deux usages du flou en commande : une table de règles, et un réglage qui s'adapte (cuve conique)."""
import numpy as np
from flou import Sugeno, partition

N5 = ["NG", "NP", "Z", "PP", "PG"]; val = dict(zip(N5, (-1, -.5, 0, .5, 1)))
# 1. La table se lit comme une phrase : « écart positif grand, et il augmente encore : pousser à fond »
TABLE = ["NG NG NG NP Z", "NG NG NP Z PP", "NG NP Z PP PG", "NP Z PP PG PG", "Z PP PG PG PG"]
P = partition(N5, (-1, -.25, 0, .25, 1))
F = Sugeno(dict(e=P, d=P), [(dict(e=a, d=b), val[TABLE[i].split()[j]]) for i, a in enumerate(N5) for j, b in enumerate(N5)])
print("commande selon l'écart (lignes) et sa variation (colonnes)")
for e in (-1, -.5, -.1, 0, .1, .5, 1): print("  " + " ".join(f"{F(e=e, d=d):+.2f}" for d in (-1, -.5, -.1, 0, .1, .5, 1)))

# 2. Une cuve conique : en bas, un litre change tout ; en haut, il ne change presque rien
TI = 250                                                 # temps intégral, le même pour les deux
aire = lambda h: np.pi * (.4 * h + .05) ** 2
def remplir(gain, depart, cible, T=900, dt=.05):
    h, q, i = depart, .003 * np.sqrt(depart), .003 * np.sqrt(depart); t5 = 0; pic = -9
    for k in range(int(T / dt)):
        e = cible - h; Kp = gain(h); v = Kp * e + i; u = np.clip(v, 0, .02); i += dt * Kp / TI * e * (u == v)
        q += dt * (u - q) / 10                           # la vanne met 10 s à répondre
        h = max(.01, h + dt * (q - .003 * np.sqrt(h)) / aire(h)); pic = max(pic, h)
        if abs(h - cible) > .05 * abs(cible - depart): t5 = k * dt
    return 100 * max(0, pic - cible) / (cible - depart), t5
fixe = lambda h: .05
regles = Sugeno(dict(h=partition(["bas", "milieu", "haut"], [.2, 1, 1.8])), [(dict(h="bas"), .018), (dict(h="milieu"), .05), (dict(h="haut"), .11)])
adapte = lambda h: regles(h=h)
print(f"\n{'niveau':16s}{'PI fixe':>24s}{'PI réglé par 3 règles':>26s}")
for a, b in ((.2, .3), (.95, 1.05), (1.6, 1.7)):
    x, y = remplir(fixe, a, b), remplir(adapte, a, b); print(f"{a:.2f} → {b:.2f} m   " + "   ".join(f"dépasse {d:3.0f} %, {t:4.0f} s" for d, t in (x, y)))
