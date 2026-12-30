"""Vitesse d'un robot selon la distance de l'obstacle et l'adhérence du sol, calcul détaillé."""
from flou import Mamdani, partition

regul = Mamdani(dict(dist=partition(["près", "moyen", "loin"], [0.2, 1.0, 2.0]), sol=partition(["glissant", "sec"], [0.2, 0.8])),
    partition(["arrêt", "lent", "vite"], [0, 0.5, 1.0]), (0, 1),
    [(dict(dist="près"), "arrêt"), (dict(dist="moyen", sol="glissant"), "arrêt"), (dict(dist="moyen", sol="sec"), "lent"),
     (dict(dist="loin", sol="glissant"), "lent"), (dict(dist="loin", sol="sec"), "vite")])
d, s = 1.3, 0.6
print(f"distance {d} m, adhérence {s}")
for (si, alors), w in zip(regul.r, regul.degres(dist=d, sol=s)): print(f"  si {' et '.join(f'{k} {v}' for k, v in si.items()):28s} alors {alors:6s} degré {w:.2f}")
print(f"vitesse : {regul(dist=d, sol=s):.2f} m/s")
print("\nvitesse selon la distance, sol sec puis glissant")
for d in (0.1, 0.5, 1.0, 1.5, 2.0, 5.0): print(f"  {d:3.1f} m : {regul(dist=d, sol=.8):.2f}   {regul(dist=d, sol=.2):.2f}")

# Le centre de gravité n'atteint jamais 0 : le robot avance encore à 10 cm du mur !
from flou import Sugeno
nombre = {"arrêt": 0.0, "lent": 0.5, "vite": 1.0}; mieux = Sugeno(regul.e, [(si, nombre[a]) for si, a in regul.r])
print("\nmêmes règles, conclusions remplacées par des nombres (sol sec) :", "  ".join(f"{d} m : {mieux(dist=d, sol=.8):.2f}" for d in (0.1, 0.5, 1.0, 1.5, 2.0)))
