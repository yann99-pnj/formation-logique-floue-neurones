import time
import numpy as np
from flou import Sugeno, partition

# Approcher sin(x) avec 5 règles : « si x est proche de c, alors y = droite tangente en c »
c = np.linspace(0, 2 * np.pi, 5); noms = [f"r{i}" for i in range(5)]; X = partition(noms, c); x = np.linspace(0, 2 * np.pi, 400)
const = Sugeno(dict(x=X), [(dict(x=n), np.sin(k)) for n, k in zip(noms, c)])
droites = Sugeno(dict(x=X), [(dict(x=n), lambda x, k=k: np.sin(k) + np.cos(k) * (x - k)) for n, k in zip(noms, c)])
def moindres_carres():                                   # apprendre les conclusions à partir d'exemples
    W = np.array([X[n](x) for n in noms]).T; A = np.hstack([W, W * x[:, None]]); p = np.linalg.lstsq(A, np.sin(x), rcond=None)[0]; return A @ p
for n, y in (("conclusions constantes", [const(x=v) for v in x]), ("conclusions droites (tangentes)", [droites(x=v) for v in x]), ("droites apprises sur exemples", moindres_carres())):
    print(f"{n:33s} erreur maximale {np.abs(y - np.sin(x)).max():.3f}")
