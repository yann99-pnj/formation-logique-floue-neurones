"""Garer un camion en marche arrière, avec 35 règles écrites en français (d'après l'exemple célèbre de Bart Kosko)."""
import numpy as np
from flou import Sugeno, partition

X = partition(["gauche", "un peu à gauche", "centre", "un peu à droite", "droite"], [10, 38, 50, 62, 90])
PHI = partition(["RB", "RU", "RV", "VE", "LV", "LU", "LB"], [-45, 10, 62, 90, 118, 170, 225])          # 90° : l'arrière vers le quai
ANGLE = dict(NG=-30, NM=-15, NP=-6, Z=0, PP=6, PM=15, PG=30)                                            # braquage, en degrés
TABLE = dict(RB="PP PM PM PG PG", RU="NP PP PM PG PG", RV="NM NP PP PM PG", VE="NM NM Z PM PM", LV="NG NM NP PP PM", LU="NG NG NM NP PP", LB="NG NG NM NM NP")
chauffeur = Sugeno(dict(x=X, phi=PHI), [(dict(x=a, phi=b), ANGLE[t]) for b, l in TABLE.items() for a, t in zip(X, l.split())])

def reculer(x, y, phi, b=2.5, bruit=0, r=None):
    """Un pas = un mètre en arrière. b : distance entre les essieux. S'arrête au quai (y = 100)."""
    route = [(x, y)]
    for _ in range(300):
        mx, mp = (x + r.normal(0, bruit), phi + r.normal(0, 2 * bruit)) if bruit else (x, phi)
        phi += np.degrees(np.tan(np.radians(chauffeur(x=mx, phi=mp))) / b); phi = (phi + 90) % 360 - 90
        x += np.cos(np.radians(phi)); y += np.sin(np.radians(phi)); route.append((x, y))
        if y >= 100: break
    return x, y, phi, route
juste = lambda x, y, phi: y >= 100 and abs(x - 50) < 1.5 and abs(phi - 90) < 5

if __name__ == "__main__":
    for d in ((20, 20, 30), (80, 30, -30), (50, 10, 270), (30, 40, 220)):
        x, y, p, route = reculer(*d); print(f"départ x={d[0]}, y={d[1]}, angle {d[2]:4d}° → arrivée x={x:.2f}, angle {p:.1f}°, {len(route) - 1} m")
    r = np.random.default_rng(0)
    for y0 in (10, 30, 50, 70):
        D = [(r.uniform(5, 95), y0, r.uniform(-90, 270)) for _ in range(300)]; print(f"départs au hasard à {100 - y0} m du quai : {100 * np.mean([juste(*reculer(*d)[:3]) for d in D]):.0f} % bien garés")
    D = [(r.uniform(5, 95), 10, r.uniform(-90, 270)) for _ in range(300)]; print(f"avec des capteurs bruités (0,5 m et 1°) : {100 * np.mean([juste(*reculer(*d, bruit=.5, r=r)[:3]) for d in D]):.0f} %")
    print("une règle à la fois retirée, réussite depuis 90 m :"); base = chauffeur.r[:]; res = []
    for i in range(35): chauffeur.r = base[:i] + base[i + 1:]; res.append((np.mean([juste(*reculer(*d)[:3]) for d in D[:60]]), base[i][0]))
    chauffeur.r = base; res.sort(key=lambda t: t[0])
    for s, k in res[:3]: print(f"  {100 * s:3.0f} % sans « {k['x']}, {k['phi']} »")
    print(f"  {sum(s > .95 for s, _ in res)} règles sur 35 peuvent disparaître sans presque rien changer")
