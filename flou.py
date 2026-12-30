"""Un contrôleur flou complet : fuzzification, règles, agrégation, défuzzification. NumPy seulement."""
from math import prod
import numpy as np

def tri(x, a, b, c):                                     # triangle ; a = b ou b = c donne un bord droit
    if np.ndim(x) == 0: return max(0.0, min((x - a) / (b - a) if b > a and x < b else 1.0, (c - x) / (c - b) if c > b and x > b else 1.0))
    x = np.asarray(x, float); g = np.where(x < b, (x - a) / (b - a) if b > a else 1.0, 1.0); d = np.where(x > b, (c - x) / (c - b) if c > b else 1.0, 1.0)
    return np.clip(np.minimum(g, d), 0, 1)

def partition(noms, centres):
    """Triangles qui se croisent à 0,5 : leur somme vaut toujours 1. Les deux extrêmes sont prolongés."""
    c = list(centres); n = len(c)
    def f(i): return lambda x: tri(min(max(x, c[0]), c[-1]) if np.ndim(x) == 0 else np.clip(x, c[0], c[-1]), c[max(i - 1, 0)], c[i], c[min(i + 1, n - 1)])
    return {nom: f(i) for i, nom in enumerate(noms)}

class Mamdani:
    def __init__(self, entrees, sortie, bornes, regles):
        """entrees : {nom: partition}. regles : ({variable: étiquette, ...}, étiquette de sortie)."""
        self.e, self.r = entrees, regles; self.y = np.linspace(*bornes, 401); self.ms = {k: f(self.y) for k, f in sortie.items()}
    def degres(self, **v):
        m = {n: {k: float(f(v[n])) for k, f in p.items()} for n, p in self.e.items()}                        # fuzzification, une seule fois
        return [min(m[n][k] for n, k in si.items()) for si, _ in self.r]                                     # ET = minimum
    def __call__(self, **v):
        total = np.zeros_like(self.y)
        for d, (_, alors) in zip(self.degres(**v), self.r): total = np.maximum(total, np.minimum(d, self.ms[alors]))   # OU = maximum
        return float((self.y * total).sum() / total.sum()) if total.sum() else 0.0                       # centre de gravité

class Sugeno:
    def __init__(self, entrees, regles): self.e, self.r = entrees, regles                                 # conclusion : un nombre, ou une fonction
    def __call__(self, **v):
        m = {n: {k: float(f(v[n])) for k, f in p.items()} for n, p in self.e.items()}
        w = [prod(m[n][k] for n, k in si.items()) for si, _ in self.r]; z = [c(**v) if callable(c) else c for _, c in self.r]
        return float(np.dot(w, z) / sum(w)) if sum(w) else 0.0
