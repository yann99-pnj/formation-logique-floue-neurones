"""Neuro-flou : apprendre le frottement d'un moteur avec des règles lisibles, puis le compenser."""
import numpy as np
fr = lambda w: np.tanh(w / .05) * (.6 + .5 * np.exp(-(w / .4) ** 2)) + .12 * w                          # frottement vrai (N.m), inconnu du programme
r = np.random.default_rng(0); w = r.uniform(-4, 4, 400); y = fr(w) + r.normal(0, .06, w.shape)

class Anfis:
    """Règles « si la vitesse est proche de c, alors frottement = p.w + q ». On apprend c, la largeur, p et q."""
    def __init__(s, n): s.c = np.linspace(-1, 1, n) ** 3 * 4; s.l = np.maximum(np.gradient(s.c), .08) * .7; s.p = s.q = np.zeros(n)
    def poids(s, w): g = np.exp(-((w[:, None] - s.c) / s.l) ** 2 / 2) + 1e-12; return g / g.sum(1, keepdims=True), g
    def __call__(s, w): w = np.atleast_1d(w).astype(float); a = s.poids(w)[0]; return a @ s.q + (a @ s.p) * w
    def apprendre(s, w, y, tours):
        for k in range(tours):
            a = s.poids(w)[0]; A = np.hstack([a * w[:, None], a]); n = len(s.c); t = np.linalg.solve(A.T @ A + 1e-3 * np.eye(2 * n), A.T @ y); s.p, s.q = t[:n], t[n:]      # conclusions : moindres carrés
            z = w[:, None] * s.p + s.q; f = (a * z).sum(1); e = f - y                                    # prémisses : descente de gradient
            d = (e[:, None] * a * (z - f[:, None])); u = (w[:, None] - s.c) / s.l; pas = .02
            s.c = s.c - pas * (d * u / s.l).mean(0) * s.l ** 2 * 50; s.l = np.maximum(s.l * np.exp(-pas * (d * u ** 2).mean(0) * 50), .03)
        return s
g = np.linspace(-4, 4, 801); eqm = lambda f: np.sqrt(np.mean((f(g) - fr(g)) ** 2))
k = np.linalg.lstsq(np.c_[np.sign(w), w], y, rcond=None)[0]; coulomb = lambda w: k[0] * np.sign(w) + k[1] * w
print(f"erreur du modèle classique (sec + visqueux) : {eqm(coulomb):.3f} N.m")
for t in (1, 300): print(f"neuro-flou à 7 règles, {t:3d} tour(s)          : {eqm(Anfis(7).apprendre(w, y, t)):.3f} N.m")
m = Anfis(7).apprendre(w, y, 300)
print("\nles règles apprises se lisent :"); [print(f"  si w est proche de {c:+.2f} (± {l:.2f}) alors frottement = {p:+.2f} w {q:+.2f}") for c, l, p, q in sorted(zip(m.c, m.l, m.p, m.q))]

def suivre(comp, T=8.0, dt=.001):                        # suivre une sinusoïde lente : le moteur s'arrête et repart sans cesse
    J, th, v, err = .02, 0., .5, []
    for i in range(int(T / dt)):
        t = i * dt; c, cv, ca = .5 * np.sin(t), .5 * np.cos(t), -.5 * np.sin(t)
        u = 8 * (c - th) + .6 * (cv - v) + J * ca + (comp(cv) if comp else 0); v += dt * (u - fr(v)) / J; th += dt * v; err.append(c - th)
    return np.degrees(np.sqrt(np.mean(np.square(err[2000:])))), np.degrees(np.abs(err[2000:]).max())
for n, c in (("PD seul", None), ("PD + modèle classique", coulomb), ("PD + neuro-flou", lambda v: float(m(v)[0]))): a, b = suivre(c); print(f"{n:24s} erreur moyenne {a:.2f}°, maximale {b:.2f}°")
