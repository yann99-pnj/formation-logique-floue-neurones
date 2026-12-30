import numpy as np
from flou import partition

T = partition(["froid", "tiède", "chaud"], [10, 20, 30])
print("température  froid  tiède  chaud  somme")
for t in (5, 14, 20, 23, 28): m = [float(T[k](t)) for k in T]; print(f"{t:8d} °C  " + "  ".join(f"{x:5.2f}" for x in m) + f"  {sum(m):5.2f}")
a, b = float(T["tiède"](23)), float(T["chaud"](23))
print(f"\nà 23 °C : tiède ET chaud = min = {min(a, b):.1f} ; tiède OU chaud = max = {max(a, b):.1f} ; PAS tiède = {1 - a:.1f}")
print(f"tiède ET PAS tiède = {min(a, 1 - a):.1f} : ni 0, ni absurde. Le tiers exclu n'existe plus.")
