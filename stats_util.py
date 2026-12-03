"""Мини-статистика без scipy: t Уэлча и перестановочный p для разности медиан/средних."""
import numpy as np
def welch_t(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b) + 1e-18)
def perm_p(a, b, stat="median", n=20000, seed=0):
    """Двусторонний перестановочный p для разности медиан (или средних)."""
    a, b = np.asarray(a, float), np.asarray(b, float); f = np.median if stat == "median" else np.mean
    obs = abs(f(a) - f(b)); x = np.r_[a, b]; rng = np.random.default_rng(seed); k = 0
    for _ in range(n):
        rng.shuffle(x); k += abs(f(x[:len(a)]) - f(x[len(a):])) >= obs - 1e-12
    return (k + 1) / (n + 1)
