"""Ask/tell evolution strategies. All engines MINIMISE a loss (use loss = -reward).

Why not call pypop7 directly: its optimisers evaluate offspring one at a time
inside iterate(), which serialises the episodes. Here, a whole generation is one
batch on the C++ server. We also need to choose the episode seeds of each
generation ourselves, so every candidate in a generation shares the same seeds.

Engines:
  cmaes  full-covariance CMA-ES, from the `cmaes` package (Nomura & Shibata). This is the reference.
  r1es   R1-ES (Li & Zhang 2018), a rank-one covariance.
  rmes   Rm-ES (Li & Zhang 2018), m rank-one evolution paths. It is the base for SLR-ES.

R1-ES and Rm-ES are ports of PyPop7 (pypop7/optimizers/es/r1es.py and rmes.py,
Apache-2.0, Evolutionary-Intelligence/pypop) to ask/tell form. Defaults,
recombination weights and the rank-based success rule (RSR) follow that code.
TODO: run a numerical check against pypop7 on a noiseless test function before
reporting results.

  slres  SLR-ES (Li, Wu, Zhang & Cai 2025), implemented from the paper's
         Algorithm 1 and Table 1 (no public code exists). See SLRESEngine.
  slres_paired  SLR-ES with OUR paired success rule for noisy objectives:
         SLRESEngine(paired=True). The previous top-mu are re-evaluated on the
         current seeds before the success rule compares them (+mu evaluations
         per generation).
"""
from __future__ import annotations

import numpy as np


def default_popsize(n: int) -> int:
    return 4 + int(3 * np.log(n))


def _pypop_weights(lam: int, mu: int):
    w_base = np.log((lam + 1.0) / 2.0)
    w = np.log(np.arange(mu) + 1.0)
    w = (w_base - w) / (mu * w_base - np.sum(w))
    return w, 1.0 / np.sum(w ** 2)


class Engine:
    name = "base"
    lam: int
    mean: np.ndarray
    sigma: float

    def ask(self) -> np.ndarray:            # (lam, n)
        raise NotImplementedError

    def tell(self, X: np.ndarray, loss: np.ndarray, loss_center: float | None = None) -> None:
        """loss_center = loss of the current mean on the same seeds. Rm-ES uses it at
        generation 0 to initialise the RSR reference, as pypop7 does with y = f(mean)."""
        raise NotImplementedError

    def state(self) -> dict:
        return {"sigma": float(self.sigma)}


class CMAESEngine(Engine):
    name = "cmaes"

    def __init__(self, x0, sigma0, popsize=None, seed=0, lower=None, upper=None):
        from cmaes import CMA
        n = len(x0)
        self.lam = popsize or default_popsize(n)
        bounds = None
        if lower is not None and upper is not None:
            bounds = np.column_stack([np.full(n, lower), np.full(n, upper)])
        self._opt = CMA(mean=np.asarray(x0, float), sigma=float(sigma0), bounds=bounds,
                        population_size=self.lam, seed=seed)

    @property
    def mean(self):
        return np.array(self._opt._mean)

    @property
    def sigma(self):
        return float(self._opt._sigma)

    def ask(self):
        return np.array([self._opt.ask() for _ in range(self.lam)])

    def tell(self, X, loss, loss_center=None):
        self._opt.tell([(x, float(l)) for x, l in zip(X, loss)])

    def state(self):
        C = self._opt._C
        ev = np.linalg.eigvalsh(C)
        return {"sigma": self.sigma, "cond_C": float(ev[-1] / max(ev[0], 1e-300))}


class RmESEngine(Engine):
    """Rm-ES. With n_paths=1 and r1=True it is R1-ES (single path p, no path archive)."""

    def __init__(self, x0, sigma0, popsize=None, seed=0, n_paths=2, generation_gap=None,
                 r1=False, c_cov=None, c=None, c_s=0.3, q_star=0.3, d_sigma=1.0,
                 random_ties=False):
        n = len(x0)
        self.random_ties = random_ties
        self.name = "r1es" if r1 else "rmes"
        self.n = n
        self.r1 = r1
        self.rng = np.random.default_rng(seed)
        self.lam = popsize or default_popsize(n)
        self.mu = self.lam // 2
        self.w, self.mu_eff = _pypop_weights(self.lam, self.mu)
        self.c_cov = c_cov if c_cov is not None else 1.0 / (3.0 * np.sqrt(n) + 5.0)
        self.c = c if c is not None else 2.0 / (n + 7.0)
        self.c_s, self.q_star, self.d_sigma = c_s, q_star, d_sigma
        self.mean = np.asarray(x0, float).copy()
        self.sigma = float(sigma0)
        self.p = np.zeros(n)
        self.s = 0.0
        self._p2 = np.sqrt(self.c * (2.0 - self.c) * self.mu_eff)
        self._rr = np.arange(2 * self.mu) + 1
        self.m = n_paths
        self.T = generation_gap if generation_gap is not None else n
        self.mp = np.zeros((self.m, n))
        self.t_hat = np.zeros(self.m)
        self._a = np.sqrt(1.0 - self.c_cov)
        self._a_m = self._a ** self.m
        self._b = np.sqrt(self.c_cov)
        self.y_bak = None
        self.gen = 0
        self._Z = self._R = None

    def ask(self):
        Z = self.rng.standard_normal((self.lam, self.n))
        if self.r1:
            R = self.rng.standard_normal(self.lam)
            X = self.mean + self.sigma * (self._a * Z + self._b * R[:, None] * self.p)
        else:
            # Draw order: z, then r_1..r_m for each offspring (as in pypop7).
            R = self.rng.standard_normal((self.lam, self.m))
            powers = self._a ** (self.m - np.arange(1, self.m + 1))          # a^(m-i)
            sum_p = (R * powers) @ self.mp                                   # (lam, n)
            X = self.mean + self.sigma * (self._a_m * Z + self._b * sum_p)
        return X

    def tell(self, X, loss, loss_center=None):
        loss = np.asarray(loss, float)
        if self.y_bak is None:
            if loss_center is None:
                raise ValueError("first tell() needs loss_center (loss of the mean)")
            self.y_bak = np.full(self.lam, float(loss_center))
        if self.random_ties:
            order_all = np.lexsort((self.rng.random(len(loss)), loss))
        else:
            order_all = np.argsort(loss)
        order = order_all[: self.mu]
        y = loss[order_all]
        new_mean = self.w @ X[order]
        self.p = (1.0 - self.c) * self.p + self._p2 * (new_mean - self.mean) / self.sigma
        # Rank-based success rule: does this generation's top-mu beat the last one's?
        # With np.argsort (pypop7), ties rank the PREVIOUS generation first, so a
        # plateau (bit-identical episodes) reads as "no success" and sigma shrinks
        # to 0. random_ties=True breaks ties at random instead.
        both = np.hstack((self.y_bak[: self.mu], y[: self.mu]))
        if self.random_ties:
            r = np.lexsort((self.rng.random(len(both)), both))
        else:
            r = np.argsort(both)
        rr = self._rr[r < self.mu] - self._rr[r >= self.mu]
        q = self.w @ rr / self.mu
        self.s = (1.0 - self.c_s) * self.s + self.c_s * (q - self.q_star)
        self.sigma *= np.exp(self.s / self.d_sigma)
        self.mean = new_mean
        self.y_bak = y
        self.gen += 1
        if not self.r1:
            diffs = np.diff(self.t_hat)
            i_ap = int(np.argmin(diffs)) + 1 if len(diffs) else 0
            if (len(diffs) and np.min(diffs) > self.T) or self.gen < self.m:
                i_ap = 0
            for i in range(i_ap, self.m - 1):
                self.mp[i], self.t_hat[i] = self.mp[i + 1], self.t_hat[i + 1]
            self.mp[-1], self.t_hat[-1] = self.p, self.gen

    def state(self):
        return {"sigma": float(self.sigma), "s": float(self.s), "p_norm": float(np.linalg.norm(self.p))}


class SLRESEngine(Engine):
    """SLR-ES (Li, Wu, Zhang & Cai 2025, Swarm Evol. Comput. 92:101828), Algorithm 1 + Table 1.

    C = (1-c1)^2 D^2 + c1 p p^T + c1(1-c1) v_i v_i^T per offspring (eq. 8):
    a diagonal D, the current evolution path p, and m stored past paths V.
    Offspring i uses stored direction v_(i mod m); with the defaults m = lambda.
    Choices where the paper is silent (documented, not from the paper):
      * generation 0 has no previous population for the success rule. We use
        the mean's loss on the same seeds (loss_center) as the "previous"
        top-mu, as pypop7 does for Rm-ES. Without it, sigma isn't updated at t=0.
      * the IPOPd restart (sec. 3.4) is not implemented: we fine-tune locally
        from M0 and don't want restarts away from it.

    paired=True (OUR modification for noisy objectives; not in the paper):
      The success rule (eq. 17-19) compares the current top-mu with the
      previous top-mu. With fresh episode seeds every generation, those two
      sets were evaluated on DIFFERENT episodes, so the comparison is dominated
      by seed luck: E[q] ~ 0 < q* and sigma collapses. With paired=True the
      previous top-mu SOLUTIONS are re-evaluated on the current generation's
      seeds (paired_ask() returns them), and the rule compares both sets on the
      same episodes. Cost: +mu evaluations per generation (~ +50 %). The mean,
      p, D and V updates are unchanged. On a noiseless objective this is
      identical to the original (re-evaluation returns the same values).
    """
    name = "slres"

    def __init__(self, x0, sigma0, popsize=None, seed=0, n_dirs=None, T=None,
                 c_s=0.3, q_star=0.3, d_sigma=1.0, c=None, c1=None, paired=False):
        n = len(x0)
        self.paired = bool(paired)
        if self.paired:
            self.name = "slres_paired"
        self.X_prev = None                                        # previous top-mu solutions
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.lam = popsize or default_popsize(n)                  # 4 + floor(3 ln n)
        self.mu = self.lam // 2
        i = np.arange(1, self.mu + 1)
        w = np.log(self.mu + 0.5) - np.log(i)                     # eq. 11
        self.w = w / w.sum()
        self.mu_w = 1.0 / np.sum(self.w ** 2)
        self.c = c if c is not None else self.mu_w / (n + 2.0 * self.mu_w)
        self.c1 = c1 if c1 is not None else 1.0 / (3.0 * np.sqrt(n) + 5.0)
        self.m = n_dirs or default_popsize(n)                     # 4 + floor(3 ln n)
        self.T = T or n
        self.c_s, self.q_star, self.d_sigma = c_s, q_star, d_sigma
        self.a0 = 1.0 - self.c1                                   # eq. 7
        self.a1 = np.sqrt(self.c1)
        self.a2 = np.sqrt(self.c1 * (1.0 - self.c1))
        self.mean = np.asarray(x0, float).copy()
        self.sigma = float(sigma0)
        self.p = np.zeros(n)
        self.D = np.ones(n)
        self.V = np.zeros((self.m, n))
        self.s = q_star                                           # Alg. 1 line 2
        self.t = 0
        self.y_prev = None

    def ask(self):
        Z = self.rng.standard_normal((self.lam, self.n))
        r1 = self.rng.standard_normal(self.lam)
        r2 = self.rng.standard_normal(self.lam)
        Vi = self.V[np.arange(self.lam) % self.m]
        Y = self.a0 * self.D * Z + self.a1 * r1[:, None] * self.p + self.a2 * r2[:, None] * Vi
        return self.mean + self.sigma * Y                         # eq. 6, 9

    def paired_ask(self):
        """paired=True: the previous top-mu solutions, to be re-evaluated on the
        current seeds and passed to tell(..., loss_prev_now=...). None at t=0."""
        return self.X_prev.copy() if (self.paired and self.X_prev is not None) else None

    def tell(self, X, loss, loss_center=None, loss_prev_now=None):
        loss = np.asarray(loss, float)
        order = np.argsort(loss, kind="stable")
        sel = order[: self.mu]
        cur = loss[sel]                                           # top-mu, sorted
        new_mean = self.w @ X[sel]                                # eq. 10
        self.p = ((1.0 - self.c) * self.p + np.sqrt(self.c * (2.0 - self.c)) * np.sqrt(self.mu_w)
                  * (new_mean - self.mean) / self.sigma)          # eq. 12
        u = self.p / self.D                                       # eq. 13
        self.D = np.sqrt((1.0 - self.c1) * self.D ** 2 + self.c1 * u ** 2)   # eq. 14
        if self.t % self.T == 0:                                  # eq. 15-16
            self.V[:-1] = self.V[1:]
            self.V[-1] = self.p
        prev = self.y_prev
        if self.paired and self.y_prev is not None:
            if loss_prev_now is None:
                raise ValueError("slres paired=True: tell() needs loss_prev_now (see paired_ask())")
            prev = np.sort(np.asarray(loss_prev_now, float))      # same seeds as `cur`
        if prev is None and loss_center is not None:
            prev = np.full(self.mu, float(loss_center))
        if prev is not None:
            # eq. 17-19. "<=" counts, so exact ties count for both sides and cancel.
            R_t = (cur[None, :] <= prev[:, None]).sum(axis=1)     # current that beat prev i
            R_t1 = (prev[None, :] <= cur[:, None]).sum(axis=1)    # prev that beat current i
            q = self.w @ (R_t - R_t1) / self.mu
            self.s = (1.0 - self.c_s) * self.s + self.c_s * (q - self.q_star)   # eq. 20
            self.sigma *= np.exp(self.s / self.d_sigma)           # eq. 21
        self.y_prev = cur
        self.X_prev = X[sel].copy()
        self.mean = new_mean
        self.t += 1

    def state(self):
        return {"sigma": float(self.sigma), "s": float(self.s),
                "D_min": float(self.D.min()), "D_max": float(self.D.max())}


def make_engine(name: str, x0, sigma0, popsize=None, seed=0, **kw) -> Engine:
    if name == "cmaes":
        return CMAESEngine(x0, sigma0, popsize, seed, kw.get("lower"), kw.get("upper"))
    rt = bool(kw.get("random_ties", False))
    if name == "rmes":
        return RmESEngine(x0, sigma0, popsize, seed, random_ties=rt)
    if name == "r1es":
        return RmESEngine(x0, sigma0, popsize, seed, n_paths=1, r1=True, random_ties=rt)
    if name == "slres":
        return SLRESEngine(x0, sigma0, popsize, seed, q_star=kw.get("q_star", 0.3))
    if name == "slres_paired":
        return SLRESEngine(x0, sigma0, popsize, seed, paired=True, q_star=kw.get("q_star", 0.3))
    raise ValueError(f"unknown engine {name}")
