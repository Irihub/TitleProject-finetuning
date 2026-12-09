"""Python client for ft_eval_server_<task> (see cpp/eval_server.cpp).

The server is started once and kept alive. Each request evaluates a batch of
candidates on common episode seeds (baseSeed + e), in parallel with OpenMP.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FT_ROOT = Path(__file__).resolve().parents[2]          # .../finetuning
WANN_ROOT = FT_ROOT.parent / "og-wann-cpp"
BUILD_DIR = FT_ROOT / "build"


def load_network_registry(path: Path | None = None) -> dict:
    path = path or FT_ROOT / "configs" / "networks.json"
    reg = json.loads(Path(path).read_text())
    return {k: v for k, v in reg.items() if not k.startswith("_")}


# Torres's phase-3 layout: one network per (rank = hyper-parameter configuration, seed = WANN training seed).
NET_TEMPLATE = "log/full_p3_{run_key}/rank{rank:02d}_seed{seed:02d}_best.out"
OVERRIDE_TEMPLATE = "screening_full/{run_key}/p3_configs/rank{rank:02d}_seed{seed:02d}.json"


def network_paths(run_key: str, rank: int, seed: int, entry: dict | None = None) -> dict:
    """net / override / wi of one phase-3 network (paths relative to og-wann-cpp)."""
    e = entry or {}
    fmt = {"run_key": run_key, "rank": int(rank), "seed": int(seed)}
    net = e.get("net_template", NET_TEMPLATE).format(**fmt)
    override = e.get("override_template", OVERRIDE_TEMPLATE).format(**fmt)
    wi_file = WANN_ROOT / (net[:-len(".out")] + ".wi" if net.endswith(".out") else net + ".wi")
    wi = int(wi_file.read_text().split()[0])
    return {"net": net, "override": override, "wi": wi}


def list_phase3_networks(run_key: str, entry: dict | None = None) -> list[tuple[int, int]]:
    """Every (rank, seed) with a .out, a .wi and an override config."""
    import re
    out = []
    for p in sorted((WANN_ROOT / "log" / f"full_p3_{run_key}").glob("rank*_seed*_best.out")):
        m = re.fullmatch(r"rank(\d+)_seed(\d+)_best\.out", p.name)
        if not m:
            continue
        r, s = int(m.group(1)), int(m.group(2))
        try:
            paths = network_paths(run_key, r, s, entry)
        except (FileNotFoundError, ValueError, IndexError):
            continue
        if (WANN_ROOT / paths["override"]).exists():
            out.append((r, s))
    return out


def resolve_network(task: str, net_seed: int | None = None, registry: dict | None = None) -> dict:
    """The registry entry of `task`; with `net_seed`, the network of that WANN seed within the
    selected rank (`rank` in configs/networks.json, written by tools/select_networks.py)."""
    reg = dict((registry or load_network_registry())[task])
    if net_seed is None:
        return reg
    if "rank" not in reg:
        raise SystemExit(f"configs/networks.json has no 'rank' for {task}: run python/tools/select_networks.py --write")
    return {**reg, **network_paths(reg["run_key"], reg["rank"], net_seed, reg), "net_seed": int(net_seed)}


def check_shared_weight(task: str, reg: dict, srv) -> None:
    """Guard against a mismatched og-wann-cpp build. The server maps the network's .wi index to a
    weight through the task's compiled WEIGHT_VALS. If that list differs from the one the selection
    was run with (2026-12-01: mullo's acrobot list was {0.5,1,2,3,5,8} instead of {0.5,...,3}), the
    network silently runs at the wrong shared weight. configs/selection/<task>.csv records the weight
    each (rank, seed) had at selection; refuse to run if the server disagrees."""
    import csv
    p = FT_ROOT / "configs" / "selection" / f"{task}.csv"
    if not p.exists() or "rank" not in reg or "net_seed" not in reg:
        return
    for row in csv.DictReader(p.open()):
        if int(row["rank"]) == int(reg["rank"]) and int(row["seed"]) == int(reg["net_seed"]):
            expected = float(row["shared_weight"])
            if abs(float(srv.shared_weight) - expected) > 1e-9:
                raise RuntimeError(
                    f"{task} rank {reg['rank']} seed {reg['net_seed']}: the server gives shared weight "
                    f"{srv.shared_weight} (.wi index {reg.get('wi')}, WEIGHT_VALS {srv.weight_vals.tolist()}), "
                    f"but network selection used {expected}. The og-wann-cpp sources this build was "
                    f"compiled from differ from the selection's; check Snn*Task.cpp WEIGHT_VALS and rebuild.")
            return


def merged_override(override: str | None, weight_vals) -> str:
    """A copy of `override` (relative to og-wann-cpp) with alg_weight_vals = weight_vals added, written
    under finetuning/configs/overrides/<run_key>/. Used for networks evolved with a shared-weight list
    that is no longer the task's compiled WEIGHT_VALS (acrobot *_discrete: {0.5,1,1.5,2,2.5,3}, changed in
    og-wann-cpp on 2026-11-23). og-wann-cpp honours alg_weight_vals at run time, so nothing there changes.
    Returns the absolute path of the copy."""
    d = json.loads((WANN_ROOT / override).read_text()) if override else {}
    d["alg_weight_vals"] = [float(x) for x in weight_vals]
    rel = Path(override) if override else Path("none") / "none.json"
    run_key = rel.parent.parent.name if rel.parent.name == "p3_configs" else rel.parent.name
    out = FT_ROOT / "configs" / "overrides" / run_key / rel.name
    text = json.dumps(d, indent=2) + "\n"
    if not out.exists() or out.read_text() != text:
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(f".tmp{os.getpid()}")       # many runs start at once: write atomically
        tmp.write_text(text)
        os.replace(tmp, out)
    return str(out)


DEFAULT_THREADS = 8


def resolve_threads(threads: int | None) -> int:
    """How many OpenMP threads ONE evaluation server uses: explicit `threads`,
    else $FT_THREADS, else DEFAULT_THREADS. It deliberately ignores OpenMP's own
    default (all hardware threads, 576 on mullo)."""
    if threads:
        return int(threads)
    if os.environ.get("FT_THREADS"):
        return int(os.environ["FT_THREADS"])
    return DEFAULT_THREADS


@dataclass
class EvalStats:
    episodes: int = 0
    wall_seconds: float = 0.0       # time spent inside the server's episode loop
    requests: int = 0
    history: list = field(default_factory=list)   # (episodes, seconds) per request
    bm_steps: float = 0.0           # M3: env steps replayed by BM requests
    bm_seconds: float = 0.0


class EvalServer:
    """One persistent evaluation server for one (task, network, config)."""

    def __init__(self, task: str, net: str, base: str, override: str | None = None,
                 wi: int | None = None, threads: int | None = None,
                 binary: Path | None = None, weight_vals=None):
        binary = Path(binary) if binary else BUILD_DIR / f"ft_eval_server_{task}"
        if not binary.exists():
            raise FileNotFoundError(f"{binary} not found. Build first: cmake -B build && cmake --build build")
        if weight_vals:                                   # registry "weight_vals": the family's own list
            override = merged_override(override, weight_vals)
        cmd = [str(binary), "-f", net, "-d", base]
        if override:
            cmd += ["-p", override]
        if wi is not None:
            cmd += ["-w", str(wi)]
        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = str(resolve_threads(threads))
        self._proc = subprocess.Popen(cmd, cwd=WANN_ROOT, stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, text=True, bufsize=1, env=env)
        first = self._proc.stdout.readline()
        if not first:
            raise RuntimeError(f"server exited at start-up: {' '.join(cmd)}")
        self.info = json.loads(first)
        self.n_conn: int = self.info["n_conn"]
        self.conns = np.array(self.info["conns"], dtype=int).reshape(-1, 3)  # src, dst, exc
        self.weight_vals = np.array(self.info["weight_vals"], dtype=float)
        self.shared_weight = self.info["shared_weight"]
        self.threads = self.info["threads"]
        if weight_vals and not np.allclose(self.weight_vals, np.asarray(weight_vals, dtype=float)):
            self.close()
            raise RuntimeError(f"server ignored alg_weight_vals: it reports {self.weight_vals.tolist()}, "
                               f"expected {list(weight_vals)} (rebuild against og-wann-cpp >= 2026-11-26)")
        self.stats = EvalStats()

    @classmethod
    def from_registry(cls, task: str, threads: int | None = None, registry: dict | None = None,
                      net_seed: int | None = None):
        reg = resolve_network(task, net_seed, registry)
        srv = cls(task, reg["net"], reg["base"], reg.get("override"), reg.get("wi"), threads,
                  weight_vals=reg.get("weight_vals"))
        if net_seed is not None:
            try:
                check_shared_weight(task, reg, srv)
            except Exception:
                srv.close()
                raise
        return srv

    # ------------------------------------------------------------------ core
    def _request(self, header: str, payload: list[str], n_cand: int, n_eps: int):
        self._proc.stdin.write(header + "\n" + "".join(p + "\n" for p in payload))
        self._proc.stdin.flush()
        shaped = np.empty((n_cand, n_eps))
        orig = np.empty((n_cand, n_eps))
        for c in range(n_cand):
            line = self._proc.stdout.readline()
            if not line or line.startswith("ERR"):
                raise RuntimeError(f"server error: {line.strip() or 'EOF'}")
            vals = np.array(line.split(), dtype=float)
            shaped[c], orig[c] = vals[:n_eps], vals[n_eps:]
        ok = self._proc.stdout.readline().split()
        if not ok or ok[0] != "OK":
            raise RuntimeError(f"protocol error: {ok}")
        secs, eps = float(ok[1]), int(ok[2])
        self.stats.episodes += eps
        self.stats.wall_seconds += secs
        self.stats.requests += 1
        self.stats.history.append((eps, secs))
        return shaped, orig

    def per_synapse(self, mags: np.ndarray, n_eps: int, base_seed: int):
        """mags: (n_cand, n_conn) magnitudes in server connection order.
        Returns (shaped, original), each of shape (n_cand, n_eps)."""
        mags = np.atleast_2d(np.asarray(mags, dtype=float))
        if mags.shape[1] != self.n_conn:
            raise ValueError(f"expected {self.n_conn} magnitudes, got {mags.shape[1]}")
        payload = [" ".join(repr(float(v)) for v in row) for row in mags]
        return self._request(f"PS {len(mags)} {n_eps} {base_seed}", payload, len(mags), n_eps)

    def shared(self, weights, n_eps: int, base_seed: int):
        """Shared-weight evaluation (the WANN's own mode) for each weight in `weights`."""
        w = np.atleast_1d(np.asarray(weights, dtype=float))
        return self._request(f"SW {len(w)} {n_eps} {base_seed}",
                             [" ".join(repr(float(v)) for v in w)], len(w), n_eps)

    # ------------------------------------------------------- M3 behaviour API
    def record(self, slot: int, mags: np.ndarray, n_eps: int, base_seed: int) -> dict:
        """Record the reference network `mags` (n_conn,) on episodes base_seed..+n_eps-1
        into server slot `slot`. Raises if the recorder's episode rewards differ
        from evalEpisodesPerSynapse() on the same seeds (i.e. the copied episode
        loop has drifted from og-wann-cpp's)."""
        mags = np.asarray(mags, dtype=float).ravel()
        if mags.size != self.n_conn:
            raise ValueError(f"expected {self.n_conn} magnitudes, got {mags.size}")
        self._proc.stdin.write(f"REC {slot} {n_eps} {base_seed}\n" + " ".join(repr(float(v)) for v in mags) + "\n")
        self._proc.stdin.flush()
        rows = []
        for _ in range(2):
            line = self._proc.stdout.readline()
            if not line or line.startswith("ERR"):
                raise RuntimeError(f"server error: {line.strip() or 'EOF'}")
            rows.append(np.array(line.split(), dtype=float))
        ok = self._proc.stdout.readline().split()
        if not ok or ok[0] != "OK":
            raise RuntimeError(f"protocol error: {ok}")
        rec, ref = rows
        if not np.array_equal(rec, ref):
            raise RuntimeError("recorder drift: recorded episode rewards differ from evalEpisodesPerSynapse:\n"
                               f"  recorder {rec}\n  original {ref}")
        self.stats.episodes += 2 * n_eps
        self.stats.wall_seconds += float(ok[1])
        return {"shaped": rec[:n_eps], "orig": rec[n_eps:], "n_steps": int(ok[2]), "seconds": float(ok[1])}

    BM_FIELDS = ("n_steps", "act_mismatch", "act_l1", "count_l1", "first_l1")

    def behaviour(self, slot: int, mags: np.ndarray) -> np.ndarray:
        """Behaviour mismatch of each candidate (rows of `mags`) against the
        reference recorded in `slot`. Returns (n_cand, 5) with columns BM_FIELDS."""
        mags = np.atleast_2d(np.asarray(mags, dtype=float))
        if mags.shape[1] != self.n_conn:
            raise ValueError(f"expected {self.n_conn} magnitudes, got {mags.shape[1]}")
        payload = "".join(" ".join(repr(float(v)) for v in row) + "\n" for row in mags)
        self._proc.stdin.write(f"BM {slot} {len(mags)}\n" + payload)
        self._proc.stdin.flush()
        out = np.empty((len(mags), 5))
        for c in range(len(mags)):
            line = self._proc.stdout.readline()
            if not line or line.startswith("ERR"):
                raise RuntimeError(f"server error: {line.strip() or 'EOF'}")
            out[c] = np.array(line.split(), dtype=float)
        ok = self._proc.stdout.readline().split()
        if not ok or ok[0] != "OK":
            raise RuntimeError(f"protocol error: {ok}")
        self.stats.bm_steps += float(ok[2])
        self.stats.bm_seconds += float(ok[1])
        return out

    def close(self):
        if self._proc.poll() is None:
            try:
                self._proc.stdin.write("QUIT\n")
                self._proc.stdin.flush()
                self._proc.wait(timeout=10)
            except Exception:
                self._proc.kill()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def episodes_per_second(self) -> float:
        return self.stats.episodes / self.stats.wall_seconds if self.stats.wall_seconds else float("nan")


class Timer:
    def __init__(self):
        self.t0 = time.perf_counter()

    def __call__(self) -> float:
        return time.perf_counter() - self.t0
