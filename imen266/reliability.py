"""Structure functions and system reliability (Chapter 9).

Used by the Ch.9 notebooks (CP14 structure functions / minimal paths and cuts /
reliability and bounds, CP15 system lifetime / failure rate / IFRA / expected
lifetime) and HW6. Dependency-light: numpy + scipy.

Conventions
-----------
* Components are labelled ``1, ..., n`` as on the slides; a state vector is
  ``x = (x_1, ..., x_n)`` with ``x_i = 1`` if component ``i`` functions and 0
  otherwise. Arrays are 0-based internally: column ``i-1`` belongs to
  component ``i``. Minimal path / cut sets are reported as sorted tuples of
  labels.
* ``p`` is a scalar (all components equally reliable) or a vector
  ``(p_1, ..., p_n)``; components are **independent** in every analytic
  function of this module (that is the hypothesis of ``r(p) = E[phi(X)]``).
* A survival function is a callable ``sf(t) = P(T > t)`` (preferably one that
  accepts numpy arrays; a function written with ``math.exp`` or ``if`` is
  evaluated point by point); a lifetime sampler is ``sampler(rng, size) ->
  ndarray`` (as in ``imen266.renewal`` / ``imen266.queueing``). Wherever a list
  of survival functions or of samplers is expected, a plain number is read as
  the rate of an exponential lifetime.
* The methods that work on minimal path / cut sets (``reliability`` with
  ``"pivot"``, ``"paths"``, ``"cuts"``; ``reliability_bounds``;
  ``system_lifetime``) need a MONOTONE structure function and say so if it is
  not; enumeration (``reliability(..., "enumerate")``, ``ifra_check``,
  ``system_sf``) works for any 0/1 function.
* Exact computations enumerate the ``2^n`` state vectors, so they are meant
  for the small systems of the course (``n <= 20`` is enforced; the class
  examples have ``n <= 12``). Monte Carlo has no such limit.

Public API
----------
StructureFunction                 phi as an object: phi(x), truth table, monotone?, relevant components,
                                  path / cut vectors, minimal path / cut sets, dual, phi(1_i, x) / phi(0_i, x)
series(n), parallel(n), k_out_of_n(k, n), bridge()      the systems of the slides
from_min_paths(paths, n), from_min_cuts(cuts, n), from_function(fn, n)
from_graph(edges, s, t)           two-terminal network with components on the EDGES (labels may repeat)
from_node_graph(links, s, t)      two-terminal network with components on the NODES
in_series(phi1, phi2, ...), in_parallel(...)            blocks written on the same components (may share them)
reliability(phi, p, method)       r(p) = E[phi(X)]: "enumerate" | "pivot" | "paths" | "cuts"
reliability_polynomial(phi)       coefficients of r(p) when all p_i = p
multilinear(phi), format_multilinear(phi, symbol)       phi (and r) as a multilinear polynomial: x_i^2 = x_i
reliability_bounds(phi, p)        inclusion-exclusion bounds (minimal paths / minimal cuts) and the
                                  minimal-cut / minimal-path product bounds, next to the exact value
reliability_mc(phi, p, n, rng)    Monte-Carlo estimate with standard error
system_lifetime(phi, T)           system lifetime from component lifetimes: max over paths of the min
simulate_lifetimes(phi, samplers, n, rng)
system_sf(phi, sfs, t)            survival function of the system: r(Fbar_1(t), ..., Fbar_n(t))
system_lifetime_cdf(phi, sfs, t)  1 - system_sf
expected_lifetime(phi, sfs)       E[T] = integral of the survival function
failure_rate(sf, t), cumulative_hazard(sf, t)           lambda(t) = f/Fbar and Lambda(t) = -log Fbar(t)
weibull_sf(t, lam, alpha), weibull_rate(t, lam, alpha)
sample_from_cumhazard(Lam, n, rng, t_max)               lifetimes with a given cumulative hazard
ifra_check(phi, p, alpha)         the two sides of r(p^alpha) >= r(p)^alpha
parallel_upper_bound(sfs)         min over c of c + sum_i int_c^inf P(X_i > t) dt   (and the optimal c*)
expected_max_exponential(rates)   exact E[max X_i] for independent exponentials
"""
from __future__ import annotations
import itertools
import math
import numpy as np

__all__ = ["StructureFunction", "series", "parallel", "k_out_of_n", "bridge",
           "from_min_paths", "from_min_cuts", "from_function", "from_graph", "from_node_graph",
           "in_series", "in_parallel",
           "reliability", "reliability_polynomial", "multilinear", "format_multilinear",
           "reliability_bounds", "reliability_mc",
           "system_lifetime", "simulate_lifetimes", "system_sf", "system_lifetime_cdf",
           "expected_lifetime", "failure_rate", "cumulative_hazard", "weibull_sf", "weibull_rate",
           "sample_from_cumhazard", "ifra_check", "parallel_upper_bound", "expected_max_exponential"]

N_MAX = 20          # exact methods enumerate 2^n states


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _all_states(n: int) -> np.ndarray:
    """All 2^n state vectors as a (2^n, n) 0/1 array; row k is the binary expansion of k
    with component 1 as the most significant bit (so the rows are in dictionary order)."""
    if n > N_MAX:
        raise ValueError(f"exact enumeration needs n <= {N_MAX} (got n = {n}); use reliability_mc")
    k = np.arange(2 ** n, dtype=np.int64)[:, None]
    return ((k >> np.arange(n - 1, -1, -1)) & 1).astype(np.int8)


def _minimal(sets) -> list:
    """Keep the inclusion-minimal sets (no other set is a proper subset); sorted by (size, labels)."""
    sets = sorted({frozenset(s) for s in sets}, key=lambda s: (len(s), sorted(s)))
    keep = []
    for s in sets:
        if not any(k <= s for k in keep):
            keep.append(s)
    return keep


def _as_p(p, n: int) -> np.ndarray:
    """Component reliabilities as an array of shape (n,) or (m, n)."""
    p = np.asarray(p, dtype=float)
    if p.ndim == 0:
        p = np.full(n, float(p))
    if p.shape[-1] != n:
        raise ValueError(f"p must be a scalar or have {n} entries per row (got shape {p.shape})")
    if np.any(p < -1e-12) or np.any(p > 1 + 1e-12):
        raise ValueError("component reliabilities must lie in [0, 1]")
    return np.clip(p, 0.0, 1.0)


def _label_sets(sets, n, what):
    """Sets of component labels as sorted tuples, and n; labels must be integers in 1..n."""
    try:
        raw = [list(A) for A in sets]
        if any(int(i) != i for A in raw for i in A):
            raise ValueError
        sets = [tuple(sorted({int(i) for i in A})) for A in raw]
    except (TypeError, ValueError):
        raise ValueError(f"give a list of {what} sets, each a set of integer component labels, "
                         f"e.g. [{{1, 2}}, {{3}}]") from None
    labels = [i for A in sets for i in A]
    n = int(n if n is not None else max(labels, default=0))
    if labels and (min(labels) < 1 or max(labels) > n):
        bad = min(labels) if min(labels) < 1 else max(labels)
        raise ValueError(f"component labels run from 1 to n = {n} (as on the slides); got the label {bad}")
    return sets, n


# ----------------------------------------------------------------------------
# the structure function
# ----------------------------------------------------------------------------
class StructureFunction:
    """A binary structure function ``phi`` of ``n`` components (labels 1..n).

    Build it with one of the constructors ``from_function`` (any Python function of a
    0/1 vector), ``from_min_paths`` / ``from_min_cuts`` (lists of component sets) or
    ``from_truth_table``; or use the ready-made ``series(n)``, ``parallel(n)``,
    ``k_out_of_n(k, n)``, ``bridge()``, ``from_graph(...)``, ``from_node_graph(...)``.

    >>> phi = from_min_paths([{1, 2, 3}, {1, 2, 4}])          # the Example of the slides
    >>> phi([1, 1, 0, 1]), phi.min_cut_sets()
    (1, [(1,), (2,), (3, 4)])
    """

    def __init__(self, n: int, table: np.ndarray, name: str | None = None):
        table = np.asarray(table).astype(np.int8).ravel()
        if table.size != 2 ** n:
            raise ValueError("the truth table must have 2^n entries")
        if not np.isin(table, (0, 1)).all():
            raise ValueError("phi takes the values 0 and 1 only")
        self.n = int(n)
        self._table = table
        self.name = name or f"structure function of {n} components"
        self._paths = None
        self._cuts = None

    # ---- constructors ------------------------------------------------------
    @classmethod
    def from_function(cls, fn, n: int, name: str | None = None) -> "StructureFunction":
        """``fn(x)`` takes one state vector (length-n sequence of 0/1) and returns 0/1 (or bool).
        Any other value (2, None, ...) is an error: a structure function is 0/1-valued."""
        vals = []
        for row in _all_states(n):
            x = tuple(int(v) for v in row)
            v = fn(x)
            if not (isinstance(v, (bool, int, float, np.integer, np.floating, np.bool_)) and (v == 0 or v == 1)):
                raise ValueError(f"a structure function returns 0 or 1; got {v!r} for x = {x}")
            vals.append(int(v))
        return cls(n, vals, name)

    @classmethod
    def from_truth_table(cls, table, name: str | None = None) -> "StructureFunction":
        """``table[k]`` = phi of the k-th state in dictionary order (component 1 = leading bit)."""
        table = np.asarray(table).ravel()
        n = int(round(math.log2(table.size)))
        return cls(n, table, name)

    @classmethod
    def from_min_paths(cls, paths, n: int | None = None, name: str | None = None) -> "StructureFunction":
        """phi(x) = 1 iff all components of at least one path set function:
        phi = 1 - prod_j (1 - prod_{i in A_j} x_i) = max_j min_{i in A_j} x_i."""
        paths, n = _label_sets(paths, n, "path")
        X = _all_states(n)
        val = np.zeros(len(X), dtype=np.int8)
        for A in paths:
            val |= X[:, [i - 1 for i in A]].all(axis=1).astype(np.int8) if A else np.int8(1)
        return cls(n, val, name)

    @classmethod
    def from_min_cuts(cls, cuts, n: int | None = None, name: str | None = None) -> "StructureFunction":
        """phi(x) = 1 iff every cut set contains at least one functioning component:
        phi = prod_j (1 - prod_{i in C_j} (1 - x_i)) = min_j max_{i in C_j} x_i."""
        cuts, n = _label_sets(cuts, n, "cut")
        X = _all_states(n)
        val = np.ones(len(X), dtype=np.int8)
        for C in cuts:
            val &= X[:, [i - 1 for i in C]].any(axis=1).astype(np.int8) if C else np.int8(0)
        return cls(n, val, name)

    # ---- evaluation --------------------------------------------------------
    def phi(self, x):
        """phi(x) for one state vector (returns an int) or for the rows of a 2-D 0/1 array."""
        x = np.asarray(x)
        if x.shape[-1] != self.n:
            raise ValueError(f"state vectors need {self.n} entries (got shape {x.shape})")
        if not np.isin(x, (0, 1)).all():
            raise ValueError("state vectors contain 0s and 1s only")
        idx = (x.astype(np.int64) << np.arange(self.n - 1, -1, -1)).sum(axis=-1)
        out = self._table[idx]
        return int(out) if np.ndim(out) == 0 else out

    __call__ = phi

    def states(self) -> np.ndarray:
        """All 2^n state vectors, one per row (dictionary order)."""
        return _all_states(self.n)

    def truth_table(self):
        """(states, values): the 2^n state vectors and phi of each."""
        return self.states(), self._table.copy()

    # ---- properties --------------------------------------------------------
    def is_monotone(self) -> bool:
        """True iff x <= y componentwise implies phi(x) <= phi(y) (switching a component on never hurts)."""
        t = self._table.reshape((2,) * self.n) if self.n else self._table
        for i in range(self.n):
            lo, hi = np.take(t, 0, axis=i), np.take(t, 1, axis=i)
            if (lo > hi).any():
                return False
        return True

    def relevant(self) -> list:
        """Labels of the components that matter: phi(1_i, x) != phi(0_i, x) for some x."""
        t = self._table.reshape((2,) * self.n) if self.n else self._table
        return [i + 1 for i in range(self.n) if (np.take(t, 0, axis=i) != np.take(t, 1, axis=i)).any()]

    def is_coherent(self) -> bool:
        """Monotone and every component relevant."""
        return self.is_monotone() and len(self.relevant()) == self.n

    def path_vectors(self) -> np.ndarray:
        """The state vectors with phi(x) = 1."""
        return self.states()[self._table == 1]

    def cut_vectors(self) -> np.ndarray:
        """The state vectors with phi(x) = 0."""
        return self.states()[self._table == 0]

    def min_path_vectors(self) -> np.ndarray:
        """Path vectors x such that phi(y) = 0 for every y < x."""
        P = self.min_path_sets()
        out = np.zeros((len(P), self.n), dtype=np.int8)
        for j, A in enumerate(P):
            out[j, [i - 1 for i in A]] = 1
        return out

    def min_cut_vectors(self) -> np.ndarray:
        """Cut vectors x such that phi(y) = 1 for every y > x."""
        C = self.min_cut_sets()
        out = np.ones((len(C), self.n), dtype=np.int8)
        for j, S in enumerate(C):
            out[j, [i - 1 for i in S]] = 0
        return out

    def min_path_sets(self) -> list:
        """Minimal path sets: minimal sets of components whose functioning makes the system function."""
        if self._paths is None:
            sets = [frozenset(int(i) + 1 for i in np.flatnonzero(x)) for x in self.path_vectors()]
            self._paths = [tuple(sorted(s)) for s in _minimal(sets)]
        return list(self._paths)

    def min_cut_sets(self) -> list:
        """Minimal cut sets: minimal sets of components whose failure makes the system fail."""
        if self._cuts is None:
            sets = [frozenset(int(i) + 1 for i in np.flatnonzero(x == 0)) for x in self.cut_vectors()]
            self._cuts = [tuple(sorted(s)) for s in _minimal(sets)]
        return list(self._cuts)

    def dual(self) -> "StructureFunction":
        """phi^D(x) = 1 - phi(1 - x): the minimal path sets of the dual are the minimal cut sets of phi."""
        return StructureFunction(self.n, 1 - self._table[::-1], f"dual of ({self.name})")

    def fix(self, i: int, value: int) -> "StructureFunction":
        """phi(1_i, x) (value = 1) or phi(0_i, x) (value = 0), still written as a function of all n
        components (component i has become irrelevant). The pivotal decomposition is
        phi(x) = x_i phi(1_i, x) + (1 - x_i) phi(0_i, x)."""
        if not 1 <= i <= self.n:
            raise ValueError(f"component label must be in 1..{self.n}")
        X = self.states().copy()
        X[:, i - 1] = int(value)
        return StructureFunction(self.n, self.phi(X), f"({self.name}) with x_{i} = {int(value)}")

    def reliability(self, p, method: str = "enumerate"):
        return reliability(self, p, method)

    def __repr__(self):
        return f"<StructureFunction n={self.n}: {self.name}>"


# ----------------------------------------------------------------------------
# the systems of the slides
# ----------------------------------------------------------------------------
def from_function(fn, n: int, name: str | None = None) -> StructureFunction:
    return StructureFunction.from_function(fn, n, name)


def from_min_paths(paths, n: int | None = None, name: str | None = None) -> StructureFunction:
    return StructureFunction.from_min_paths(paths, n, name)


def from_min_cuts(cuts, n: int | None = None, name: str | None = None) -> StructureFunction:
    return StructureFunction.from_min_cuts(cuts, n, name)


def series(n: int) -> StructureFunction:
    """Functions iff all n components function: phi = prod x_i = min x_i."""
    return from_min_paths([range(1, n + 1)], n, f"series system of {n}")


def parallel(n: int) -> StructureFunction:
    """Functions iff at least one component functions: phi = 1 - prod (1 - x_i) = max x_i."""
    return from_min_paths([[i] for i in range(1, n + 1)], n, f"parallel system of {n}")


def k_out_of_n(k: int, n: int) -> StructureFunction:
    """Functions iff at least k of the n components function (k = n: series, k = 1: parallel)."""
    if not 1 <= k <= n:
        raise ValueError("need 1 <= k <= n")
    X = _all_states(n)
    return StructureFunction(n, (X.sum(axis=1) >= k).astype(np.int8), f"{k}-out-of-{n} system")


def bridge() -> StructureFunction:
    """The five-component bridge of the slides: 1, 2 on the left, 4, 5 on the right, 3 in the middle.
    Minimal path sets {1,4}, {2,5}, {1,3,5}, {2,3,4}; minimal cut sets {1,2}, {4,5}, {1,3,5}, {2,3,4}."""
    return from_min_paths([(1, 4), (2, 5), (1, 3, 5), (2, 3, 4)], 5, "bridge system")


def in_series(*systems: StructureFunction) -> StructureFunction:
    """Systems on the SAME component labels connected in series: phi = phi_1 * phi_2 * ... (AND).
    The blocks may share components (then their reliabilities do NOT simply multiply)."""
    n = systems[0].n
    if any(g.n != n for g in systems):
        raise ValueError("all blocks must be written on the same n components")
    t = systems[0]._table.copy()
    for g in systems[1:]:
        t &= g._table
    return StructureFunction(n, t, "blocks in series")


def in_parallel(*systems: StructureFunction) -> StructureFunction:
    """Systems on the SAME component labels connected in parallel: phi = 1 - prod (1 - phi_k) (OR)."""
    n = systems[0].n
    if any(g.n != n for g in systems):
        raise ValueError("all blocks must be written on the same n components")
    t = systems[0]._table.copy()
    for g in systems[1:]:
        t |= g._table
    return StructureFunction(n, t, "blocks in parallel")


def _simple_paths(adj, s, t):
    """All simple s-t paths of an undirected multigraph; adj[u] = list of (v, tag). Yields lists of tags."""
    stack = [(s, {s}, [])]
    while stack:
        u, seen, tags = stack.pop()
        if u == t:
            yield tags
            continue
        for v, tag in adj.get(u, ()):
            if v not in seen:
                stack.append((v, seen | {v}, tags + [tag]))


def from_graph(edges, s, t, n: int | None = None, name: str | None = None) -> StructureFunction:
    """Two-terminal reliability network with the components on the EDGES.

    ``edges`` is a list of ``(u, v, component)``: an undirected link between the nodes
    ``u`` and ``v`` that carries component ``component`` (an integer label), or ``None``
    for a perfect wire. The same label may appear on several edges (a replicated
    component, as in the "parallel of series" picture of a k-out-of-n system). The
    system functions iff the terminals ``s`` and ``t`` are joined by a route all of whose
    components function.

    >>> br = from_graph([("s", "a", 1), ("s", "b", 2), ("a", "b", 3), ("a", "t", 4), ("b", "t", 5)], "s", "t")
    >>> br.min_path_sets()
    [(1, 4), (2, 5), (1, 3, 5), (2, 3, 4)]
    """
    adj = {}
    for u, v, c in edges:
        adj.setdefault(u, []).append((v, c))
        adj.setdefault(v, []).append((u, c))
    sets = [frozenset(c for c in tags if c is not None) for tags in _simple_paths(adj, s, t)]
    if not sets:
        raise ValueError("the terminals are not connected")
    paths = _minimal(sets)
    labels = [c for _, _, c in edges if c is not None]
    if not labels:
        raise ValueError("no edge carries a component (all labels are None): there is nothing that can fail")
    try:
        n = int(n if n is not None else max(int(c) for c in labels))
    except (TypeError, ValueError):
        raise ValueError("the components on the edges are labelled by integers 1, 2, ..., n "
                         "(the NODES may have any names)") from None
    return from_min_paths(paths, n, name or "two-terminal network (components on edges)")


def from_node_graph(links, s, t, n: int | None = None, name: str | None = None) -> StructureFunction:
    """Two-terminal reliability network with the components on the NODES.

    ``links`` is a list of ``(u, v)``: perfect wires between the components ``u`` and
    ``v`` (integer labels). The signal enters at component ``s`` and leaves at component
    ``t`` (each may also be a list of entry / exit components). The system functions iff
    some route from an entry to an exit passes through functioning components only.

    >>> g = from_node_graph([(1, 2), (2, 3), (3, 5), (1, 4), (4, 5), (4, 3), (4, 7), (1, 6), (6, 7), (7, 5)], 1, 5)
    >>> g.min_path_sets()
    [(1, 4, 5), (1, 2, 3, 5), (1, 5, 6, 7)]
    """
    S = [s] if np.isscalar(s) else list(s)
    T = [t] if np.isscalar(t) else list(t)
    nodes = {u for l in links for u in l} | set(S) | set(T)
    if not all(isinstance(u, (int, np.integer)) and not isinstance(u, bool) and u >= 1 for u in nodes):
        raise ValueError("in from_node_graph the nodes ARE the components: label them 1, 2, ..., n "
                         "(for components on the links use from_graph)")
    adj = {}
    for u, v in links:
        adj.setdefault(u, []).append((v, v))
        adj.setdefault(v, []).append((u, u))
    sets = []
    for a in S:
        for b in T:
            if a == b:
                sets.append(frozenset([a]))
                continue
            for tags in _simple_paths(adj, a, b):
                sets.append(frozenset([a] + tags))
    if not sets:
        raise ValueError("the terminals are not connected")
    n = int(n if n is not None else max(nodes))
    return from_min_paths(_minimal(sets), n, name or "two-terminal network (components on nodes)")


# ----------------------------------------------------------------------------
# reliability of a system of independent components
# ----------------------------------------------------------------------------
def _enumerate(phi: StructureFunction, p: np.ndarray):
    """sum over path vectors of prod p_i^{x_i} (1-p_i)^{1-x_i}; p of shape (n,) or (m, n)."""
    X = phi.path_vectors().astype(bool)                     # (K, n)
    single = p.ndim == 1
    P = p[None, :] if single else p                         # (m, n)
    out = np.empty(len(P))
    step = max(1, 2_000_000 // max(1, X.size))              # keep the temporary (rows, K, n) array small
    for a in range(0, len(P), step):
        Q = P[a:a + step, None, :]                          # (rows, 1, n)
        out[a:a + step] = np.where(X[None, :, :], Q, 1.0 - Q).prod(axis=2).sum(axis=1)
    return float(out[0]) if single else out


def _pivot(paths, p):
    """Pivotal decomposition r = p_i r(1_i, p) + (1 - p_i) r(0_i, p), applied recursively to the
    minimal path sets (frozensets of the components that still have to be decided)."""
    if not paths:
        return 0.0                                           # no path can function any more
    if any(len(A) == 0 for A in paths):
        return 1.0                                           # one path already functions
    i = min(min(A) for A in paths)                           # pivot on the smallest undecided label
    up = _minimal([A - {i} for A in paths])                  # x_i = 1
    down = [A for A in paths if i not in A]                  # x_i = 0
    return p[i - 1] * _pivot(up, p) + (1.0 - p[i - 1]) * _pivot(down, p)


IE_MAX_SETS = 16    # full inclusion-exclusion sums 2^s - 1 terms over a family of s sets


def _need_monotone(phi: StructureFunction, who: str):
    if not phi.is_monotone():
        raise ValueError(f"{who} works on the minimal path / cut sets and needs a monotone system "
                         "(this structure function is not monotone); use reliability(phi, p) = enumeration")


def _incl_excl_terms(sets, q, depth: int | None = None):
    """S_k = sum over k-subsets of the family of prod_{i in union} q_i, for k = 1..depth
    (default: all levels, k = 1..len(sets))."""
    depth = len(sets) if depth is None else min(int(depth), len(sets))
    S = []
    for k in range(1, depth + 1):
        tot = 0.0
        for combo in itertools.combinations(sets, k):
            union = frozenset().union(*combo)
            tot += float(np.prod([q[i - 1] for i in union]))
        S.append(tot)
    return S


def _full_depth(sets, what):
    if len(sets) > IE_MAX_SETS:
        raise ValueError(f"full inclusion-exclusion over {len(sets)} minimal {what} sets is too long "
                         f"(limit {IE_MAX_SETS}); use method='enumerate' or 'pivot'")


def reliability(phi: StructureFunction, p, method: str = "enumerate"):
    """r(p) = P(phi(X) = 1) = E[phi(X)] for INDEPENDENT components with P(x_i = 1) = p_i.

    method = "enumerate": sum of the probabilities of the path vectors (p may be a matrix:
                          one row of component reliabilities per evaluation point);
             "pivot":     recursive pivotal decomposition on the minimal path sets;
             "paths":     inclusion-exclusion over the minimal path sets (all terms);
             "cuts":      1 - inclusion-exclusion over the minimal cut sets (all terms).
    For a monotone system all four agree; they differ only in the work they do. The last three
    are built on the minimal path / cut sets, which describe monotone systems only: for a
    non-monotone phi use "enumerate" (the others raise an error)."""
    p = _as_p(p, phi.n)
    if method == "enumerate":
        return _enumerate(phi, p)
    if method not in ("pivot", "paths", "cuts"):
        raise ValueError("method must be 'enumerate', 'pivot', 'paths' or 'cuts'")
    if p.ndim != 1:
        raise ValueError("a matrix of p-vectors is supported by method='enumerate' only")
    _need_monotone(phi, f"method='{method}'")
    if method == "pivot":
        return float(_pivot([frozenset(A) for A in phi.min_path_sets()], p))
    if method == "paths":
        A = phi.min_path_sets(); _full_depth(A, "path")
        S = _incl_excl_terms(A, p)
        return float(sum((-1) ** k * s for k, s in enumerate(S)))
    if method == "cuts":
        C = phi.min_cut_sets(); _full_depth(C, "cut")
        S = _incl_excl_terms(C, 1.0 - p)
        return float(1.0 - sum((-1) ** k * s for k, s in enumerate(S)))
    raise ValueError("method must be 'enumerate', 'pivot', 'paths' or 'cuts'")


def reliability_polynomial(phi: StructureFunction) -> np.ndarray:
    """Coefficients c_0, ..., c_n of r(p) = sum_k c_k p^k when all components have reliability p.
    (Bridge: [0, 0, 2, 2, -5, 2], i.e. r(p) = 2p^2 + 2p^3 - 5p^4 + 2p^5.)"""
    n = phi.n
    counts = np.bincount(phi.path_vectors().sum(axis=1), minlength=n + 1)   # N_k path vectors with k ones
    c = np.zeros(n + 1)
    for k, Nk in enumerate(counts):                          # N_k p^k (1-p)^(n-k)
        for j in range(n - k + 1):
            c[k + j] += Nk * math.comb(n - k, j) * (-1) ** j
    return np.rint(c).astype(int)


def multilinear(phi: StructureFunction) -> dict:
    """phi as a multilinear polynomial: phi(x) = sum_S c_S prod_{i in S} x_i (what is left of any
    algebraic expression of phi after x_i^2 = x_i). Returns {S (sorted tuple of labels): c_S} for
    the nonzero coefficients. For independent components the SAME coefficients give the
    reliability function: r(p) = sum_S c_S prod_{i in S} p_i."""
    n = phi.n
    c = phi._table.astype(np.int64).reshape((2,) * n) if n else phi._table.astype(np.int64)
    for i in range(n):                                       # Moebius inversion, one component at a time
        hi = [slice(None)] * n; lo = [slice(None)] * n
        hi[i], lo[i] = 1, 0
        c[tuple(hi)] -= c[tuple(lo)]
    out = {}
    for idx in zip(*np.nonzero(c)):
        S = tuple(i + 1 for i, b in enumerate(idx) if b)
        out[S] = int(c[idx])
    return dict(sorted(out.items(), key=lambda kv: (len(kv[0]), kv[0])))


def format_multilinear(phi: StructureFunction, symbol: str = "x") -> str:
    """The multilinear form as text, e.g. 'x1x2 + x1x3 + x2x3 - 2 x1x2x3' (use symbol='p' for r(p))."""
    terms = []
    for S, c in multilinear(phi).items():
        mono = "".join(f"{symbol}{i}" for i in S)
        body = str(abs(c)) if not S else (mono if abs(c) == 1 else f"{abs(c)} {mono}")
        terms.append(("- " if c < 0 else "+ ") + body)
    if not terms:
        return "0"
    txt = " ".join(terms)
    return txt[2:] if txt.startswith("+ ") else "-" + txt[2:]


def reliability_bounds(phi: StructureFunction, p, depth: int | None = None) -> dict:
    """Bounds on r(p) for independent components, next to the exact value.

    Inclusion-exclusion on the minimal path sets (E_j = "all components of A_j function",
    r = P(union E_j)): the partial sums S_1, S_1 - S_2, S_1 - S_2 + S_3, ... are alternately
    upper and lower bounds -- ``ie_paths``; the first two are ``upper_paths`` and
    ``lower_paths`` (the bounds of the slides; sharp when p is small).
    Inclusion-exclusion on the minimal cut sets (F_j = "all components of C_j are failed",
    1 - r = P(union F_j)): ``lower_cuts = 1 - T_1``, ``upper_cuts = 1 - T_1 + T_2``, ...
    -- ``ie_cuts`` (sharp when p is close to 1).
    Product bounds: ``product_lower = prod_j (1 - prod_{i in C_j}(1 - p_i))`` and
    ``product_upper = 1 - prod_j (1 - prod_{i in A_j} p_i)`` (always inside [0, 1]).
    ``depth`` = number of inclusion-exclusion levels to compute, at least 2 (default: all when
    the family has at most 16 sets, otherwise 3). Monotone systems only."""
    p = _as_p(p, phi.n)
    if p.ndim != 1:
        raise ValueError("p must be a scalar or one vector")
    if depth is not None and int(depth) < 2:
        raise ValueError("depth must be at least 2 (one level gives an upper bound from the path sets "
                         "and a lower bound from the cut sets, but not both bounds of either family)")
    _need_monotone(phi, "reliability_bounds")
    A, C = phi.min_path_sets(), phi.min_cut_sets()
    dA = depth if depth is not None else (None if len(A) <= IE_MAX_SETS else 3)
    dC = depth if depth is not None else (None if len(C) <= IE_MAX_SETS else 3)
    S = _incl_excl_terms(A, p, dA)
    T = _incl_excl_terms(C, 1.0 - p, dC)
    ie_paths = [float(v) for v in np.cumsum([(-1) ** k * s for k, s in enumerate(S)])] or [0.0]   # no path set: r = 0
    ie_cuts = [float(1.0 - v) for v in np.cumsum([(-1) ** k * t for k, t in enumerate(T)])] or [1.0]  # no cut set: r = 1
    prod_lower = float(np.prod([1.0 - np.prod([1.0 - p[i - 1] for i in c]) for c in C]))
    prod_upper = float(1.0 - np.prod([1.0 - np.prod([p[i - 1] for i in a]) for a in A]))
    return {"exact": _enumerate(phi, p),
            "upper_paths": ie_paths[0], "lower_paths": ie_paths[1] if len(ie_paths) > 1 else ie_paths[0],
            "lower_cuts": ie_cuts[0], "upper_cuts": ie_cuts[1] if len(ie_cuts) > 1 else ie_cuts[0],
            "ie_paths": ie_paths, "ie_cuts": ie_cuts, "S": S, "T": T,
            "product_lower": prod_lower, "product_upper": prod_upper}


def reliability_mc(phi: StructureFunction, p, n: int = 100_000, rng=None) -> dict:
    """Monte Carlo: draw n independent state vectors, return the fraction with phi = 1,
    its standard error and a 95 % interval."""
    rng = np.random.default_rng() if rng is None else rng
    p = _as_p(p, phi.n)
    X = (rng.random((n, phi.n)) < p).astype(np.int8)
    est = float(phi(X).mean())
    se = math.sqrt(max(est * (1 - est), 0.0) / n)
    return {"estimate": est, "se": se, "ci95": (est - 1.96 * se, est + 1.96 * se), "n": n}


# ----------------------------------------------------------------------------
# system life as a function of the components' lives
# ----------------------------------------------------------------------------
def _as_sampler(x):
    if callable(x):
        return x
    rate = float(x)
    return lambda rng, size: rng.exponential(1.0 / rate, size)


def _as_sf(x):
    """A survival function; a plain number is the rate of an exponential lifetime."""
    if callable(x):
        return x
    rate = float(x)
    return lambda t: np.exp(-rate * np.asarray(t, dtype=float))


def _as_sfs(sfs, n: int) -> list:
    if callable(sfs) or np.isscalar(sfs):
        return [_as_sf(sfs)] * n
    sfs = [_as_sf(s) for s in sfs]
    if len(sfs) != n:
        raise ValueError(f"need one survival function per component ({n})")
    return sfs


def _eval(fn, t: np.ndarray) -> np.ndarray:
    """fn at every point of the array t. Functions written for arrays are called once; a function
    written with math.exp, if/else, ... is called point by point."""
    try:
        v = np.asarray(fn(t), dtype=float)
        if v.shape != t.shape and v.size != 1:
            raise ValueError
        return v * np.ones_like(t)
    except (TypeError, ValueError):
        return np.array([float(fn(float(u))) for u in t.ravel()], dtype=float).reshape(t.shape)


def system_lifetime(phi: StructureFunction, T) -> np.ndarray:
    """System lifetime from component lifetimes: the system is up at time t iff some minimal
    path set has all its components up, so T_sys = max_j min_{i in A_j} T_i. ``T`` is one
    vector of n lifetimes or an (m, n) array (one row per replication)."""
    T = np.asarray(T, dtype=float)
    one = T.ndim == 1
    T2 = T[None, :] if one else T
    if T2.shape[1] != phi.n:
        raise ValueError(f"need {phi.n} lifetimes per row")
    _need_monotone(phi, "system_lifetime")
    out = np.zeros(len(T2))                                   # no path set (phi = 0): never up, lifetime 0
    for A in phi.min_path_sets():                             # an empty path set (phi = 1): never down
        out = np.maximum(out, T2[:, [i - 1 for i in A]].min(axis=1) if A else np.inf)
    return float(out[0]) if one else out


def simulate_lifetimes(phi: StructureFunction, samplers, n: int = 100_000, rng=None) -> dict:
    """Draw n independent replications of the component lifetimes (``samplers``: one sampler --
    or one exponential rate -- per component, or a single one for identical components) and
    return ``{"T": system lifetimes (n,), "components": lifetimes (n, n_components)}``."""
    rng = np.random.default_rng() if rng is None else rng
    if callable(samplers) or np.isscalar(samplers):
        samplers = [samplers] * phi.n
    if len(samplers) != phi.n:
        raise ValueError(f"need one sampler per component ({phi.n})")
    Tc = np.column_stack([_as_sampler(s)(rng, n) for s in samplers])
    return {"T": system_lifetime(phi, Tc), "components": Tc}


def system_sf(phi: StructureFunction, sfs, t):
    """Survival function of the system lifetime: Fbar(t) = r(Fbar_1(t), ..., Fbar_n(t))."""
    sfs = _as_sfs(sfs, phi.n)
    t_arr = np.atleast_1d(np.asarray(t, dtype=float))
    P = np.column_stack([np.clip(_eval(sf, t_arr), 0.0, 1.0) for sf in sfs])
    out = _enumerate(phi, P)
    return float(out[0]) if np.ndim(t) == 0 else out


def system_lifetime_cdf(phi: StructureFunction, sfs, t):
    """F(t) = P(system lifetime <= t) = 1 - r(Fbar_1(t), ..., Fbar_n(t))."""
    return 1.0 - system_sf(phi, sfs, t)


def expected_lifetime(phi: StructureFunction, sfs, upper: float = np.inf, **quad_kw) -> float:
    """E[system lifetime] = int_0^upper Fbar(t) dt (numerical quadrature). Give a finite ``upper``
    when the lifetimes are bounded (e.g. uniform) -- the integrand is 0 beyond it."""
    from scipy.integrate import quad
    quad_kw.setdefault("limit", 200)
    val, _ = quad(lambda u: system_sf(phi, sfs, u), 0.0, upper, **quad_kw)
    return float(val)


def cumulative_hazard(sf, t):
    """Lambda(t) = int_0^t lambda(s) ds = -log Fbar(t)."""
    t = np.asarray(t, dtype=float)
    with np.errstate(divide="ignore"):
        return -np.log(_eval(sf, np.atleast_1d(t)).reshape(t.shape))[()]


def failure_rate(sf, t, h: float = 1e-5):
    """Failure (hazard) rate lambda(t) = f(t) / Fbar(t) = -d/dt log Fbar(t), by a central difference
    (one-sided at t = 0). It is a difference quotient over a window of width 2h: where the rate
    is infinite (a DFR Weibull at t = 0) it returns a large finite number, not inf."""
    t = np.asarray(t, dtype=float)
    lo = np.maximum(t - h, 0.0)
    return (cumulative_hazard(sf, t + h) - cumulative_hazard(sf, lo)) / (t + h - lo)


def weibull_sf(t, lam: float = 1.0, alpha: float = 1.0):
    """Weibull survival function exp(-(lam t)^alpha) (the parametrisation of the slides)."""
    return np.exp(-(lam * np.asarray(t, dtype=float)) ** alpha)


def weibull_rate(t, lam: float = 1.0, alpha: float = 1.0):
    """Weibull failure rate alpha lam (lam t)^(alpha - 1): IFR for alpha > 1, CFR for alpha = 1
    (exponential), DFR for alpha < 1."""
    t = np.asarray(t, dtype=float)
    with np.errstate(divide="ignore"):
        return alpha * lam * (lam * t) ** (alpha - 1.0)


def sample_from_cumhazard(Lam, n: int, rng=None, t_max: float = 100.0, grid: int = 200_001) -> np.ndarray:
    """Lifetimes with cumulative hazard ``Lam(t)`` (increasing, Lam(0) = 0): T = Lam^{-1}(E) with
    E ~ exp(1), inverted on a grid of [0, t_max]. Values beyond t_max are clipped to t_max (with a
    warning), so choose t_max with Lam(t_max) large, e.g. >= 30."""
    rng = np.random.default_rng() if rng is None else rng
    ts = np.linspace(0.0, t_max, grid)
    L = _eval(Lam, ts)
    if abs(L[0]) > 1e-9:
        raise ValueError(f"a cumulative hazard starts at 0; got Lam(0) = {L[0]:g}")
    if np.any(np.diff(L) < -1e-12):
        raise ValueError("the cumulative hazard must be nondecreasing")
    E = rng.exponential(1.0, n)
    clipped = int((E > L[-1]).sum())
    if clipped:
        import warnings
        warnings.warn(f"{clipped} of {n} lifetimes exceed t_max = {t_max:g} and were set to t_max "
                      f"(Lam(t_max) = {L[-1]:.3g}); increase t_max", stacklevel=2)
    return np.interp(E, L, ts)


def ifra_check(phi: StructureFunction, p, alpha: float) -> dict:
    """The lemma behind 'IFRA components give an IFRA system': for a monotone system of independent
    components and 0 < alpha <= 1,  r(p^alpha) >= r(p)^alpha  (p^alpha componentwise)."""
    p = _as_p(p, phi.n)
    if p.ndim != 1:
        raise ValueError("p must be a scalar or one vector (p_1, ..., p_n)")
    lhs = _enumerate(phi, p ** alpha)
    rhs = _enumerate(phi, p) ** alpha
    return {"lhs": lhs, "rhs": rhs, "gap": lhs - rhs, "ok": bool(lhs >= rhs - 1e-12)}


# ----------------------------------------------------------------------------
# expected lifetime of a parallel system: the upper bound of the slides
# ----------------------------------------------------------------------------
def parallel_upper_bound(sfs, c: float | None = None, upper: float = np.inf) -> dict:
    """E[max_i X_i] <= c + sum_i int_c^upper P(X_i > t) dt for every c >= 0 (no independence needed).
    With ``c=None`` the bound is minimised: c* solves sum_i P(X_i > c*) = 1 (c* = 0 if the sum is
    already <= 1 at 0, i.e. for a single component). ``sfs``: a LIST with one survival function
    (or one exponential rate) per component. Returns ``{"c": c, "bound": value}``."""
    from scipy.integrate import quad
    from scipy.optimize import brentq
    if callable(sfs) or np.isscalar(sfs):
        raise ValueError("give a list with one survival function (or exponential rate) per component, "
                         "e.g. [sf] * n for n identical components")
    sfs = [_as_sf(s) for s in sfs]
    g = lambda u: sum(float(sf(u)) for sf in sfs) - 1.0
    if c is None:
        if g(0.0) <= 0:
            c = 0.0
        else:
            hi = 1.0
            while g(hi) > 0:
                hi *= 2.0
                if hi > 1e12:
                    raise ValueError("could not bracket c*: do the survival functions decrease to 0?")
            c = float(brentq(g, 0.0, hi, xtol=1e-12))
    tails = sum(quad(lambda u, sf=sf: float(sf(u)), c, upper, limit=200)[0] for sf in sfs)
    return {"c": float(c), "bound": float(c + tails)}


def expected_max_exponential(rates) -> float:
    """Exact E[max_i X_i] for independent X_i ~ exp(rate_i), by inclusion-exclusion on
    P(max > t) = 1 - prod_i (1 - e^{-rate_i t}):  sum over nonempty S of (-1)^{|S|+1} / sum_{i in S} rate_i.
    (Equal rates: H_n / rate, the harmonic number.)"""
    rates = [float(r) for r in rates]
    if len(rates) > N_MAX:
        raise ValueError(f"at most {N_MAX} components")
    tot = 0.0
    for k in range(1, len(rates) + 1):
        for S in itertools.combinations(rates, k):
            tot += (-1) ** (k + 1) / sum(S)
    return tot
