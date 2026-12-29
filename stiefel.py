"""Optimisation sous contrainte d'orthonormalité (variété de Stiefel), réel float32/float64.

Matrices (..., n, k) : colonnes orthonormées si n >= k, lignes sinon.

Principes :
- la borne d'angle est obligatoire : le système résolu reste toujours bien conditionné ;
- un seul Gram PᵀP (P : partie de la direction orthogonale à W) sert
  à la fois à borner le pas et à former le système de Cayley k×k ;
- tout est calculé et validé avant la première écriture (une seule synchronisation hôte).

Limites : pas de complexes ni de gradients creux ; search_step ne déclenche pas les hooks
de step et attend des gradients déjà dé-scalés (GradScaler.unscale_) ; l'atomicité couvre
les refus et une interruption pendant l'écriture, pas une seconde interruption pendant
l'annulation.
"""
from __future__ import annotations

import contextlib
import math
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Iterable

import torch
from torch import Tensor, nn
from torch.optim import Optimizer

__all__ = ["StiefelOptimizer", "StiefelLinear", "orthogonalize", "split_params",
           "error", "tolerance"]

__version__ = "0.6.0"

_UNSUPPORTED = (nn.Linear, nn.RNNBase, nn.modules.conv._ConvNd)  # hors nn.Linear exact
_DTYPES = (torch.float32, torch.float64)
_SCHEDULER_KEYS = {"params", "param_names", "initial_lr", "max_lr", "min_lr",
                   "max_momentum", "base_momentum"}


def _tall(x: Tensor) -> Tensor:
    return x.mT if x.shape[-2] < x.shape[-1] else x


def _gram_error(W: Tensor) -> Tensor:
    """WᵀW - I, pour W déjà haute."""
    with torch.autocast(W.device.type, enabled=False):
        E = W.mT @ W
    E.diagonal(dim1=-2, dim2=-1).sub_(1)
    return E


def error(W: Tensor) -> Tensor:
    """‖WᵀW - I‖_F (ou WWᵀ pour une matrice large), une valeur par matrice."""
    return torch.linalg.matrix_norm(_gram_error(_tall(W)))


def tolerance(W: Tensor) -> float:
    eps = torch.finfo(W.dtype).eps
    n, k = W.shape[-2:]
    return min(100 * eps * (n * k) ** 0.5, 10 * eps ** 0.5)


def _amax(X: Tensor) -> Tensor:
    return X.abs().amax((-2, -1), keepdim=True).clamp_min(torch.finfo(X.dtype).tiny)


def _rms(X: Tensor) -> Tensor:
    m = _amax(X)
    return m * (X / m).square().mean((-2, -1), keepdim=True).sqrt()


def _sym(S: Tensor) -> Tensor:
    return (S + S.mT) / 2


def _skew(S: Tensor) -> Tensor:
    return (S - S.mT) / 2


def _norm_bound(H: Tensor) -> Tensor:
    """Majorant de ‖D‖₂ à partir de H = DᵀD : ‖H⁴‖_F^(1/8), sans décomposition spectrale.

    Surestime d'au plus k^(1/16).
    """
    h = _amax(H)
    X = H / h
    X = X @ X
    X = X @ X
    return h.sqrt() * torch.linalg.matrix_norm(X)[..., None, None] ** 0.125


def _each(fn: Callable[..., Tensor], *xs: Tensor) -> Tensor:
    # Sur CPU, les solveurs par lots peuvent bloquer (oneMKL, torch.set_num_threads).
    if xs[0].device.type == "cpu" and xs[0].ndim == 3:
        return torch.stack([fn(*args) for args in zip(*xs)])
    return fn(*xs)


def _cayley(W: Tensor, D: Tensor, P: Tensor, Om: Tensor, S: Tensor, u: Tensor) -> Tensor:
    """Cayley de A = PWᵀ - WPᵀ + WΩWᵀ, réduit à un système k×k.

    D = WΩ + P, WᵀP = 0, S = PᵀP. La partie symétrique de M est >= I.
    P = None : matrice carrée.
    """
    I = torch.eye(W.shape[-1], dtype=W.dtype, device=W.device).expand_as(Om)
    if P is None:  # X = 2·W·M⁻¹ - W : une résolution à droite, sans former M⁻¹
        M = I + (u / 2) * Om
        return 2 * _each(lambda m, w: torch.linalg.solve_ex(m, w, left=False)[0], M, W) - W
    M = I + (u / 2) * Om + (u / 2) * ((u / 2) * S)
    a = _each(lambda m, i: torch.linalg.solve_ex(m, i)[0], M, I)
    return (2 * W - u * P) @ a - W


def _squarings(dtype: torch.dtype, angle: float) -> int:
    """Nombre j tel que ρ^(2^j) <= eps/4, ou 0 si la série ne convient pas.

    angle majore ‖uD‖₂, donc ρ = angle/2 + angle²/4 majore ‖M - I‖₂.
    """
    rho = angle / 2 + angle * angle / 4
    if rho >= 1:
        return 0
    target = math.log(torch.finfo(dtype).eps / 4)
    j = max(1, math.ceil(math.log2(target / math.log(rho))))
    return j if j <= 6 else 0


def _cayley_series(W: Tensor, P: Tensor, Om: Tensor, S: Tensor, u: Tensor, j: int) -> Tensor:
    """Comme _cayley, sans résoudre de système : M⁻¹ = (I+X)(I+X²)(I+X⁴)… avec X = I - M.

    L'erreur de troncature est au plus ρ^(2^j) en norme relative. Aucune synchronisation.
    """
    X = -(u / 2) * Om if P is None else -((u / 2) * Om + (u / 2) * ((u / 2) * S))
    a = X + torch.eye(W.shape[-1], dtype=W.dtype, device=W.device)
    for _ in range(j - 1):
        X = X @ X
        a = a + a @ X
    return (2 * W if P is None else 2 * W - u * P) @ a - W


def _cholesky_qr(W: Tensor, D: Tensor, P: Tensor, Om: Tensor, S: Tensor, u: Tensor) -> Tensor:
    """Facteur Q (diagonale de R positive) de W - uD, stable car le pas est borné."""
    X = W - u * D
    L = _each(lambda a: torch.linalg.cholesky_ex(a)[0], X.mT @ X)
    return _each(lambda l, x: torch.linalg.solve_triangular(l, x.mT, upper=False).mT, L, X)


_RETRACTIONS = {"cayley": _cayley, "qr": _cholesky_qr}


@dataclass
class _Direction:
    """Pas préparé pour un lot de matrices de même forme, avant toute écriture."""

    W: Tensor                # poids actuels, hauts, (b, n, k)
    grad: Tensor             # gradient riemannien divisé par grad_scale
    tangent: Tensor          # direction, dans les mêmes coordonnées que grad
    D: Tensor                # direction passée à la rétraction
    P: Tensor | None         # partie de D orthogonale à W (None : matrice carrée)
    Om: Tensor               # partie antisymétrique WᵀD
    S: Tensor | None         # PᵀP
    step_size: Tensor        # pas borné, (b, 1, 1)
    grad_scale: Tensor       # (b, 1, 1)
    state: dict[str, Tensor]  # nouvel état
    finite: Tensor
    on_manifold: Tensor
    series: int              # voir _squarings ; 0 : résolution directe


class StiefelOptimizer(Optimizer):
    """SGD avec momentum ou Adam riemannien, atomique et groupé.

    method="adam" : second moment scalaire par matrice.
    retraction : "cayley", ou "qr" (calculée par Cholesky-QR, moins chère).
    max_angle : borne dans (0, π] sur la rotation d'un pas Cayley (longueur pour "qr").
    lr : taux d'apprentissage (flottant ou tenseur scalaire), >= 0.
    momentum : dans [0, 1), utilisé par "sgd" seulement.
    betas : coefficients d'Adam, chacun dans [0, 1).
    eps : terme de stabilité d'Adam, > 0.
    maximize : maximise la perte au lieu de la minimiser.

    Tous sont réglables par groupe de paramètres. Les poids doivent être orthonormés
    à l'ajout (voir orthogonalize).
    """

    def __init__(self, params: Iterable[Any], lr: float | Tensor = 1e-2, method: str = "sgd",
                 momentum: float = 0.0, betas: tuple[float, float] = (0.9, 0.999),
                 eps: float = 1e-8, retraction: str = "cayley", max_angle: float = 0.5,
                 maximize: bool = False) -> None:
        defaults = dict(lr=lr, method=method, momentum=momentum, eps=eps,
                        retraction=retraction, max_angle=max_angle, maximize=maximize)
        self._betas = betas
        if method == "adam":  # absent en SGD : les schedulers cyclent alors momentum
            defaults["betas"] = betas
        super().__init__(params, defaults)

    def __setstate__(self, state: dict) -> None:
        super().__setstate__(state)
        for g in self.param_groups:
            for key, value in self.defaults.items():
                g.setdefault(key, value)
            if g["max_angle"] is None or g["max_angle"] > math.pi:
                warnings.warn("ancien checkpoint : max_angle ramené à π")
                g["max_angle"] = math.pi

    def __getstate__(self) -> dict:
        return {**super().__getstate__(), "_betas": self._betas}

    def add_param_group(self, param_group: dict) -> None:
        unknown = set(param_group) - set(self.defaults) - _SCHEDULER_KEYS - {"betas"}
        if unknown:
            raise ValueError(f"options inconnues : {sorted(unknown)}")
        before = len(self.param_groups)
        try:
            super().add_param_group(param_group)
            g = self.param_groups[-1]
            if g["method"] == "adam":
                g.setdefault("betas", getattr(self, "_betas", (0.9, 0.999)))
            self._check_group(g)
            if len({id(p) for p in g["params"]}) != len(g["params"]):
                raise ValueError("paramètre présent deux fois")
            for p in g["params"]:
                self._check_param(p)
                if not (error(p.detach()) <= tolerance(_tall(p))).all():
                    raise ValueError(f"poids {tuple(p.shape)} non orthonormés")
        except BaseException:
            del self.param_groups[before:]
            raise

    @staticmethod
    def _check_param(p: Tensor) -> None:
        if p.dtype not in _DTYPES:
            raise TypeError(f"float32 ou float64 requis, reçu {p.dtype}")
        if p.is_meta or p.ndim < 2 or not p.numel():
            raise ValueError(f"matrice (..., n, k) matérialisée attendue, reçu {tuple(p.shape)}")

    @staticmethod
    def _check_group(g: dict) -> None:
        betas = g.get("betas", (0.9, 0.999))
        try:
            ok = (0 <= float(g["lr"]) < math.inf and g["method"] in ("sgd", "adam")
                  and 0 <= g["momentum"] < 1 and len(betas) == 2
                  and all(0 <= b < 1 for b in betas) and g["eps"] > 0
                  and g["retraction"] in _RETRACTIONS and g["max_angle"] is not None
                  and 0 < g["max_angle"] <= math.pi)
        except (TypeError, ValueError, RuntimeError):
            ok = False
        if not ok:
            raise ValueError("hyperparamètre invalide")

    def _buckets(self):
        for i, g in enumerate(self.param_groups):
            self._check_group(g)
            buckets: dict = {}
            for p in g["params"]:
                if p.grad is not None:
                    self._check_param(p)
                    key = (_tall(p).shape[-2:], p.dtype, p.device)
                    buckets.setdefault(key, []).append(p)
            for key, params in buckets.items():
                yield f"groupe {i}, matrices {tuple(key[0])}", g, params

    @staticmethod
    def _flat(xs: list[Tensor]) -> Tensor:
        return torch.cat([x.reshape(-1, *x.shape[-2:]) for x in xs])

    @staticmethod
    def _split(x: Tensor, params: list[Tensor], tail: tuple[int, int] | None = None):
        sizes = [p.shape[:-2].numel() for p in params]
        return [c.reshape(*p.shape[:-2], *(tail or _tall(p).shape[-2:]))
                for c, p in zip(x.split(sizes), params)]

    def _old(self, p: Tensor, name: str) -> Tensor:
        """État précédent (ou zéros), y compris les anciens formats de checkpoint."""
        s = self.state.get(p, {})
        batch = p.shape[:-2]
        if name == "m":
            x = s.get("m")
            return (x.to(p) if x is not None else torch.zeros_like(_tall(p))).reshape(_tall(p).shape)
        if name == "rms":
            x = s["rms"] if "rms" in s else s["v"].sqrt() if "v" in s else None
            return x.to(p).reshape(*batch, 1, 1) if x is not None else p.new_zeros((*batch, 1, 1))
        x = s.get("t", s.get("step", 0))
        return torch.as_tensor(x, device=p.device, dtype=torch.int64).expand((*batch, 1, 1))

    def _direction(self, g: dict, params: list[Tensor],
                   restart: Tensor | None = None) -> _Direction:
        """Calcule direction, pas borné et nouvel état sans rien écrire.

        Calculs normalisés ; un état (moment) non représentable fait refuser le pas.
        """
        W = self._flat([_tall(p.detach()) for p in params])
        G = self._flat([_tall(p.grad.to(p.dtype)) for p in params])
        if g["maximize"]:
            G = -G
        adam = g["method"] == "adam"
        history = adam or g["momentum"] > 0
        finite = torch.isfinite(G).all()
        grad_scale = _amax(G)
        m = None
        if history:
            m = self._flat([self._old(p, "m") for p in params])
            if restart is not None:
                m = torch.where(restart, 0, m)
            grad_scale = torch.maximum(grad_scale, _amax(m))
        # Carrée : tout l'espace tangent s'écrit W·K avec K antisymétrique. On calcule sur K
        # (mêmes normes et produits scalaires), ce qui évite plusieurs produits n×n.
        square = W.shape[-2] == W.shape[-1]

        def project(X: Tensor) -> Tensor:  # transport paresseux vers le point courant
            WtX = W.mT @ X
            return _skew(WtX) if square else X - W @ _sym(WtX)

        grad = project(G / grad_scale)
        tangent, scale, state = grad, grad_scale, {}
        if history:
            m = project(m / grad_scale)
            if adam:
                tangent, scale, state = self._adam(g, params, grad, m, grad_scale, restart)
            else:
                tangent = grad + g["momentum"] * m
                state = {"m": grad_scale * tangent}
            if square:
                state["m"] = W @ state["m"]  # l'état reste stocké en coordonnées n×n
        for x in state.values():
            finite = finite & torch.isfinite(x).all()
        return self._bounded_step(g, W, grad, tangent, scale, grad_scale, state, finite)

    def _adam(self, g: dict, params: list[Tensor], grad: Tensor, m: Tensor,
              grad_scale: Tensor, restart: Tensor | None) -> tuple[Tensor, Tensor, dict]:
        """Renvoie (direction, échelle du pas, nouvel état)."""
        b1, b2 = g.get("betas", (0.9, 0.999))
        r = self._flat([self._old(p, "rms") for p in params])
        t = self._flat([self._old(p, "t") for p in params])
        if restart is not None:
            r, t = torch.where(restart, 0, r), torch.where(restart, 0, t)
        t = t + 1
        direction = b1 * m + (1 - b1) * grad
        r = torch.hypot(math.sqrt(b2) * r, math.sqrt(1 - b2) * grad_scale * _rms(grad))
        # 1 - b^t par expm1 : exact même pour b proche de 1 en float32
        fix1, fix2 = [-torch.expm1(t.to(grad.dtype) * math.log(b)) if b else 1.0
                      for b in (b1, b2)]
        # rapports à grad_scale : ni débordement de grad_scale / fix, ni de r / sqrt(fix)
        scale = 1 / ((r / grad_scale) / fix2 ** 0.5 + g["eps"] / grad_scale) / fix1
        return direction, scale, {"m": grad_scale * direction, "rms": r, "t": t}

    @staticmethod
    def _bounded_step(g: dict, W: Tensor, grad: Tensor, tangent: Tensor, scale: Tensor,
                      grad_scale: Tensor, state: dict, finite: Tensor) -> _Direction:
        """Met la direction sous la forme attendue par la rétraction et borne le pas."""
        square = W.shape[-2] == W.shape[-1]
        cayley = g["retraction"] == "cayley"
        d = _amax(tangent)
        unit, scale = tangent / d, scale * d
        # Ω et P sont mesurés sur unit : si la direction n'est que du bruit d'arrondi
        # (gradient presque normal, amplifié par Adam), WᵀP = 0 doit rester vrai.
        if square:
            Om = _skew(unit)
            D = Om if cayley else W @ Om
            tangent = Om
            P, S = None, None
            H = Om.mT @ Om
        else:
            WtD = W.mT @ unit
            Om = _skew(WtD)
            P = unit - W @ WtD
            D = tangent = P + W @ Om  # exactement tangente
            S = P.mT @ P
            H = Om.mT @ Om + S  # = DᵀD
        # Cayley rectangulaire : ‖A‖₂ <= √2·‖D‖₂. Pour "qr", max_angle borne ‖uD‖₂.
        factor = math.sqrt(2) if cayley and not square else 1.0
        bound = _norm_bound(H)
        limit = g["max_angle"] / (factor * bound).clamp_min(torch.finfo(W.dtype).tiny)
        lr = float(g["lr"])
        step_size = torch.minimum(lr * scale, limit) if lr else torch.zeros_like(limit)
        finite = finite & torch.isfinite(step_size).all()  # scale=inf est sans danger
        # Beaucoup de petites matrices sur CPU : le solveur est appelé une par une, la série
        # est vectorisée (seuils mesurés sur CPU seulement).
        series = 0
        if (cayley and W.device.type == "cpu" and W.ndim == 3
                and W.shape[0] >= 64 and W.shape[-1] <= 32):
            series = _squarings(W.dtype, g["max_angle"] / factor)
        return _Direction(W, grad, tangent, D, P, Om, S, step_size, grad_scale, state,
                          finite, (error(W) <= tolerance(W)).all(), series)

    @staticmethod
    def _retract(g: dict, d: _Direction, shrink: float = 1.0) -> tuple[Tensor, Tensor]:
        step = shrink * d.step_size
        if d.series:
            X = _cayley_series(d.W, d.P, d.Om, d.S, step, d.series)
        else:
            X = _RETRACTIONS[g["retraction"]](d.W, d.D, d.P, d.Om, d.S, step)
        E = _gram_error(X)
        # Newton-Schulz : une erreur δ devient environ 3δ²/4.
        close = (torch.linalg.matrix_norm(E) <= math.sqrt(tolerance(d.W)) / 2).all()
        return X - 0.5 * (X @ E), close & d.on_manifold

    def _write(self, params: list[Tensor], W: Tensor) -> None:
        for p, w in zip(params, self._split(W, params)):
            p.copy_(w.mT if p.shape[-2] < p.shape[-1] else w)

    def _commit(self, plan: list) -> None:
        """Écrit poids et états ; tout est annulé si l'écriture est interrompue."""
        states, updates = [], []
        for params, d, W_new in plan:
            parts = {k: self._split(v, params, None if k == "m" else (1, 1))
                     for k, v in d.state.items()}
            for i, p in enumerate(params):
                states.append((p, {k: v[i].clone() for k, v in parts.items()}))
            updates.append((params, W_new, d.W))
        previous = {p: self.state.get(p) for p, _ in states}
        try:
            for params, W_new, _ in updates:
                self._write(params, W_new)
            for p, s in states:
                self.state[p] = s
        except BaseException:
            for params, _, W_old in updates:
                self._write(params, W_old)
            for p, s in previous.items():
                if s is None:
                    self.state.pop(p, None)
                else:
                    self.state[p] = s
            raise

    @staticmethod
    def _require(checks: list[Tensor], names: list[str]) -> None:
        if not checks:
            return
        flags = torch.stack([c.to(checks[0].device) for c in checks])
        if bool(flags.all()):  # unique synchronisation hôte sur le chemin normal
            return
        name = names[flags.tolist().index(False)]
        raise FloatingPointError(
            f"pas refusé ({name}) : gradient non fini ou poids hors variété")

    @torch.no_grad()
    def step(self, closure: Callable[[], Tensor] | None = None) -> Tensor | None:
        """Un pas. Lève FloatingPointError sans rien modifier s'il n'est pas valide."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        plan, checks, names = [], [], []
        for name, g, params in self._buckets():
            with torch.autocast(params[0].device.type, enabled=False):
                d = self._direction(g, params)
                W_new, ok = self._retract(g, d)
            checks.append(d.finite & ok)
            names.append(name)
            plan.append((params, d, W_new))
        self._require(checks, names)
        self._commit(plan)
        return loss

    @torch.no_grad()
    def search_step(self, loss_fn: Callable[[], Tensor], model: nn.Module | None = None,
                    c: float = 1e-4, shrink: float = 0.5,
                    max_trials: int = 20) -> tuple[Tensor, float]:
        """Armijo. Renvoie (perte, échelle) ; échelle = 0.0 si rien n'est accepté.

        p.grad doit correspondre aux poids actuels et loss_fn() être déterministe
        (pas de dropout actif). Passer model protège ses buffers (BatchNorm).
        """
        if not (0 < c < 1 and 0 < shrink < 1 and max_trials >= 1):
            raise ValueError("il faut 0 < c < 1, 0 < shrink < 1 et max_trials >= 1")
        directions = {bool(g["maximize"]) for g in self.param_groups}
        if len(directions) != 1:
            raise ValueError("search_step : même valeur de maximize pour tous les groupes")
        sign = -1.0 if directions.pop() else 1.0
        buffers = [] if model is None else [
            (mod, name, b, b.clone())
            for mod in model.modules() for name, b in mod._buffers.items() if b is not None]
        devices = {p.device.type for g in self.param_groups for p in g["params"]}

        def evaluate() -> Tensor:
            with torch.enable_grad(), contextlib.ExitStack() as stack:  # pleine précision
                for d in devices:
                    stack.enter_context(torch.autocast(d, enabled=False))
                loss = loss_fn().detach()
            if loss.numel() != 1:
                raise ValueError("loss_fn doit renvoyer un scalaire")
            return loss

        def restore_buffers() -> None:
            for mod, name, b, saved in buffers:
                mod._buffers[name] = b
                if b.shape != saved.shape:
                    b.resize_(saved.shape).copy_(saved)
                elif b.layout != torch.strided:
                    b.copy_(saved)
                elif not bool(((b == saved) | ((b != b) & (saved != saved))).all()):
                    b.copy_(saved)

        try:
            loss0 = evaluate()
        finally:
            restore_buffers()

        items, checks, names, slope = [], [torch.isfinite(loss0)], ["perte initiale"], 0.0
        for name, g, params in self._buckets():
            with torch.autocast(params[0].device.type, enabled=False):
                d = self._direction(g, params)
                descent = (d.grad * d.tangent).sum((-2, -1), keepdim=True)
                bad = (descent <= 0) & (d.grad != 0).any(-1, keepdim=True).any(-2, keepdim=True)
                if d.state and bool(bad.any()):  # repart d'un état vierge, même échelle
                    d = self._direction(g, params, restart=bad)
                    descent = (d.grad * d.tangent).sum((-2, -1), keepdim=True)
                slope = slope + (d.grad_scale * (d.step_size * descent)).sum().to(loss0.device)
            checks.append(d.finite & d.on_manifold)
            names.append(name)
            items.append((g, params, d))
        self._require(checks, names)
        if not items or all(float(g["lr"]) == 0 for g, _, _ in items):
            return loss0, 0.0

        s, accepted = 1.0, False
        try:
            for _ in range(max_trials):
                plan, valid = [], True
                for g, params, d in items:
                    with torch.autocast(params[0].device.type, enabled=False):
                        W_new, ok = self._retract(g, d, s)
                    valid = valid and bool(ok)
                    plan.append((params, d, W_new))
                if valid:
                    for params, _, W_new in plan:
                        self._write(params, W_new)
                    loss = evaluate()
                    # décroissance stricte : une égalité due à l'arrondi ne suffit pas
                    if (torch.isfinite(loss) and sign * loss < sign * loss0
                            and sign * loss <= sign * loss0 - c * s * slope):
                        self._commit(plan)
                        accepted = True
                        return loss, s
                    restore_buffers()
                s *= shrink
            return loss0, 0.0
        finally:  # couvre aussi les exceptions et Ctrl-C ; les poids d'abord
            if not accepted:
                for _, params, d in items:
                    self._write(params, d.W)
                restore_buffers()


def _load_slack(W: Tensor) -> float:
    """Écart explicable par un passage en bfloat16 : 2·eps·√k, plafonné."""
    return min(0.5, 2 * torch.finfo(torch.bfloat16).eps * min(W.shape[-2:]) ** 0.5)


def _polar(W: Tensor) -> Tensor:
    """Matrice orthonormale la plus proche, calculée en double sur CPU."""
    U, _, Vh = torch.linalg.svd(W.detach().cpu().double(), full_matrices=False)
    return (U @ Vh).to(W.device, W.dtype)


@torch.no_grad()
def _repair(layer: nn.Module, *_: Any) -> None:
    """Reprojette après une perte de précision ; ne touche pas à des poids franchement faux."""
    W = layer._parameters.get("weight")
    if W is None or W.is_meta or W.dtype not in _DTYPES:
        return
    worst = float(error(W).max())
    if worst <= tolerance(_tall(W)):
        return
    if worst <= _load_slack(W):
        if worst > tolerance(_tall(W).float()):
            warnings.warn(f"poids réorthonormalisés (erreur {worst:.1e})")
        W.data = _polar(W)
    else:
        warnings.warn("poids hors variété, laissés tels quels")


class StiefelLinear(nn.Linear):
    """nn.Linear à poids orthonormés : colonnes si out >= in, lignes sinon.

    gain=True ajoute une échelle apprise (un scalaire) : la couche calcule gain·W·x + b.
    Utile quand la norme 1 bride un réseau à propagation avant ; dans un réseau récurrent,
    elle peut au contraire faire disparaître la mémoire. gain va dans l'autre optimiseur.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True,
                 device: Any = None, dtype: torch.dtype | None = None,
                 gain: bool = False) -> None:
        if in_features <= 0 or out_features <= 0:
            raise ValueError("dimensions strictement positives requises")
        dtype = dtype or torch.get_default_dtype()
        if dtype not in _DTYPES:
            raise TypeError("float32 ou float64 requis")
        super().__init__(in_features, out_features, bias, device, dtype)
        self.register_parameter(
            "gain", nn.Parameter(torch.ones((), device=device, dtype=dtype)) if gain else None)
        self.register_load_state_dict_post_hook(_repair)

    def reset_parameters(self) -> None:
        if not self.weight.is_meta:
            nn.init.orthogonal_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, input: Tensor) -> Tensor:
        W = self.weight if self.gain is None else self.gain * self.weight
        return nn.functional.linear(input, W, self.bias)

    def _apply(self, fn, *args, **kwargs):
        W = self._parameters.get("weight")
        was_meta = W is None or W.is_meta
        super()._apply(fn, *args, **kwargs)
        if not was_meta:
            _repair(self)
        return self


@torch.no_grad()
def orthogonalize(model: nn.Module, skip: str | Iterable[str] = (),
                  gain: bool = False) -> dict[str, float]:
    """Convertit sur place les nn.Linear en StiefelLinear.

    Les modules restent les mêmes objets : hooks, buffers, attributs et poids partagés
    sont conservés. Chaque poids devient la matrice orthonormale la plus proche, ce qui
    CHANGE le modèle ; le résultat donne l'écart relatif par nom. Tout est calculé avant
    la première modification. gain=True ajoute à chaque couche une échelle apprise, placée
    au départ à la moyenne des valeurs singulières (le meilleur ajustement de gain·Q à W) ;
    l'écart renvoyé reste celui de Q seule.
    """
    skip = {skip} if isinstance(skip, str) else set(skip)
    named = list(model.named_modules(remove_duplicate=False))
    missing = skip - {name for name, _ in named}
    if missing:
        raise ValueError(f"couches inconnues dans skip : {sorted(missing)}")
    skipped = {child for name, m in named if name in skip for child in m.modules()}
    frozen = {id(m._parameters.get("weight")) for m in skipped}

    projected: dict[int, tuple[Tensor, Tensor, float]] = {}
    chosen: list[tuple[str, nn.Module, int]] = []
    for name, module in named:
        if nn.utils.parametrize.is_parametrized(module, "weight") and isinstance(module, nn.Linear):
            if module not in skipped:
                warnings.warn(f"couche {name!r} ignorée (paramétrée)")
            continue
        if module in skipped:
            continue
        if type(module) is not nn.Linear:
            if isinstance(module, _UNSUPPORTED) and not isinstance(module, StiefelLinear):
                warnings.warn(f"couche {name!r} non convertie : {type(module).__name__} non géré")
            continue
        W = module._parameters.get("weight")
        if W is None or W.is_meta or W.dtype not in _DTYPES:
            warnings.warn(f"couche {name!r} ignorée (élaguée, paramétrée, meta ou dtype)")
            continue
        if id(W) in frozen:
            warnings.warn(f"couche {name!r} ignorée : poids partagé avec une couche de skip")
            continue
        if id(W) not in projected:
            if not torch.isfinite(W).all():
                raise ValueError(f"poids non finis dans {name!r}")
            Q = _polar(W)
            gap = torch.linalg.matrix_norm(Q - W) / torch.linalg.matrix_norm(W).clamp_min(1e-30)
            projected[id(W)] = (W, Q, gap.item())
        if hasattr(module, "gain"):
            raise ValueError(f"couche {name!r} : attribut 'gain' déjà présent, ajoutez-la à skip")
        chosen.append((name, module, id(W)))

    converted = {module for _, module, _ in chosen}
    for _, m in named:
        if m not in converted and any(id(p) in projected for p in m._parameters.values()):
            warnings.warn(f"{type(m).__name__} partage un poids converti : il change aussi")
    # ⟨Q, W⟩ / ‖Q‖² : calculé avant que W ne soit remplacé
    scales = {key: (Q * W).sum() / Q.square().sum() for key, (W, Q, _) in projected.items()}
    for W, Q, _ in projected.values():
        W.copy_(Q)
    for module in converted:
        module.__class__ = StiefelLinear
        module.register_parameter("gain", nn.Parameter(scales[id(module.weight)].clone())
                                  if gain else None)
        module.register_load_state_dict_post_hook(_repair)
    return {name: projected[key][2] for name, _, key in chosen}


def split_params(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """(paramètres de Stiefel, autres), sans doublon."""
    stiefel = list({id(m.weight): m.weight for m in model.modules()
                    if isinstance(m, StiefelLinear)}.values())
    ids = {id(p) for p in stiefel}
    return stiefel, [p for p in model.parameters() if id(p) not in ids]
