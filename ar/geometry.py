# clara/ar/geometry.py

import torch
import torch.nn as nn
from dataclasses import dataclass
from enum import Enum, auto
from typing import List

class CType(Enum):
    PERP    = auto()
    ALIGN   = auto()
    PRECEDE = auto()
    IMPLY   = auto()
    EITHER  = auto()
    WHEN    = auto()
    NEGATE  = auto()

@dataclass(frozen=True)
class Constraint:
    src:       int
    tgt:       int
    ctype:     CType
    condition: int   = -1
    inner:     CType = None

def _lstsq(A, h):
    Ah  = A @ h
    AAt = A @ A.T
    x   = torch.linalg.lstsq(AAt, Ah.unsqueeze(1),
                              driver=None if AAt.is_cuda else "gelsd").solution.squeeze(1)
    return A.T @ x

def _null(h_s, A): return h_s - _lstsq(A, h_s)
def _row (h_s, A): return _lstsq(A, h_s)

def _static(ctype, h, sp, tp, S):
    if ctype in (CType.PERP, CType.NEGATE):
        return torch.stack([_null(h[s], h[tp].unsqueeze(0)) if s == sp else h[s] for s in range(S)])
    if ctype == CType.ALIGN:
        shared = h[sp] + h[tp]
        if shared.norm() < 1e-8: shared = h[sp]
        return torch.stack([_row(h[s], shared.unsqueeze(0)) if s in (sp, tp) else h[s] for s in range(S)])
    if ctype == CType.IMPLY:
        return torch.stack([_row(h[s], h[tp].unsqueeze(0)) if s == sp else h[s] for s in range(S)])
    if ctype == CType.PRECEDE:
        dot = (h[sp] * h[tp]).sum()
        if dot >= 0: return h
        return torch.stack([h[sp] - (dot / (h[tp] * h[tp]).sum()) * h[tp] if s == sp else h[s] for s in range(S)])
    if ctype == CType.EITHER:
        def nearest(h_s):
            pa = _row(h_s, h[sp].unsqueeze(0)); pb = _row(h_s, h[tp].unsqueeze(0))
            return pa if (h_s - pa).norm() <= (h_s - pb).norm() else pb
        return torch.stack([nearest(h[s]) for s in range(S)])
    return h

def _W(alpha, src, tgt):
    return alpha[..., src].unsqueeze(-1) * alpha[..., tgt].unsqueeze(-2)

def _W_negate(alpha, src, tgt):
    return (1.0 - alpha[..., src]).unsqueeze(-1) * alpha[..., tgt].unsqueeze(-2)

def _W_when(alpha, cond, src, tgt):
    cs = alpha[..., cond].max(dim=-1).values
    for _ in range(2): cs = cs.unsqueeze(-1)
    return cs * _W(alpha, src, tgt)

def _norm_w(w):
    return w / w.sum(-1, keepdim=True).clamp(min=1.0)

def _soft_null(h, w, eps=1e-8):
    w     = _norm_w(w)
    gram  = h @ h.transpose(-2, -1)
    ht_sq = (h * h).sum(-1).clamp(min=eps)
    return h - (w * gram / ht_sq.unsqueeze(-2)) @ h

def _soft_imply(h, w, eps=1e-8):
    w     = _norm_w(w)
    gram  = h @ h.transpose(-2, -1)
    ht_sq = (h * h).sum(-1).clamp(min=eps)
    coeff = w * gram / ht_sq.unsqueeze(-2)
    return h + coeff @ h - w.sum(-1, keepdim=True) * h

def _soft_align(h, w, eps=1e-8):
    w     = _norm_w(w)
    w_sum = w.sum(-1, keepdim=True)
    shared      = h * w_sum + w @ h
    shared_unit = shared / shared.norm(dim=-1, keepdim=True).clamp(min=eps)
    proj        = (h * shared_unit).sum(-1, keepdim=True) * shared_unit
    return h + w_sum * (proj - h)

def _soft_precede(h, w, eps=1e-8):
    w     = _norm_w(w)
    gram  = h @ h.transpose(-2, -1)
    ht_sq = (h * h).sum(-1).clamp(min=eps)
    mask  = (gram < 0).float()
    return h - (w * mask * gram / ht_sq.unsqueeze(-2)) @ h

def _soft_either(h, w, eps=1e-8):
    w    = _norm_w(w)
    gram = h @ h.T
    h_sq = (h * h).sum(-1).clamp(min=eps)
    correction = torch.zeros_like(h)
    for sp, tp in (w > eps).nonzero(as_tuple=False).tolist():
        wval    = w[sp, tp]
        pa      = gram[:, sp, None] / h_sq[sp] * h[sp]
        pb      = gram[:, tp, None] / h_sq[tp] * h[tp]
        nearest = torch.where(
            ((h - pa).norm(dim=-1, keepdim=True) <= (h - pb).norm(dim=-1, keepdim=True)),
            pa, pb)
        correction.add_(wval * (nearest - h))
    return h + correction

def _soft_apply(ctype, h, w, eps=1e-8):
    if ctype in (CType.PERP, CType.NEGATE): return _soft_null    (h, w, eps)
    if ctype == CType.IMPLY:                return _soft_imply   (h, w, eps)
    if ctype == CType.ALIGN:                return _soft_align   (h, w, eps)
    if ctype == CType.PRECEDE:              return _soft_precede (h, w, eps)
    if ctype == CType.EITHER:               return _soft_either  (h, w, eps)
    return h

def _viol(c, h, token_ids, S):
    pos    = lambda tok: (token_ids == tok).nonzero(as_tuple=True)[0]
    sp, tp = pos(c.src), pos(c.tgt)
    V      = 0.0
    if c.ctype == CType.PERP:
        for s in sp:
            for t in tp: V += ((h[s] * h[t]).sum() ** 2).item()
    elif c.ctype == CType.NEGATE:
        src_set = set(sp.tolist())
        for s in range(S):
            if s not in src_set:
                for t in tp: V += ((h[s] * h[t]).sum() ** 2).item()
    elif c.ctype == CType.ALIGN:
        for s in sp:
            for t in tp:
                dot = (h[s] * h[t]).sum()
                V  += (1 - (dot / (h[s].norm() * h[t].norm() + 1e-9)).abs()).item()
    elif c.ctype == CType.PRECEDE:
        for s in sp:
            for t in tp:
                dot = (h[s] * h[t]).sum().item()
                if dot < 0: V += dot ** 2
    elif c.ctype == CType.IMPLY:
        for s in sp:
            for t in tp: V += ((h[s] - _row(h[s], h[t].unsqueeze(0))) ** 2).sum().item()
    elif c.ctype == CType.EITHER:
        if not len(sp) or not len(tp): return 0.0
        for s in range(S):
            pa = _row(h[s], h[sp[0]].unsqueeze(0))
            pb = _row(h[s], h[tp[0]].unsqueeze(0))
            V += min((h[s] - pa).norm().item(), (h[s] - pb).norm().item()) ** 2
    elif c.ctype == CType.WHEN:
        cp = pos(c.condition)
        if not len(cp) or (h[cp[0]] ** 2).sum() < 1e-8: return 0.0
        V += _viol(Constraint(c.src, c.tgt, c.inner), h, token_ids, S)
    return V

class Manifold(nn.Module):
    def __init__(self):
        super().__init__()
        self.constraints: List[Constraint] = []

    def perp   (self, s, t): self.constraints.append(Constraint(s, t, CType.PERP));    return self
    def align  (self, s, t): self.constraints.append(Constraint(s, t, CType.ALIGN));   return self
    def precede(self, s, t): self.constraints.append(Constraint(s, t, CType.PRECEDE)); return self
    def imply  (self, s, t): self.constraints.append(Constraint(s, t, CType.IMPLY));   return self
    def either (self, s, t): self.constraints.append(Constraint(s, t, CType.EITHER));  return self
    def negate (self, s, t): self.constraints.append(Constraint(s, t, CType.NEGATE));  return self
    def when   (self, cond, inner, s, t):
        self.constraints.append(Constraint(s, t, CType.WHEN, condition=cond, inner=inner))
        return self

    def _of(self, *ctypes):
        return [c for c in self.constraints if c.ctype in ctypes]

    def _project_static(self, h, token_ids):
        S   = h.shape[0]
        pos = lambda tok: (token_ids == tok).nonzero(as_tuple=True)[0]

        for c in self._of(CType.EITHER):
            sp, tp = pos(c.src), pos(c.tgt)
            if len(sp) and len(tp):
                h = _static(CType.EITHER, h, sp[0].item(), tp[0].item(), S)

        pv = {s: {} for s in range(S)}
        for c in self._of(CType.PERP):
            for sp in pos(c.src):
                for tp in pos(c.tgt): pv[sp.item()][tp.item()] = h[tp]
        h = torch.stack([_null(h[s], torch.stack(list(pv[s].values()))) if pv[s] else h[s] for s in range(S)])

        nv = {s: {} for s in range(S)}
        for c in self._of(CType.NEGATE):
            src_set = set(pos(c.src).tolist())
            for tp in pos(c.tgt):
                for s in range(S):
                    if s not in src_set: nv[s][tp.item()] = h[tp]
        h = torch.stack([_null(h[s], torch.stack(list(nv[s].values()))) if nv[s] else h[s] for s in range(S)])

        for c in reversed(self._of(CType.WHEN)):
            cp = pos(c.condition)
            if not len(cp) or (h[cp[0]] ** 2).sum() < 1e-8: continue
            for sp in pos(c.src):
                for tp in pos(c.tgt):
                    h = _static(c.inner, h, sp.item(), tp.item(), S)

        for c in reversed(self._of(CType.IMPLY)):
            for sp in pos(c.src):
                for tp in pos(c.tgt):
                    h = _static(CType.IMPLY, h, sp.item(), tp.item(), S)

        av = {s: {} for s in range(S)}
        for c in self._of(CType.ALIGN):
            for sp in pos(c.src):
                for tp in pos(c.tgt):
                    si, ti = sp.item(), tp.item()
                    shared = h[sp] + h[tp]
                    if shared.norm() < 1e-8: shared = h[sp]
                    av[si][ti] = shared; av[ti][si] = shared
        h = torch.stack([_row(h[s], torch.stack(list(av[s].values()))) if av[s] else h[s] for s in range(S)])

        for c in self._of(CType.PRECEDE):
            for sp in pos(c.src):
                for tp in pos(c.tgt):
                    h = _static(CType.PRECEDE, h, sp.item(), tp.item(), S)

        return h

    def _project_soft(self, h, alpha, eps=1e-8):
        def _either(h, w):
            if h.dim() == 3:
                return torch.stack([_soft_either(h[b], w[b], eps) for b in range(h.shape[0])])
            return _soft_either(h, w, eps)

        for c in self._of(CType.EITHER):
            w = _W(alpha, c.src, c.tgt)
            if w.max() >= eps: h = _either(h, w)

        for c in self._of(CType.PERP):
            w = _W(alpha, c.src, c.tgt)
            if w.max() >= eps: h = _soft_null(h, w, eps)

        for c in self._of(CType.NEGATE):
            w = _W_negate(alpha, c.src, c.tgt)
            if w.max() >= eps: h = _soft_null(h, w, eps)

        for c in reversed(self._of(CType.WHEN)):
            w = _W_when(alpha, c.condition, c.src, c.tgt)
            if w.max() < eps: continue
            h = _either(h, w) if c.inner == CType.EITHER else _soft_apply(c.inner, h, w, eps)

        for c in reversed(self._of(CType.IMPLY)):
            w = _W(alpha, c.src, c.tgt)
            if w.max() >= eps: h = _soft_imply(h, w, eps)

        for c in self._of(CType.ALIGN):
            w = _W(alpha, c.src, c.tgt)
            if w.max() >= eps: h = _soft_align(h, w, eps)

        for c in self._of(CType.PRECEDE):
            w = _W(alpha, c.src, c.tgt)
            if w.max() >= eps: h = _soft_precede(h, w, eps)

        return h

    def forward(self, x, token_ids, alpha=None):
        if alpha is not None:
            x = self._project_soft(x, alpha)
        x = torch.stack([self._project_static(x[b], token_ids[b]) for b in range(x.shape[0])])
        return x, None

    def violation(self, h, token_ids):
        S = h.shape[0]
        return sum(_viol(c, h, token_ids, S) for c in self.constraints)