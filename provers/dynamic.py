# clara/provers/dynamic.py

import torch
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Dict, List, Tuple

from ar.parser import ParsedRule, RType

def base_activations(h, E, eps=1e-8):
    h_norm = F.normalize(h, dim=-1, eps=eps)
    e_norm = F.normalize(E, dim=-1, eps=eps)
    return F.relu(h_norm @ e_norm.T)


def propagate(alpha, closed_rules, vocab):
    edges = [
        (vocab[r.src], vocab[r.tgt])
        for r in closed_rules
        if r.rtype == RType.IMPLY
        and r.src in vocab and r.tgt in vocab
    ]
    if not edges:
        return alpha

    cols = list(alpha.unbind(-1))
    for src_id, tgt_id in edges:
        cols[tgt_id] = torch.max(cols[tgt_id], cols[src_id])
    return torch.stack(cols, dim=-1)


def compute_activations(h, E, closed_rules, vocab, eps=1e-8):
    alpha_base = base_activations(h, E, eps)
    alpha_prop = propagate(alpha_base, closed_rules, vocab)
    return alpha_base, alpha_prop


def pair_weight(alpha, sp, tp, src_id, tgt_id):
    return alpha[sp, src_id] * alpha[tp, tgt_id]

def negate_weight(alpha, sp, tp, src_id, tgt_id):
    return (1.0 - alpha[sp, src_id]) * alpha[tp, tgt_id]

def when_weight(alpha, cp, sp, tp, cond_id, src_id, tgt_id):
    return alpha[cp, cond_id] * alpha[sp, src_id] * alpha[tp, tgt_id]


@dataclass
class ActivationTrace:
    rule:    str
    src_pos: int
    tgt_pos: int
    weight:  float
    derived: bool

    def __str__(self):
        tag = "[derived]" if self.derived else "[base]"
        return (f"  {self.rule:<40}  "
                f"pos({self.src_pos},{self.tgt_pos})  "
                f"w={self.weight:.3f}  {tag}")


def build_trace(alpha_base, alpha_prop, closed_rules, vocab, threshold=0.05):
    S = alpha_prop.shape[0]
    traces = []

    for rule in closed_rules:
        if rule.rtype not in (RType.PERP, RType.ALIGN, RType.PRECEDE,
                              RType.IMPLY, RType.EITHER, RType.NEGATE):
            continue
        src_id = vocab.get(rule.src)
        tgt_id = vocab.get(rule.tgt)
        if src_id is None or tgt_id is None:
            continue

        for sp in range(S):
            for tp in range(S):
                if sp == tp:
                    continue

                if rule.rtype == RType.NEGATE:
                    w = negate_weight(alpha_prop, sp, tp, src_id, tgt_id).item()
                else:
                    w = pair_weight(alpha_prop, sp, tp, src_id, tgt_id).item()

                if w < threshold:
                    continue

                src_derived = (alpha_prop[sp, src_id].item() >
                               alpha_base[sp, src_id].item() + 1e-6)
                tgt_derived = (alpha_prop[tp, tgt_id].item() >
                               alpha_base[tp, tgt_id].item() + 1e-6)
                traces.append(ActivationTrace(
                    rule    = str(rule),
                    src_pos = sp,
                    tgt_pos = tp,
                    weight  = w,
                    derived = src_derived or tgt_derived,
                ))

    return sorted(traces, key=lambda t: -t.weight)