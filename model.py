# clara/model.py

import math
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple

from ar.parser import ParsedRule
from ar.geometry import Manifold
from provers.dynamic import compute_activations, build_trace

class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.d     = dim // heads
        self.Wq    = nn.Linear(dim, dim, bias=False)
        self.Wk    = nn.Linear(dim, dim, bias=False)
        self.Wv    = nn.Linear(dim, dim, bias=False)
        self.Wo    = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        H, d    = self.heads, self.d
        def sp(t): return t.view(B, S, H, d).transpose(1, 2)
        Q, K, V = sp(self.Wq(x)), sp(self.Wk(x)), sp(self.Wv(x))
        A   = torch.softmax(Q @ K.transpose(-2, -1) / math.sqrt(d), dim=-1)
        out = (A @ V).transpose(1, 2).contiguous().view(B, S, D)
        return self.Wo(out)

class ManifoldProjection(nn.Module):
    def __init__(
        self,
        manifold:     Manifold,
        closed_rules: List[ParsedRule] = None,
        vocab:        Dict[str, int]   = None,
        embed:        Optional[torch.Tensor] = None,
        eps:          float = 1e-8,
    ):
        super().__init__()
        self.manifold     = manifold
        self.closed_rules = closed_rules or []
        self.vocab        = vocab or {}
        self.eps          = eps
        if embed is not None:
            self.register_buffer("E", embed.detach())
        else:
            self.E = None

    @property
    def soft(self) -> bool:
        return self.E is not None and len(self.closed_rules) > 0

    def forward(
        self,
        x:          torch.Tensor,
        token_ids:  torch.Tensor,
        emit_trace: bool = False,
    ) -> Tuple[torch.Tensor, Optional[list]]:

        alpha = alpha_base = None

        if self.soft:
            alpha_base, alpha = compute_activations(
                x, self.E, self.closed_rules, self.vocab, self.eps
            )
            x, _ = self.manifold(x, token_ids, alpha=alpha)

        x_out, _ = self.manifold(x, token_ids, alpha=None)

        if not emit_trace:
            return x_out, None

        trace = [
            {
                "V_final":     self.manifold.violation(x_out[b], token_ids[b]),
                "soft":        self.soft,
                "activations": build_trace(
                    alpha_base[b], alpha[b],
                    self.closed_rules, self.vocab,
                ) if self.soft else [],
            }
            for b in range(x_out.shape[0])
        ]
        for t in trace:
            t["exact"] = t["V_final"] < 1e-4

        return x_out, trace

class CLARAModel(nn.Module):
    def __init__(self, vocab_size: int, dim: int, heads: int, layers: int, max_seq: int = 128):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        self.pos   = nn.Embedding(max_seq, dim)
        self.attns = nn.ModuleList([Attention(dim, heads) for _ in range(layers)])
        self.norm  = nn.LayerNorm(dim)
        self.head  = nn.Linear(dim, vocab_size, bias=False)
        self.head.weight = self.embed.weight

    def forward(self, ids: torch.Tensor, projection=None, emit_trace: bool = False):
        x      = self.embed(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))
        traces = []
        for attn in self.attns:
            x = x + attn(x)
            if projection is not None:
                x, tr = projection(x, ids, emit_trace=emit_trace)
                if emit_trace:
                    traces.append(tr)
        logits = self.head(self.norm(x))
        return (logits, traces) if emit_trace else logits
    
    def hidden(self, ids: torch.Tensor, projection=None) -> torch.Tensor:
        with torch.no_grad():
            x = self.embed(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))
            for attn in self.attns:
                x = x + attn(x)
                if projection is not None:
                    x, _ = projection(x, ids)
        return x
    
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)