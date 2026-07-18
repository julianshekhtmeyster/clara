# clara/ar/compiler.py

from typing import Dict, List, Optional, Tuple

from ar.parser   import ParsedRule, RType
from provers.static   import close_rules
from ar.geometry import CType, Manifold

_RTYPE_TO_CTYPE: Dict[RType, CType] = {
    RType.PERP:    CType.PERP,
    RType.ALIGN:   CType.ALIGN,
    RType.PRECEDE: CType.PRECEDE,
    RType.IMPLY:   CType.IMPLY,
    RType.EITHER:  CType.EITHER,
    RType.NEGATE:  CType.NEGATE,
}

def _all_tokens(rules: List[ParsedRule]) -> List[str]:
    seen = {}
    for r in rules:
        for name in ([r.src, r.tgt] + ([r.condition] if r.condition else [])):
            if name not in seen:
                seen[name] = len(seen)
    return list(seen.keys())

def build_vocab(rules: List[ParsedRule], vocab: Optional[Dict[str, int]] = None) -> Dict[str, int]:
    result  = dict(vocab or {})
    next_id = max(result.values(), default=-1) + 1
    for name in _all_tokens(rules):
        if name not in result:
            result[name] = next_id
            next_id += 1
    return result

def compile_rules(
    rules:      List[ParsedRule],
    vocab:      Optional[Dict[str, int]] = None,
    run_prover: bool = True,
) -> Tuple[Manifold, Dict[str, int]]:
    closed     = close_rules(rules) if run_prover else rules
    full_vocab = build_vocab(closed, vocab)

    seen_perp = set()
    deduped   = []
    for r in closed:
        if r.rtype == RType.PERP:
            key = (min(r.src, r.tgt), max(r.src, r.tgt))
            if key in seen_perp:
                continue
            seen_perp.add(key)
        deduped.append(r)

    m = Manifold()
    for r in deduped:
        s, t = full_vocab[r.src], full_vocab[r.tgt]
        if r.rtype == RType.WHEN:
            m.when(cond=full_vocab[r.condition], inner=_RTYPE_TO_CTYPE[r.inner], s=s, t=t)
        else:
            getattr(m, r.rtype.name.lower())(s, t)

    return m, full_vocab

def compile_text(text: str, vocab: Optional[Dict[str, int]] = None) -> Tuple[Manifold, Dict[str, int]]:
    from ar.parser import parse_rules
    return compile_rules(parse_rules(text), vocab=vocab)