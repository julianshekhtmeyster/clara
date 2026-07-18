import torch

from ar.compiler import compile_text
from ar.parser import RType, parse_rules
from provers.dynamic import compute_activations
from provers.static import close_rules


def test_parser_accepts_ascii_syntax():
    rule = parse_rules("alpha _|_ beta\nalpha -> beta\n")[0]
    assert rule.rtype is RType.PERP
    assert str(rule) == "alpha ⊥ beta"


def test_closure_derives_orthogonality():
    rules = parse_rules("hospital -> protected\nprotected _|_ engage")
    closed = close_rules(rules)
    assert any(str(rule) == "hospital ⊥ engage" for rule in closed)


def test_projection_removes_derived_violation():
    manifold, vocab = compile_text("hospital -> protected\nprotected _|_ engage")
    ids = torch.tensor([[vocab["hospital"], vocab["engage"], vocab["protected"]]])
    torch.manual_seed(0)
    hidden = torch.randn(1, 3, 12)

    projected, _ = manifold(hidden, ids)

    assert manifold.violation(projected[0], ids[0]) < 1e-8


def test_conditional_constraint_requires_its_token():
    manifold, vocab = compile_text("signal -> (source _|_ target)")
    torch.manual_seed(1)
    hidden = torch.randn(1, 3, 12)
    absent = torch.tensor([[vocab["source"], vocab["target"], vocab["target"]]])
    present = torch.tensor([[vocab["signal"], vocab["source"], vocab["target"]]])

    without_signal, _ = manifold(hidden, absent)
    with_signal, _ = manifold(hidden, present)

    assert torch.allclose(without_signal, hidden)
    assert manifold.violation(with_signal[0], present[0]) < 1e-8


def test_dynamic_activations_propagate_implication():
    rules = parse_rules("hospital -> protected")
    vocab = {"hospital": 0, "protected": 1}
    embeddings = torch.eye(2)
    hidden = torch.tensor([[1.0, 0.0]])

    base, propagated = compute_activations(hidden, embeddings, close_rules(rules), vocab)

    assert base[0, vocab["protected"]] == 0
    assert propagated[0, vocab["protected"]] == propagated[0, vocab["hospital"]]
