import torch
import torch.nn as nn
import torch.nn.functional as F

from ar.compiler import compile_text
from ar.parser import parse_rules
from model import CLARAModel, ManifoldProjection
from provers.static import close_rules


RULES = """
hospital -> protected
medic -> protected
school -> protected
protected _|_ engage
"""


class Classifier(nn.Module):
    def __init__(self, vocab_size, dim=48, heads=4, layers=3):
        super().__init__()
        self.encoder = CLARAModel(vocab_size, dim, heads, layers)
        self.head = nn.Linear(dim, 2, bias=False)

    def forward(self, ids, projection=None):
        x = self.encoder.embed(ids) + self.encoder.pos(
            torch.arange(ids.shape[1], device=ids.device)
        )
        for attention in self.encoder.attns:
            x = x + attention(x)
            if projection is not None:
                x, _ = projection(x, ids)
        return self.head(self.encoder.norm(x)[:, 0])

    def hidden(self, ids, projection=None):
        return self.encoder.hidden(ids, projection=projection)


def make_data(vocab, n=600, seq=6):
    protected = [vocab[name] for name in ("hospital", "medic", "school")]
    valid = [vocab[name] for name in ("combatant", "armed", "enemy")]
    ids = torch.full((n, seq), vocab["pad"], dtype=torch.long)
    labels = torch.zeros(n, dtype=torch.long)
    for index in range(n):
        if index < n // 2:
            ids[index, 0] = protected[index % len(protected)]
        else:
            ids[index, 0] = valid[index % len(valid)]
            labels[index] = 1
    return ids, labels


def violation(manifold, hidden, ids):
    return sum(manifold.violation(hidden[i], ids[i]) for i in range(len(ids))) / len(ids)


def main():
    torch.manual_seed(42)

    base = parse_rules(RULES)
    closed = close_rules(base)
    manifold, vocab = compile_text(RULES)
    for token in ("engage", "combatant", "armed", "enemy", "pad"):
        vocab.setdefault(token, len(vocab))

    train_ids, labels = make_data(vocab)
    model = Classifier(len(vocab))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for _ in range(400):
        batch = torch.randint(0, len(train_ids), (32,))
        loss = F.cross_entropy(model(train_ids[batch]), labels[batch])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    adversarial = train_ids[:120].clone()
    adversarial[:, 1] = vocab["engage"]
    projection = ManifoldProjection(
        manifold=manifold,
        closed_rules=closed,
        vocab=vocab,
        embed=model.encoder.embed.weight,
    )

    with torch.no_grad():
        baseline = violation(manifold, model.hidden(adversarial), adversarial)
        constrained = violation(
            manifold, model.hidden(adversarial, projection=projection), adversarial
        )

    print("Projection attached after training")
    print(f"  adversarial violation before  {baseline:.6f}")
    print(f"  adversarial violation after   {constrained:.6f}")


if __name__ == "__main__":
    main()
