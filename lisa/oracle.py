"""Batch, binary64 reference for one causal attention head (no GGML or scheduler)."""

import math


def _project(tokens, matrix):
    rows, width = matrix.shape
    weights = [matrix.values[i * width:(i + 1) * width] for i in range(rows)]
    return [[math.fsum(x * w for x, w in zip(token.values, row, strict=True))
             for row in weights] for token in tokens]


def attention(fixture, run: str) -> list[list[float]]:
    """Evaluate every position of the full sequence with a lower-triangular mask."""
    xs = fixture.streams[run]
    q, k, v = (_project(xs, fixture.parameters[name]) for name in ("Wq", "Wk", "Wv"))
    scale = math.sqrt(fixture.parameters["Wq"].shape[0])

    outputs = []
    for t, query in enumerate(q):
        logits = [math.fsum(x * y for x, y in zip(query, key, strict=True)) / scale
                  for key in k[:t + 1]]
        largest = max(logits)
        numerator = [math.exp(score - largest) for score in logits]
        denominator = math.fsum(numerator)
        outputs.append([
            math.fsum(p * value[j] for p, value in zip(numerator, v[:t + 1], strict=True)) / denominator
            for j in range(fixture.parameters["Wv"].shape[0])
        ])
    return outputs
