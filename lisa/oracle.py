"""Binary64 batch references for the example programs, independent of GGML and LISA."""

import math


def _project(rows, matrix):
    count, width = matrix.shape
    weights = [matrix.values[i * width:(i + 1) * width] for i in range(count)]
    return [[math.fsum(x * w for x, w in zip(row, weight, strict=True))
             for weight in weights] for row in rows]


def _head(rows, wq, wk, wv, *, include_scores=False):
    q, k, v = (_project(rows, weight) for weight in (wq, wk, wv))
    scale = math.sqrt(wq.shape[0])
    scores, weights, outputs = [], [], []
    for t, query in enumerate(q):
        logits = [math.fsum(x * y for x, y in zip(query, key, strict=True)) / scale
                  for key in k[:t + 1]]
        largest = max(logits)
        numerator = [math.exp(score - largest) for score in logits]
        denominator = math.fsum(numerator)
        if include_scores:
            scores.append(logits)
            weights.append([p / denominator for p in numerator])
        outputs.append([
            math.fsum(p * value[j] for p, value in zip(numerator, v[:t + 1], strict=True)) / denominator
            for j in range(wv.shape[0])
        ])
    result = {"q": q, "keys": k, "values": v, "output": outputs}
    if include_scores:
        result.update(scores=scores, weights=weights)
    return result


def attention(fixture, run: str) -> list[list[float]]:
    """Evaluate every position of one head with a lower-triangular mask."""
    rows = [token.values for token in fixture.streams[run]]
    return _head(rows, *(fixture.parameters[name] for name in ("Wq", "Wk", "Wv")))["output"]


def _rms_norm(rows, gain):
    result = []
    for row in rows:
        rms = math.sqrt(math.fsum(x * x for x in row) / len(row) + 1e-5)
        result.append([x * g / rms for x, g in zip(row, gain.values, strict=True)])
    return result


def _add(left, right):
    return [[x + y for x, y in zip(a, b, strict=True)] for a, b in zip(left, right, strict=True)]


def _silu(x):
    if x >= 0:
        return x / (1 + math.exp(-x))
    exp_x = math.exp(x)
    return x * exp_x / (1 + exp_x)


def block(fixture, run: str, *, include_scores=False) -> dict[str, list[list[float]]]:
    """Evaluate the pre-norm block. Each entry holds one row per input position.

    h0, h1, ... are the per-head outputs in concatenation order. h0.q,
    h0.keys and h0.values are projections of the normalized rows. At logical
    time t the cache contains the first t rows, and attention includes row t.
    With include_scores, h0.scores and h0.weights have t + 1 entries in row t.
    """
    p = fixture.parameters
    tokens = [token.values for token in fixture.streams[run]]
    normalized = _rms_norm(tokens, p["gAttn"])
    result = {"norm_attn": normalized}
    head_count = p["Wo"].shape[1] // p["Wv0"].shape[0]
    head_outputs = []
    for i in range(head_count):
        head = _head(normalized, p[f"Wq{i}"], p[f"Wk{i}"], p[f"Wv{i}"], include_scores=include_scores)
        head_outputs.append(head["output"])
        result[f"h{i}"] = head["output"]
        result.update({f"h{i}.{name}": values for name, values in head.items() if name != "output"})

    heads = [[x for row in rows for x in row] for rows in zip(*head_outputs, strict=True)]
    if head_count == 4:
        width = 2 * p["Wv0"].shape[0]
        result["heads01"] = [row[:width] for row in heads]
        result["heads23"] = [row[width:] for row in heads]
    attention = _project(heads, p["Wo"])
    residual = _add(tokens, attention)
    normalized = _rms_norm(residual, p["gMlp"])
    gates, up = (_project(normalized, p[name]) for name in ("Wgate", "Wup"))
    activated = [[_silu(g) for g in row] for row in gates]
    hidden = [[a * u for a, u in zip(act_row, up_row, strict=True)]
              for act_row, up_row in zip(activated, up, strict=True)]
    mlp = _project(hidden, p["Wdown"])
    result.update(heads=heads, attention=attention, residual=residual, norm_mlp=normalized,
                  gate=gates, up=up, activated=activated, gated=hidden, mlp=mlp,
                  output=_add(residual, mlp))
    return result
