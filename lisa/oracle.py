"""Binary64 batch references for the example programs, independent of GGML and LISA."""

import math


def _project(rows, matrix):
    count, width = matrix.shape
    weights = [matrix.values[i * width:(i + 1) * width] for i in range(count)]
    return [[math.fsum(x * w for x, w in zip(row, weight, strict=True))
             for weight in weights] for row in rows]


def _head(rows, wq, wk, wv):
    q, k, v = (_project(rows, weight) for weight in (wq, wk, wv))
    scale = math.sqrt(wq.shape[0])
    outputs = []
    for t, query in enumerate(q):
        logits = [math.fsum(x * y for x, y in zip(query, key, strict=True)) / scale
                  for key in k[:t + 1]]
        largest = max(logits)
        numerator = [math.exp(score - largest) for score in logits]
        denominator = math.fsum(numerator)
        outputs.append([
            math.fsum(p * value[j] for p, value in zip(numerator, v[:t + 1], strict=True)) / denominator
            for j in range(wv.shape[0])
        ])
    return outputs, k, v


def attention(fixture, run: str) -> list[list[float]]:
    """Evaluate every position of one head with a lower-triangular mask."""
    rows = [token.values for token in fixture.streams[run]]
    outputs, _, _ = _head(rows, *(fixture.parameters[name] for name in ("Wq", "Wk", "Wv")))
    return outputs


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


def block(fixture, run: str) -> dict[str, list[list[float]]]:
    """Evaluate the pre-norm block. Each entry holds one row per input position.

    The keys/values entries are the complete KV matrices, including their
    last row. Their first t rows are the expected cache at logical time t.
    """
    p = fixture.parameters
    tokens = [token.values for token in fixture.streams[run]]
    normalized = _rms_norm(tokens, p["gAttn"])
    result = {}
    for i in (0, 1):
        output, keys, values = _head(normalized, p[f"Wq{i}"], p[f"Wk{i}"], p[f"Wv{i}"])
        result[f"h{i}"] = output
        result[f"h{i}.keys"] = keys
        result[f"h{i}.values"] = values

    heads = [a + b for a, b in zip(result["h0"], result["h1"], strict=True)]
    residual = _add(tokens, _project(heads, p["Wo"]))
    normalized = _rms_norm(residual, p["gMlp"])
    gates, up = (_project(normalized, p[name]) for name in ("Wgate", "Wup"))
    hidden = [[_silu(g) * u for g, u in zip(gate_row, up_row, strict=True)]
              for gate_row, up_row in zip(gates, up, strict=True)]
    mlp = _project(hidden, p["Wdown"])
    result.update(residual=residual, mlp=mlp, output=_add(residual, mlp))
    return result
