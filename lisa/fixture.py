"""Input data for the example and for file-backed inference runs."""

import json
import hashlib
import math
import random
from dataclasses import dataclass
from pathlib import Path

from .workers import Tensor


@dataclass
class Fixture:
    parameters: dict[str, Tensor]
    streams: dict[str, list[Tensor]]

    def digest(self):
        """Hash effective FP32 inputs independent of JSON layout and parameter key order."""
        data = {"parameters": {k: t.values for k, t in self.parameters.items()},
                "runs": {k: [t.values for t in tokens] for k, tokens in self.streams.items()}}
        return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                                         allow_nan=False).encode()).hexdigest()


def four_streams(fixture):
    """Reproduce the four cyclic shifts used for the five-token placement trials."""
    if len(fixture.streams) != 1:
        raise ValueError("--four-streams needs a fixture with one base stream")
    tokens, = fixture.streams.values()
    streams = {}
    for i in range(4):
        offset = i % len(tokens) if tokens else 0
        streams[f"flow{i}"] = tokens[offset:] + tokens[:offset]
    return Fixture(fixture.parameters, streams)


def demo(program, length=5):
    """Reproducible, asymmetric matrices and inputs, local to the data plane."""
    rng = random.Random(731)

    def tensor(shape):
        return Tensor(shape, tuple(rng.randint(-12, 12) / 8 for _ in range(math.prod(shape))))

    parameters = {name: tensor(shape) for name, shape in program.parameters.items()}
    return Fixture(parameters, {"demo": [tensor(program.shape(program.input, t))
                                         for t in range(length)]})


def load_fixture(path: Path, program):
    """Read flat row-major FP32 data. Shapes come from the validated program."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) != {"parameters", "runs"}:
        raise ValueError("fixture requires parameters and runs")
    if not isinstance(data["parameters"], dict) or data["parameters"].keys() != program.parameters.keys():
        raise ValueError("fixture parameters do not match the program")
    if not isinstance(data["runs"], dict) or not data["runs"]:
        raise ValueError("fixture requires at least one named run")

    def tensor(values, shape):
        if not isinstance(values, list) or len(values) != math.prod(shape):
            raise ValueError(f"expected a flat array for shape {shape}")
        return Tensor(shape, tuple(values))

    parameters = {name: tensor(data["parameters"][name], shape)
                  for name, shape in program.parameters.items()}
    streams = {}
    for run, tokens in data["runs"].items():
        if not run or not isinstance(tokens, list):
            raise ValueError("each run needs a name and a list of input tensors")
        streams[run] = [tensor(values, program.shape(program.input, t))
                        for t, values in enumerate(tokens)]
    return Fixture(parameters, streams)
