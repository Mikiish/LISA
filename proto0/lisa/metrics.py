"""FP32 payload accounting at the worker boundary, excluding frame headers."""

from collections import Counter
from dataclasses import dataclass, field
import math


@dataclass
class Traffic:
    placements: Counter = field(default_factory=Counter)
    cross_worker_operands: int = 0
    cross_worker_bytes: int = 0
    sent_bytes: int = 0
    received_bytes: int = 0

    def dispatch(self, job):
        self.placements[job.worker] += 1
        for ref in job.args:
            size = 4 * math.prod(ref.shape)
            self.sent_bytes += size
            if ref.location not in ("host", job.worker):
                self.cross_worker_operands += 1
                self.cross_worker_bytes += size

    def complete(self, ref):
        self.received_bytes += 4 * math.prod(ref.shape)

    def report(self):
        return {**vars(self), "placements": dict(self.placements)}
