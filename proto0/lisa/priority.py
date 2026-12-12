"""Turn a short-lived attention scheduling priority into a legal dispatch."""

import math


BRANCHES = {
    "keys": {"q", "k", "prefix_k", "scores", "weights"},
    "values": {"v", "prefix_v", "output"},
}
PRIORITIES = ("locality", "oldest", *BRANCHES)


def leaf_instances(program):
    paths = {rule.instance_path for rule in program.rules if rule.instance_path}
    parents = {p[:i] for p in paths for i in range(1, len(p))}
    return sorted(".".join(p) for p in paths - parents)


def priorities_for(observation):
    if "focus_instances" not in observation:
        return PRIORITIES
    return ("locality", "oldest", *("focus:" + path for path in observation["focus_instances"]))


def remote_bytes(job, worker):
    return sum(4 * math.prod(ref["shape"]) for ref in job["inputs"]
               if ref["location"] not in ("host", worker))


def priority_snapshot(observation):
    """Reduce any number of ready activations to one row per focus instance plus shared rules."""
    groups = {}
    for job in observation["ready"]:
        instance = job.get("instance", "")
        name = instance if instance in observation["focus_instances"] else "(shared)"
        row = groups.setdefault(name, {"ready": 0, "min_t": job["t"], "min_bytes": {}})
        row["ready"] += 1
        row["min_t"] = min(row["min_t"], job["t"])
        for worker in observation["idle"]:
            size = remote_bytes(job, worker)
            row["min_bytes"][worker] = min(size, row["min_bytes"].get(worker, size))
    return {"observation": observation["observation"], "groups": groups,
            "idle": observation["idle"], "busy_count": len(observation["busy"])}


def dispatch_for(priority, observation):
    """Rank the currently admissible pairs. Host operands are available to both workers."""
    if priority not in priorities_for(observation):
        raise ValueError(f"unknown priority: {priority}")
    pairs = []
    for order, job in enumerate(observation["ready"]):
        for worker in observation["idle"]:
            size = remote_bytes(job, worker)
            if priority == "locality":
                rank = (size, job["t"])
            else:
                off_branch = priority in BRANCHES and job["rule"] not in BRANCHES[priority]
                if priority.startswith("focus:"):
                    off_branch = job.get("instance") != priority.removeprefix("focus:")
                rank = (off_branch, job["t"], size)
            pairs.append((rank, order, worker, job["activation"]))
    _, _, worker, activation = min(pairs)
    return {"observation": observation["observation"], "activation": activation, "worker": worker}
