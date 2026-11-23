"""Split an existing NVTX/CUDA Nsight trace by first-token and decode stages."""
import bisect
import collections
import csv
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "obj/batch32-profile"
db = sqlite3.connect(f"file:{ROOT / 'batch32.sqlite'}?mode=ro", uri=True)
ranges = collections.defaultdict(list)
for start, end, name, tid in db.execute(
        "SELECT start,end,text,globalTid FROM NVTX_EVENTS WHERE eventType=59 AND end IS NOT NULL"):
    ranges[name].append((start, end, tid))
for values in ranges.values():
    values.sort()
starts = {name: [r[0] for r in values] for name, values in ranges.items()}


def containing(name, start, end, tid):
    index = bisect.bisect_right(starts.get(name, []), start) - 1
    if index >= 0:
        left, right, thread = ranges[name][index]
        if left <= start <= end <= right and thread == tid:
            return index
    return None


stages = []
repeats = len(ranges["model.decode_batch"])
assert repeats == 3
for left, right, tid in ranges["model.decode_batch"]:
    output = [r for r in ranges["CPU greedy/output"] if left <= r[0] < r[1] <= right]
    assert len(output) == 8
    split = output[0][1]
    stages.extend([(left, split, tid, "prefill"), (split, right, tid, "decode")])


def phase(start, end, tid):
    matches = [p for left, right, thread, p in stages
               if left <= start <= end <= right and thread == tid]
    assert len(matches) == 1, (start, end, matches)
    return matches[0]


kernel_times = collections.defaultdict(lambda: [0, 0])
categories = collections.defaultdict(int)
matmuls = collections.defaultdict(lambda: [0, 0])
functions = collections.defaultdict(lambda: [0, 0, 0])
gpu_phase = collections.Counter()
sql = """SELECT k.start,k.end,s.value,r.start,r.end,r.globalTid
         FROM CUPTI_ACTIVITY_KIND_KERNEL k
         JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON k.correlationId=r.correlationId
         JOIN StringIds s ON k.demangledName=s.id"""
rows = list(db.execute(sql))
assert db.execute("SELECT count(DISTINCT globalPid) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0] == 1
assert len(rows) == db.execute("SELECT count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]
for gpu_start, gpu_end, name, start, end, tid in rows:
    p = phase(start, end, tid)
    duration = gpu_end - gpu_start
    gpu_phase[p] += duration
    kernel_times[p, name][0] += duration
    kernel_times[p, name][1] += 1
    inside = {n: containing(n, start, end, tid) for n in ranges}
    if inside["PhiMoE::forward"] is not None:
        category = "MoE"
    elif inside["PhiAttention::forward"] is not None:
        category = "Attention"
    elif inside["Linear::forward"] is not None:
        category = "LM Head"
    elif inside["ops::layer_norm"] is not None:
        category = "LayerNorm"
    elif inside["ops::add_inplace"] is not None:
        category = "Residual add"
    else:
        category = next(n for n in ["embedding_kernel", "last_rows_kernel", "restore_prefix_kernel"] if n in name)
    categories[p, category] += duration
    for n, index in inside.items():
        if index is not None and n != "model.decode_batch":
            functions[p, n][2] += duration
    expert = inside["ops::grouped_matmul"]
    if expert is not None:
        # PhiMoE always calls grouped_matmul in W1, W3, W2 order.
        operation = ["MoE W1", "MoE W3", "MoE W2"][expert % 3]
    elif inside.get("ops::matmul") is not None or inside.get("ops::matmul_transposed") is not None:
        operation = ("QKV" if inside["Linear::forward"] is None else "O projection") if category == "Attention" else "LM Head"
    elif "router_scores_kernel" in name:
        operation = "Router"
    else:
        continue
    matmuls[p, operation][0] += duration
    matmuls[p, operation][1] += 1

for name, values in ranges.items():
    for left, right, tid in values:
        if name == "model.decode_batch":
            continue
        p = phase(left, right, tid)
        functions[p, name][0] += right - left
        functions[p, name][1] += 1


def write(name, rows):
    with (ROOT / name).open("w") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


summary = []
for p in ["prefill", "decode"]:
    for operation in ["QKV", "O projection", "Router", "MoE W1", "MoE W3", "MoE W2"]:
        assert matmuls[p, operation][1] == repeats * (32 if p == "prefill" else 224)
    assert sum(v for (stage, _), v in categories.items() if stage == p) == gpu_phase[p]
    wall = sum(right - left for left, right, _, stage in stages if stage == p)
    forward = functions[p, f"model.forward/{p}"]
    summary.append(dict(phase=p,forward_calls_per_batch=forward[1] / repeats,
                        stage_wall_ms=wall / repeats / 1e6,forward_wall_ms=forward[0] / repeats / 1e6,
                        gpu_kernel_ms=gpu_phase[p] / repeats / 1e6))
assert sum(right - left for left, right, _, _ in stages) == sum(r[1] - r[0] for r in ranges["model.decode_batch"])
write("phase_summary.csv", summary)
write("phase_categories.csv", [dict(phase=p,category=n,gpu_ms=t / repeats / 1e6)
                                    for (p, n), t in sorted(categories.items())])
write("phase_matmuls.csv", [dict(phase=p,operation=n,gpu_ms=t / repeats / 1e6,calls=c / repeats)
                                 for (p, n), (t, c) in sorted(matmuls.items())])
write("phase_kernels.csv", [dict(phase=p,kernel=n,gpu_ms=t / repeats / 1e6,calls=c / repeats)
                                 for (p, n), (t, c) in sorted(kernel_times.items())])
write("phase_functions.csv", [dict(phase=p,function=n,cpu_wall_ms=cpu / repeats / 1e6,
                                    calls=c / repeats,gpu_kernel_ms=gpu / repeats / 1e6)
                                   for (p, n), (cpu, c, gpu) in sorted(functions.items())])
print(json.dumps(summary, indent=2))
for table in ["phase_categories.csv", "phase_matmuls.csv"]:
    print(table)
    print((ROOT / table).read_text())
