#!/usr/bin/env python3
"""Trace atomic dequeue snapshots in test copies; submission sources stay intact."""
import csv
import json
import re
import shlex
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "obj/dispatch-trace"
SAVED = ROOT / "tests/dispatch_trace_results"
SEEDS = range(42, 47)


def replace_once(source, old, new):
    assert source.count(old) == 1, old
    return source.replace(old, new, 1)


def build(out=OUT, instrument=None):
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(["make", "-j4"], cwd=ROOT, check=True)
    model = (ROOT / "src/model.cu").read_text()
    model = "void dispatch_trace_set_gpu(int);\nvoid dispatch_trace_write();\n" + model
    model = replace_once(model, "    auto serve = [&](int worker) {",
                         "    auto serve = [&](int worker) {\n        dispatch_trace_set_gpu(worker);")
    model = replace_once(model, "    for (auto& worker : workers) worker.join();",
                         "    for (auto& worker : workers) worker.join();\n    dispatch_trace_write();")
    model = replace_once(model, '    check_cuda_error(cudaSetDevice(device), "model cudaSetDevice");',
                         '''    check_cuda_error(cudaSetDevice(device), "model cudaSetDevice");
    int global_rank = 0, hostname_length = 0;
    char hostname[MPI_MAX_PROCESSOR_NAME];
    MPI_Comm_rank(MPI_COMM_WORLD, &global_rank);
    MPI_Get_processor_name(hostname, &hostname_length);
    std::fprintf(stderr, "TRACE_GPU rank=%d host=%s device=%d\\n", global_rank, hostname, device);''')

    env = "#include <iomanip>\n" + (ROOT / "src/online_env.cpp").read_text()
    env = replace_once(env, "class RequestQueue {", '''struct DispatchTrace {
    double time;
    int gpu;
    std::size_t batch, remaining;
};
thread_local int dispatch_gpu = -1;
std::vector<DispatchTrace> dispatch_events;

class RequestQueue {''')
    env = replace_once(env, "         states_(shared.result.rows.size(),0) {}", '''         states_(shared.result.rows.size(),0) {
        dispatch_events.clear();
        dispatch_events.reserve(shared.result.rows.size());
    }''')
    env = replace_once(env, "        return n;\n    }\n    void submit", '''        if (n) dispatch_events.push_back({seconds(now-origin_), dispatch_gpu, n, pending_.size()});
        return n;
    }
    void submit''')
    env = replace_once(env, "std::size_t online_pending_requests()", '''void dispatch_trace_set_gpu(int gpu) { dispatch_gpu = gpu; }
void dispatch_trace_write() {
    const char* path = std::getenv("MC_DISPATCH_TRACE");
    if (!path) return;
    std::ofstream file(path);
    if (!file) throw std::runtime_error("cannot open dispatch trace");
    file << "event,time_s,gpu_rank,batch_size,queue_before,queue_after\\n" << std::setprecision(12);
    std::size_t sequence = 0;
    for (const auto& event : dispatch_events)
        file << ++sequence << ',' << event.time << ',' << event.gpu << ',' << event.batch
             << ',' << event.batch + event.remaining << ',' << event.remaining << '\\n';
    if (!file) throw std::runtime_error("cannot write dispatch trace");
}

std::size_t online_pending_requests()''')

    cap = int(re.search(r"constexpr int max_batch_size = (\d+);", model)[1])
    dynamic = "const auto batch_limit =" in model
    (out / "config.json").write_text(json.dumps(dict(max_batch_size=cap, dynamic=dynamic)))
    if dynamic:
        model = "void dispatch_trace_set_policy(unsigned long long, unsigned long long);\n" + model
        model = replace_once(model, "                    if (!online_dequeue_requests",
                             "                    dispatch_trace_set_policy(pending, batch_limit);\n                    if (!online_dequeue_requests")
        env = replace_once(env, "    std::size_t batch, remaining;", "    std::size_t batch, remaining, policy_pending, policy_limit;")
        env = replace_once(env, "thread_local int dispatch_gpu = -1;", "thread_local int dispatch_gpu = -1;\nthread_local std::size_t policy_pending = 0, policy_limit = 0;")
        env = replace_once(env, "dispatch_gpu, n, pending_.size()}", "dispatch_gpu, n, pending_.size(), policy_pending, policy_limit}")
        env = replace_once(env, "void dispatch_trace_set_gpu(int gpu)", "void dispatch_trace_set_policy(unsigned long long pending, unsigned long long limit) { policy_pending = pending; policy_limit = limit; }\nvoid dispatch_trace_set_gpu(int gpu)")
        env = replace_once(env, "queue_before,queue_after\\n", "queue_before,queue_after,policy_pending,policy_limit\\n")
        env = replace_once(env, "<< event.remaining << '\\n';", "<< event.remaining << ',' << event.policy_pending << ',' << event.policy_limit << '\\n';")

    if instrument:
        model, env = instrument(model, env)

    mpi_flags = shlex.split(subprocess.check_output(["mpicc", "--showme:compile"], text=True))
    flags = ["-std=c++17", "-O3", "-arch=sm_86", "-Xcompiler=-Wall", "-Xcompiler=-Wextra",
             "-Xcompiler=-march=native", "-Xcompiler=-fopenmp", "-Xcompiler=-pthread",
             "-I/usr/local/cuda/include", "-Iinclude", *mpi_flags]
    for name, source in [("model", model), ("online_env", env)]:
        path = out / (name + ".cu")
        path.write_text(source)
        subprocess.run(["/usr/local/cuda/bin/nvcc", *flags, "-c", str(path),
                        "-o", str(out / (name + ".o"))], cwd=ROOT, check=True)
    objects = ["obj/main.o", str(out / "model.o"), str(out / "online_env.o"),
               "obj/layer.o", "obj/tensor.o", "obj/model_loader.o"]
    subprocess.run(["mpicxx", "-std=c++17", "-O3", "-fopenmp", "-pthread", *objects,
                    "-L/usr/local/cuda/lib64", "-Wl,-rpath,/usr/local/cuda/lib64", "-lcudart",
                    "-o", str(out / "main")], cwd=ROOT, check=True)
    print("Built", out / "main", flush=True)


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize():
    config_path = OUT / "config.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    cap = config.get("max_batch_size", 32)
    dynamic = config.get("dynamic", False)
    all_events, summaries, gpu_summaries = [], [], []
    for seed in SEEDS:
        log = (OUT / f"seed{seed}.log").read_text()
        assert "Validation: PASSED!" in log and "Mismatched requests: 0/1024" in log
        mapping = {int(rank): (host, int(device)) for rank, host, device in
                   re.findall(r"TRACE_GPU rank=(\d+) host=(\S+) device=(\d+)", log)}
        assert set(mapping) == set(range(8))
        assert len(set(mapping.values())) == 8
        events, gpu_batches = [], Counter()
        assigned, released = 0, 0
        previous_time = -1.0
        with (OUT / f"seed{seed}.csv").open() as file:
            for raw in csv.DictReader(file):
                row = {k: float(v) if k == "time_s" else int(v) for k, v in raw.items()}
                gpu, batch = row["gpu_rank"], row["batch_size"]
                assert row["event"] == len(events) + 1 and gpu in mapping
                assert 1 <= batch <= cap and row["queue_before"] == batch + row["queue_after"]
                if dynamic:
                    assert row["policy_limit"] == max(32, min(cap, (row["policy_pending"] // 64) * 32))
                    assert batch == min(row["policy_limit"], row["queue_before"])
                else:
                    assert batch == min(cap, row["queue_before"])
                assert row["queue_after"] >= 0 and row["time_s"] >= previous_time
                assigned += batch
                current_released = assigned + row["queue_after"]
                assert released <= current_released <= 1024
                released, previous_time = current_released, row["time_s"]
                gpu_batches[gpu] += 1
                host, device = mapping[gpu]
                event = dict(seed=seed, event=row["event"], time_s=row["time_s"],
                             gpu_rank=gpu, host=host, local_gpu=device, gpu_batch=gpu_batches[gpu],
                             batch_size=batch, queue_before=row["queue_before"], queue_after=row["queue_after"])
                if dynamic:
                    event.update(policy_pending=row["policy_pending"], policy_limit=row["policy_limit"])
                events.append(event)
        assert assigned == 1024 and events[-1]["queue_after"] == 0 and len(gpu_batches) == 8
        all_events.extend(events)
        for gpu in range(8):
            group = [e for e in events if e["gpu_rank"] == gpu]
            gpu_summaries.append(dict(seed=seed, gpu_rank=gpu, host=mapping[gpu][0], local_gpu=mapping[gpu][1],
                                     batches=len(group), requests=sum(e["batch_size"] for e in group),
                                     mean_batch=statistics.mean(e["batch_size"] for e in group),
                                     full_batches=sum(e["batch_size"] == cap for e in group),
                                     max_queue_after=max(e["queue_after"] for e in group)))
        summaries.append(dict(seed=seed, batches=len(events), requests=assigned,
                              mean_batch=1024 / len(events), full_batches=sum(e["batch_size"] == cap for e in events),
                              max_queue_before=max(e["queue_before"] for e in events),
                              max_queue_after=max(e["queue_after"] for e in events),
                              last_dispatch_s=events[-1]["time_s"],
                              weighted_e2e_s=float(re.search(r"Weighted E2E latency: ([\d.]+)", log)[1]) / 1000))
    for directory in [OUT, SAVED]:
        directory.mkdir(parents=True, exist_ok=True)
        write_csv(directory / "dispatches.csv", all_events)
        write_csv(directory / "summary.csv", summaries)
        write_csv(directory / "per_gpu_summary.csv", gpu_summaries)
    (OUT / "summary.json").write_text(json.dumps(summaries, indent=2))
    print(json.dumps(summaries, indent=2))
    print("Wrote", len(all_events), "dispatch events and", len(gpu_summaries), "GPU summaries")


if __name__ == "__main__":
    {"build": build, "summarize": summarize}[sys.argv[1]]()
