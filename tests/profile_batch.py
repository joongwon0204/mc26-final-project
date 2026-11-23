#!/usr/bin/env python3
"""Build NVTX-tagged profiling copies under obj; leave submission sources intact."""
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "obj/batch32-profile"


def instrument(source):
    edits = []
    for match in re.finditer(r"^void ([\w:]+)\(", source, re.M):
        name = match[1]
        opening = source.index("{", match.end())
        signature = source[match.start():opening]
        if name in ["PhiTinyMoEModel::forward", "PhiTinyMoEModel::decode_batch"]:
            label = ('input_ids[0].size() > 1 ? "model.forward/prefill" : "model.forward/decode"'
                     if name.endswith("::forward") else '"model.decode_batch"')
        elif name.endswith("::forward") or name.startswith("DeviceTensor::"):
            label = f'"{name}"'
        elif "DeviceTensor" in signature:
            label = f'"ops::{name}"'
        else:
            continue
        edits.append((opening + 1, f"\n    nvtx3::scoped_range profile_range{{{label}}};"))
    for position, text in reversed(edits):
        source = source[:position] + text + source[position:]
    source = source.replace(
        "        // Keep fixed cache slots for this batch, including requests that reached EOS.",
        '        nvtx3::scoped_range output_range{"CPU greedy/output"};\n'
        "        // Keep fixed cache slots for this batch, including requests that reached EOS.")
    return '#include <nvtx3/nvtx3.hpp>\n' + source


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    subprocess.run(["make", "-j4"], cwd=ROOT, check=True)
    mpi_flags = shlex.split(subprocess.check_output(["mpicc", "--showme:compile"], text=True))
    flags = ["-std=c++17", "-O3", "-arch=sm_86", "-lineinfo",
             "-Xcompiler=-Wall", "-Xcompiler=-Wextra", "-Xcompiler=-march=native",
             "-Xcompiler=-fopenmp", "-Xcompiler=-pthread",
             "-I/usr/local/cuda/include", "-Iinclude", *mpi_flags]
    objects = []
    for name in ["model", "layer", "tensor"]:
        path = OUT / f"{name}.cu"
        path.write_text(instrument((ROOT / f"src/{name}.cu").read_text()))
        obj = path.with_suffix(".o")
        subprocess.run(["/usr/local/cuda/bin/nvcc", *flags, "-c", str(path), "-o", str(obj)],
                       cwd=ROOT, check=True)
        objects.append(str(obj))
    link = ["mpicxx", "-std=c++17", "-O3", "-fopenmp", "-pthread", "-Iinclude",
            "-I/usr/local/cuda/include", "-x", "c++", "tests/batch_latency_test.cu", "-x", "none"]
    tail = ["obj/model_loader.o", "obj/online_env.o", "-L/usr/local/cuda/lib64",
            "-Wl,-rpath,/usr/local/cuda/lib64", "-lcudart", "-ldl"]
    subprocess.run([*link, *objects, *tail, "-o", str(OUT / "batch_profile")], cwd=ROOT, check=True)
    subprocess.run([*link, "obj/model.o", "obj/layer.o", "obj/tensor.o", *tail,
                    "-o", str(OUT / "batch_plain")], cwd=ROOT, check=True)
    print(f"Built {OUT}/batch_profile and batch_plain", flush=True)


if __name__ == "__main__":
    build()
