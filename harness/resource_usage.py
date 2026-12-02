#!/usr/bin/env python3
"""Parse `nvcc -Xptxas -v` output into the numbers LeetGPU shows per kernel:
Registers, Shared Mem (static), Stack, Const Mem (cmem[0]), plus spills.
The harness's own reference kernels (harness_*) are left out.

Usage: resource_usage.py <ptxas log>
"""
import re
import subprocess
import sys


def demangle(names):
    for tool in ("cu++filt", "c++filt"):
        try:
            out = subprocess.run([tool], input="\n".join(names), capture_output=True, text=True, check=True).stdout
            return out.strip().split("\n")
        except (OSError, subprocess.CalledProcessError):
            continue
    return names


def main():
    text = open(sys.argv[1]).read()
    kernels = []
    for m in re.finditer(r"Compiling entry function '([^']+)' for '(sm_\d+)'", text):
        rest = text[m.end():]
        nxt = re.search(r"Compiling entry function", rest)
        seg = rest[: nxt.start()] if nxt else rest
        def num(pat):
            mm = re.search(pat, seg)
            return int(mm.group(1)) if mm else 0
        kernels.append({
            "name": m.group(1),
            "regs": num(r"Used (\d+) registers"),
            "smem": num(r"(\d+) bytes smem"),
            "stack": num(r"(\d+) bytes stack frame"),
            "cmem": num(r"(\d+) bytes cmem\[0\]"),
            "spill_st": num(r"(\d+) bytes spill stores"),
            "spill_ld": num(r"(\d+) bytes spill loads"),
        })
    names = demangle([k["name"] for k in kernels])
    kept = [(k, n) for k, n in zip(kernels, names) if not n.startswith("harness_")]
    if not kept:
        print("(no kernels found in ptxas output)")
        return
    print(f"{'Kernel':<40} {'Registers':>9} {'Shared Mem':>11} {'Stack':>7} {'Const Mem':>10} {'Spill st/ld':>12}")
    for k, n in kept:
        n = n.split("(")[0]
        print(f"{n:<40} {k['regs']:>9} {str(k['smem']) + ' B':>11} {str(k['stack']) + ' B':>7} "
              f"{str(k['cmem']) + ' B':>10} {str(k['spill_st']) + '/' + str(k['spill_ld']) + ' B':>12}")
    print("Shared Mem is static shared memory only; dynamic shared memory from the launch is not counted.")


if __name__ == "__main__":
    main()
