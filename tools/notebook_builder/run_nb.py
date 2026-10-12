"""Execute a notebook, report errors and total time, save the executed copy.
Usage: python run_nb.py SRC DST [--fast] [--device NAME]   (exit code 1 if any cell errored)"""
import argparse, os, pathlib, sys, time

ROOT = pathlib.Path(__file__).resolve().parents[2]

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("src"); ap.add_argument("dst")
ap.add_argument("--fast", action="store_true", help="set R101_FAST=1 (shrinks training loops)")
ap.add_argument("--device", default=None, help="set R101_DEVICE (cpu, mps, cuda)")
args = ap.parse_args()

# Export before the kernel starts so the kernel inherits them.
if args.fast:
    os.environ["R101_FAST"] = "1"
if args.device:
    os.environ["R101_DEVICE"] = args.device

import nbformat
from nbclient import NotebookClient

nb = nbformat.read(args.src, as_version=4)
# The kernel's own log stops at errors: at warning level it prints "Kernel is running over TCP without encryption"
# on every start (the kernel listens on this machine only). Cells that raise are reported from their outputs below.
client = NotebookClient(nb, timeout=1800, kernel_name="python3", allow_errors=True, record_timing=True,
                        resources={"metadata": {"path": str(ROOT)}},
                        extra_arguments=["--IPKernelApp.log_level=ERROR"])
t0 = time.time()
client.execute()
elapsed = time.time() - t0
nbformat.write(nb, args.dst)       # written even when cells failed
n_err = 0
for i, c in enumerate(nb.cells):
    if c.cell_type != "code": continue
    for o in c.get("outputs", []):
        if o.output_type == "error":
            n_err += 1
            print(f"--- ERROR in cell {i}: {o.ename}: {o.evalue}")
            print("\n".join(o.traceback[-8:])[:3000])
            print("--- source head:\n" + "\n".join(c.source.splitlines()[:6]))
print(f"executed {args.src} in {elapsed:.0f}s, {n_err} errors, saved {args.dst}")
sys.exit(1 if n_err else 0)
