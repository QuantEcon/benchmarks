"""
Run a MyST lecture's code cells in one fresh process, as a notebook kernel
would, and time each cell.

    python run_lecture.py aiyagari_jax.md --dtype float32 --out run.json \
        --record "K_star" "K_vals.tolist()"

Cells run through IPython, so `%time` and `!cmd` work, with matplotlib's Agg
backend. --dtype as-written runs the lecture untouched, whatever precision
it sets. --dtype float64 runs the whole lecture in float64, and --dtype float32
the whole lecture in float32, by setting JAX_ENABLE_X64 before the lecture first
imports JAX; float32 also rewrites a lecture's `jax_enable_x64` line to False.
Either refuses a lecture that sets `jax_enable_x64` in any other form. (Until
#86, --dtype float64 ran a float64 lecture as written, so cells before its
`jax_enable_x64` line ran in float32, and both required exactly one such line.)
--record evaluates expressions in the lecture's namespace after the last cell,
for comparing precisions.

--figures DIR saves each figure as a notebook would show it: those open when the
lecture calls plt.show(), and those still open at the end of a cell, as
DIR/cell<NNN>-<k>.png, closing them after, as the notebook's inline backend does.
Saving takes time inside the cells, so a run with --figures is not for timing.

--same-sample, with --dtype float64, makes jax.random's samplers draw as a
float32 process does, then widen the sample to float64 (#86). From the same key,
jax.random draws a different sample in float64 than in float32, and #11 found
that the sample, not the arithmetic, moved three lectures' answers. choice keeps
its input's elements, widening only integer picks; permutation draws the same in
both and is left alone. A sampler's float64 parameters, such as a rate computed
in float64, are rounded to float32, so where float32 computes them differently
the sample can differ in rare values.

Cells that only `!pip install` are skipped and listed in the output, so a run
neither changes its environment nor times a download. Install what they
install beforehand.
"""
import time

T0 = time.perf_counter()

import argparse
import contextlib
import io
import json
import os
import re
import sys
import traceback

CELL = re.compile(r"^```\{code-cell\}[^\n]*\n(.*?)^```\s*$", re.S | re.M)
X64_ON = 'jax.config.update("jax_enable_x64", True)'
X64_OFF = 'jax.config.update("jax_enable_x64", False)'
TAGS = re.compile(r"tags:\s*\[([^\]]*)\]")
# jax.random's samplers that draw differently in float64 and in float32, for --same-sample
SAMPLERS = ("uniform", "normal", "truncated_normal", "exponential", "lognormal", "gamma",
            "beta", "dirichlet", "poisson", "bernoulli", "binomial", "geometric", "randint",
            "laplace", "logistic", "cauchy", "gumbel", "pareto", "chisquare", "t",
            "multivariate_normal", "categorical", "choice")


def same_sample():
    """Wrap jax.random's samplers to draw as a float32 process does, then widen to 64 bits.

    Returns the count of calls to each wrapped sampler, filled in as the lecture runs
    (a call inside jit counts once per trace)."""
    import inspect
    import numpy as np
    import jax
    import jax.numpy as jnp
    calls = {}

    def narrow(x):
        dtype = getattr(x, "dtype", None)
        if dtype == np.float64:
            return x.astype(np.float32)
        if dtype == np.int64:   # clipped, not wrapped: a float32 process can't hold more
            return jnp.clip(x, -2**31, 2**31 - 1).astype(np.int32)
        return x

    def widen(x, floats=True):
        dtype = getattr(x, "dtype", None)
        if floats and dtype == np.float32:
            return x.astype(jnp.float64)
        return x.astype(jnp.int64) if dtype == np.int32 else x

    def wrap(name, original):
        signature = inspect.signature(original)

        def sampler(*args, **kwargs):
            bound = signature.bind_partial(*args, **kwargs)
            dtype = bound.arguments.pop("dtype", None)
            if dtype is not None and (np.dtype(dtype).kind not in "fi"
                                      or np.dtype(dtype).itemsize < 8):
                return original(*args, **kwargs)      # a 32-bit, unsigned or complex dtype
            calls[name] = calls.get(name, 0) + 1
            for k, v in bound.arguments.items():
                if name != "choice" or k == "p":      # choice keeps its input's elements
                    bound.arguments[k] = narrow(v)
            with jax.enable_x64(False):
                out = original(*bound.args, **bound.kwargs)
            a = bound.arguments.get("a") if name == "choice" else None
            if hasattr(a, "dtype"):
                return out.astype(a.dtype)            # choice's picks keep their input's dtype
            return widen(out, floats=name != "choice")
        sampler.__wrapped__ = original
        return sampler

    for name in SAMPLERS:
        if hasattr(jax.random, name):
            setattr(jax.random, name, wrap(name, getattr(jax.random, name)))
    # The wrapped draw must be float32's sample, widened
    key = jax.random.key(0)
    with jax.enable_x64(False):
        expected = jax.random.normal.__wrapped__(key, (4,))
    drawn = jax.random.normal(key, (4,))
    calls.clear()
    if drawn.dtype != np.float64 or not np.array_equal(np.asarray(drawn), np.asarray(expected)):
        raise SystemExit("--same-sample: the wrapped draw isn't float32's sample")
    return calls


class Figures:
    """Save figures as a notebook's inline backend shows them, and close them after."""

    def __init__(self, directory):
        import matplotlib.pyplot as plt
        self.plt, self.directory = plt, directory
        os.makedirs(directory, exist_ok=True)
        self.start(0)
        plt.show = lambda *args, **kwargs: self.flush()

    def start(self, cell):
        self.cell, self.saved, self.errors = cell, [], []

    def flush(self):
        for number in self.plt.get_fignums():
            name = f"cell{self.cell:03d}-{len(self.saved) + len(self.errors)}.png"
            try:
                self.plt.figure(number).savefig(os.path.join(self.directory, name),
                                                bbox_inches="tight")
                self.saved.append(name)
            except Exception as e:
                self.errors.append(f"{name}: {type(e).__name__}: {e}"[:300])
        self.plt.close("all")


def code_cells(text):
    """Each code cell's source, with MyST cell options removed, and its tags."""
    cells = []
    for match in CELL.finditer(text):
        lines = match.group(1).splitlines()
        options = []
        if lines and lines[0].strip() == "---":           # a YAML options block
            end = lines.index("---", 1) if "---" in lines[1:] else 0
            options, lines = lines[1:end], lines[end + 1:]
        while lines and lines[0].startswith(":"):          # `:tags:` style options
            options.append(lines.pop(0))
        tags = [tag.strip().strip("'\"") for m in map(TAGS.search, options) if m
                for tag in m.group(1).split(",") if tag.strip()]
        cells.append(("\n".join(lines), tags))
    return cells


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("lecture")
    parser.add_argument("--dtype", choices=["as-written", "float32", "float64"], required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--record", nargs="*", default=[])
    parser.add_argument("--env-info", help="path to benchmarks' precision/ directory")
    parser.add_argument("--figures", metavar="DIR", help="save the figures here (not for timing)")
    parser.add_argument("--same-sample", action="store_true",
                        help="with --dtype float64: draw jax.random's samples as float32 does")
    args = parser.parse_args()
    os.environ.setdefault("MPLBACKEND", "Agg")
    if args.same_sample and args.dtype != "float64":
        raise SystemExit("--same-sample needs --dtype float64")

    cells = code_cells(open(args.lecture).read())
    installs = [s for s, _ in cells if s.strip() and all(
        line.strip().startswith("!pip install") for line in s.strip().splitlines())]
    cells = [(s, tags) for s, tags in cells if s not in installs]
    if args.dtype != "as-written":
        # Only the one form is controlled: refuse anything else that sets the flag
        other = [line.strip() for s, _ in cells for line in s.splitlines()
                 if re.search(r"jax_enable_x64|JAX_ENABLE_X64|enable_x64\(", line)
                 and line.strip() != X64_ON]
        if other:
            raise SystemExit(f"{args.lecture} sets jax_enable_x64 in a form --dtype "
                             f"doesn't control: {other[0][:120]}")
        os.environ["JAX_ENABLE_X64"] = "1" if args.dtype == "float64" else "0"
    if args.dtype == "float32":
        cells = [(s.replace(X64_ON, X64_OFF), tags) for s, tags in cells]

    from IPython.core.interactiveshell import InteractiveShell
    shell = InteractiveShell.instance()
    row = {"lecture": os.path.basename(args.lecture), "dtype": args.dtype,
           "flags": {k: v for k, v in sorted(os.environ.items())
                     if k.startswith(("JAX_", "XLA_", "CUDA_", "HIP_"))},
           "skipped": installs, "cells": []}
    sample_calls = same_sample() if args.same_sample else None
    figures = Figures(args.figures) if args.figures else None
    row["startup_s"] = time.perf_counter() - T0
    for i, (source, tags) in enumerate(cells):
        out = io.StringIO()
        if figures:
            figures.start(i)
        t = time.perf_counter()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            result = shell.run_cell(source)
        elapsed = time.perf_counter() - t
        if figures:
            figures.flush()
        first = next((line for line in source.splitlines() if line.strip()), "")
        cell = {"index": i, "first_line": first[:90], "seconds": elapsed,
                "ok": result.success, "output": out.getvalue()[-3000:], "tags": tags,
                # The lecture marks a cell that raises on purpose, to show an error
                "expected_error": "raises-exception" in tags}
        if not result.success:
            error = result.error_in_exec or result.error_before_exec
            cell["error"] = repr(error)[:2000]
        if figures:
            cell["figures"] = figures.saved
            if figures.errors:
                cell["figure_errors"] = figures.errors
        row["cells"].append(cell)
    if sample_calls is not None:
        row["same_sample_calls"] = dict(sorted(sample_calls.items()))

    row["lecture_s"] = sum(c["seconds"] for c in row["cells"])
    row["all_ok"] = all(c["ok"] or c["expected_error"] for c in row["cells"])
    row["record"] = {}
    for expr in args.record:
        try:
            row["record"][expr] = shell.ev(expr)
        except Exception as e:
            row["record"][expr] = f"{type(e).__name__}: {e}"
    import jax
    import jax.numpy as jnp
    try:
        devices = jax.devices()
    except RuntimeError as e:
        # The lecture asked for a platform this run leaves out: sargent_surico sets
        # jax_platform_name to cpu, which JAX_PLATFORMS=cuda withholds. The cells
        # that needed it are already recorded as failed, so keep the row
        row["platform_error"] = str(e)
        jax.config.update("jax_platform_name", "")
        devices = jax.devices()
    row.update(jax=jax.__version__, platform=devices[0].platform,
               device_kind=devices[0].device_kind,
               default_float=jnp.zeros(()).dtype.name,
               x64=bool(jax.config.jax_enable_x64))
    # The allocator's counts over the whole lecture, on a card; the CPU keeps none
    stats = [d.memory_stats() for d in devices]
    row["memory_stats"] = stats if any(stats) else None
    if args.env_info:
        sys.path.insert(0, args.env_info)
        import env_info
        row["env"] = env_info.collect()
    row["process_s"] = time.perf_counter() - T0
    with open(args.out, "w") as f:
        json.dump(row, f, default=str)
    print(f"{args.dtype} {row['platform']}: lecture {row['lecture_s']:.1f} s, "
          f"all cells ok: {row['all_ok']}, default float {row['default_float']}")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(1)
