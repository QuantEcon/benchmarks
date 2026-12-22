#!/bin/bash
# QuantEcon/benchmarks#86 on qe-wharton1-gpu: set-up only. No card is used and no lock is taken.
# ~/bench/benchmarks moves to e47cd58, detached; its .venv (JAX 0.12.0.1, the problem types') is left alone.
# ~/bench/audit-86 gets lecture-jax at e28bac4 with `lectures` linked to its lectures, as on the M6, and a
# .venv on /usr/bin/python3.12, as October's lecture venv (~/bench/lectures-all), with October's card
# packages (lectures/results/qe-wharton1-gpu/2026-10-25/whole/environment.txt) but JAX 0.12.1: jax, jaxlib,
# jax-cuda13-pjrt and jax-cuda13-plugin. Bytecode is compiled at install, so no run pays for it.
# Run detached from ~/bench: nohup setsid bash titan_setup.sh > titan_setup.out 2>&1 < /dev/null &
set -eu
export PATH=$HOME/.local/bin:$PATH
B=~/bench/benchmarks; A=~/bench/audit-86
echo "== start $(date -u +%FT%TZ)"
git -C $B fetch -q origin
git -C $B checkout -q --detach e47cd58
git -C $B log -1 --format='benchmarks at %h: %s'
mkdir -p $A; cd $A
[ -d lecture-jax ] || git clone -q https://github.com/QuantEcon/lecture-jax.git lecture-jax
git -C lecture-jax checkout -q --detach e28bac4
git -C lecture-jax log -1 --format='lecture-jax at %h: %s'
ln -sfn lecture-jax/lectures lectures
sed -E 's/^(jax|jaxlib|jax-cuda13-pjrt|jax-cuda13-plugin)==.*/\1==0.12.1/' \
  $B/lectures/results/qe-wharton1-gpu/2026-10-25/whole/environment.txt > requirements-0.12.1.txt
[ -x .venv/bin/python ] || uv venv -q --python /usr/bin/python3.12 .venv
uv pip install --compile-bytecode --python .venv/bin/python -r requirements-0.12.1.txt
uv pip freeze --python .venv/bin/python > environment.txt
diff requirements-0.12.1.txt environment.txt && echo "environment matches requirements"
JAX_PLATFORMS=cpu .venv/bin/python -c "import jax; print('jax', jax.__version__, jax.devices())"
echo "== SETUP OK $(date -u +%FT%TZ)"
