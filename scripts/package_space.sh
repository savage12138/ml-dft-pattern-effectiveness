#!/usr/bin/env bash
# Assemble an upload folder for Hugging Face Spaces and print its absolute path.
set -euo pipefail
cd "$(dirname "$0")/.."
space_dir=$(mktemp -d "${TMPDIR:-/tmp}/c1908-space.XXXXXXXX")
mkdir -p "$space_dir"/{configs,data/raw,results/c1908_freeze_v1,src/dft_effectiveness}

# Starting Python beside the package makes its imports work with a plain Space checkout.
cp app.py "$space_dir/src/app.py"
for module in __init__ coverage demo faults features frozen_ranking netlist ranking simulation; do
    cp "src/dft_effectiveness/$module.py" "$space_dir/src/dft_effectiveness/"
done
cp configs/c1908_final_v1.json "$space_dir/configs/"
cp data/raw/{c1908.bench,SHA256SUMS.c1908} "$space_dir/data/raw/"
cp results/c1908_final_summary.json "$space_dir/results/"
cp results/c1908_freeze_v1/{manifest.json,rare_logistic.joblib,ridge.joblib,tree.joblib} "$space_dir/results/c1908_freeze_v1/"

# Resolve the Space's numerical stack and Gradio versions from the project's tested lock.
for package in gradio gradio_client joblib matplotlib numpy pandas scikit-learn scipy threadpoolctl; do
    grep -E "^$package==[^ ]+$" requirements-lock.txt >> "$space_dir/requirements.txt"
done
gradio_version=$(sed -n 's/^gradio==//p' "$space_dir/requirements.txt")
cat > "$space_dir/README.md" <<EOF
---
title: c1908 Pattern Ranking
emoji: 🔬
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: "$gradio_version"
python_version: "3.12"
app_file: src/app.py
short_description: Rank patterns and simulate c1908 stuck-at fault coverage.
---

# c1908 pattern ranking

Select a candidate pool, ranking method, and pattern budget. Choose **Simulate selected
patterns** to measure coverage with the deductive fault simulator. For pool 19081001,
the rare-fault classifier detects 3,182 distinct faults, including 358 rare faults, in
its first 50 patterns. The **Recorded experiment** tab shows the original measurements.

The circuit is the ISCAS-85 c1908 BENCH netlist from the [USC SPORT Lab collection](https://sportlab.usc.edu/~msabrishami/files/bench/c1908.bench).
EOF
printf '%s\n' "$space_dir"
