#!/usr/bin/env bash
# Assemble the runtime files for one hosting platform and print the upload directory.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
    space|vercel) target=$1 ;;
    *) echo "Usage: bash scripts/package_demo.sh {space|vercel}" >&2; exit 2 ;;
esac
bundle_dir=$(mktemp -d "${TMPDIR:-/tmp}/c1908-$target.XXXXXXXX")
mkdir -p "$bundle_dir"/{configs,data/raw,results/c1908_freeze_v1,src/dft_effectiveness}

# Starting Python beside the package makes its imports work in a clean bundle.
cp app.py "$bundle_dir/src/app.py"
for module in __init__ coverage coverage_chart demo faults features frozen_ranking inspector netlist pattern_pair ranking simulation; do
    cp "src/dft_effectiveness/$module.py" "$bundle_dir/src/dft_effectiveness/"
done
cp configs/c1908_final_v1.json "$bundle_dir/configs/"
cp data/raw/{c1908.bench,SHA256SUMS.c1908} "$bundle_dir/data/raw/"
cp results/c1908_final_summary.json "$bundle_dir/results/"
cp results/c1908_freeze_v1/{manifest.json,rare_logistic.joblib,ridge.joblib,tree.joblib} "$bundle_dir/results/c1908_freeze_v1/"

# Use the project's tested numerical stack and Gradio versions on both platforms.
for package in gradio gradio_client joblib matplotlib numpy pandas scikit-learn scipy threadpoolctl; do
    grep -E "^$package==[^ ]+$" requirements-lock.txt >> "$bundle_dir/requirements.txt"
done
if [[ "$target" == vercel ]]; then
    cp deploy/Dockerfile.vercel "$bundle_dir/"
    printf '%s\n' "$bundle_dir"
    exit 0
fi
gradio_version=$(sed -n 's/^gradio==//p' "$bundle_dir/requirements.txt")
cat > "$bundle_dir/README.md" <<EOF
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
printf '%s\n' "$bundle_dir"
