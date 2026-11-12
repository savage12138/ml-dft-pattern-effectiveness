#!/usr/bin/env bash
# Stop if any download, checksum, or extraction command fails.
set -euo pipefail
# Locate this repository without assuming a particular starting directory.
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# Run all following filesystem operations relative to this repository.
cd "$PROJECT_ROOT"
# This pinned Ubuntu package supports the cloud environment's Linux x86-64 platform.
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
    # Explain how users on another platform can provide the same external tool.
    printf '%s\n' 'Install Icarus Verilog for your platform and put iverilog and vvp on PATH.' >&2
    # Stop before downloading an incompatible binary package.
    exit 1
# Finish the platform compatibility check.
fi
# Create a project-local tools directory already excluded from Git.
mkdir -p .cache/iverilog
# Pin the official Ubuntu source URL for the tested compiler package.
PACKAGE_URL='https://archive.ubuntu.com/ubuntu/pool/universe/i/iverilog/iverilog_12.0-2build2_amd64.deb'
# Fetch it over HTTPS using inherited proxy settings, with bounded transient retries.
curl --fail --location --silent --show-error --retry 2 --max-time 120 --output .cache/iverilog/iverilog.deb "$PACKAGE_URL"
# Verify the pinned package bytes before extracting executable files.
printf '%s\n' 'f19394cee05ad526e0eb3873bc6c17a5828f56df17fbe2db40cb66513a2d4667  .cache/iverilog/iverilog.deb' | sha256sum -c -
# Extract into the project cache without root privileges or system-package changes.
dpkg-deb -x .cache/iverilog/iverilog.deb .cache/iverilog
# Verify that the compiler can locate its matching support files.
.cache/iverilog/usr/bin/iverilog -B .cache/iverilog/usr/lib/x86_64-linux-gnu/ivl -V
