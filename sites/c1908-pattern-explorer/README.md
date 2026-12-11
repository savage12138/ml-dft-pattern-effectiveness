# Review the c1908 pattern explorer locally

From the repository root, start a static file server with Python 3.

```sh
python3 -m http.server 4173 --bind 127.0.0.1 --directory sites/c1908-pattern-explorer/dist
```

Open [the local pattern explorer](http://localhost:4173/). Keep the terminal open while reviewing the site. Press Ctrl+C to stop it. On Windows, use `py -3` in place of `python3`.

The browser loads the selected pool’s recorded detections, rankings, and healthy signal counts. It computes the coverage curve, fault overlap, and CSV on your machine. The default rare-fault classifier run covers 3,182 distinct faults, including 358 rare faults, in 50 patterns. Select rank 2, then **Compare with previous pattern** to see the 449 faults that patterns 859 and 190 share.

For a fresh fault simulation, follow the [local Python Gradio tutorial](../../docs/run-gradio-locally.md).

## Rebuild and check the recorded data

The downloadable site includes the assets for all five pools. To regenerate them in the project’s Python environment, run this command from the repository root.

```sh
.venv/bin/python scripts/export_site_data.py
```

The exporter checks each pool’s full per-pattern detection fingerprint and the cumulative total and rare counts at all 200 published checkpoints before writing the data files. To check the browser’s calculations against the [experiment results](../../docs/c1908-final.md), run the following command with Node.js 22.12 or later.

```sh
node --test sites/c1908-pattern-explorer/check.mjs
```
