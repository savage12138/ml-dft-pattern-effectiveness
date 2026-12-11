# Run the c1908 Gradio demo on your computer

The Gradio app lets you rank test patterns, run the c1908 fault simulator on your own CPU, and download the results. The public repository includes the circuit, frozen models, and reference data. Anyone with a clone can run the demo without a hosting account, API key, or model training step.

## 1. Check your tools and clone the project

You need Git, **Python 3.12**, a terminal, and a web browser. The initial download and installation use the internet. On macOS or Linux, check `git --version` and `python3.12 --version`. On Windows, open PowerShell and check `git --version` and `py -3.12 --version`. The Python command should print `Python 3.12.x`.

From the folder where you keep projects, run these commands on either platform. The shallow clone downloads the latest code and demo assets with one revision of Git history.

```sh
git clone --depth 1 https://github.com/savage12138/ml-dft-pattern-effectiveness.git
cd ml-dft-pattern-effectiveness
```

Keep this terminal in the repository folder, where `app.py`, `pyproject.toml`, and `requirements-lock.txt` live.

## 2. Install the demo in a virtual environment

Choose the commands for your operating system. They create a `.venv` folder for this project, install the Gradio app with the versions pinned by the repository, and check for incompatible dependencies. The commands use the environment's Python directly, so you can copy them without activating a shell environment.

**macOS or Linux**

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -c requirements-lock.txt -e '.[demo]'
.venv/bin/python -m pip check
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -c requirements-lock.txt -e ".[demo]"
.\.venv\Scripts\python.exe -m pip check
```

`pip check` should print `No broken requirements found.` If you already used the repository's `scripts/setup_environment.sh` to create the full research environment, that environment includes the demo and you can go straight to the next step.

## 3. Start Gradio and open the local address

**macOS or Linux**

```sh
.venv/bin/python app.py
```

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe app.py
```

Wait for `Running on local URL` in the terminal. Open the exact address it prints in a browser on the **same computer**. The usual address is `http://127.0.0.1:7860`. Gradio can choose the next available port if another app already uses 7860. Keep the terminal running while you explore. Each visitor runs their own copy at their own local address.

## 4. Reproduce the 50-pattern result

1. Keep **Candidate pool (seed)** at `19081001`, **Ranking method** at **Rare-fault classifier**, and **Pattern budget** at `50`. Rank is a pattern's position in this ordering. Pattern ID identifies the original candidate in the pool.
2. Open **Explore patterns** and select the first two ranked rows in turn. The **Pattern Inspector** shows how the healthy circuit responds to each 33-bit input. Input pins carry the values you supply, gate outputs are internal logic signals, and primary outputs are signals observable outside the circuit. For pattern **859** the counts at logic one are **10 of 33**, **516 of 880**, and **12 of 25**, respectively. For pattern **190** they change to **13**, **528**, and **6**.
3. Click **Simulate selected patterns**. The terminal process simulates this ranked selection and the browser displays **3,182 distinct faults, including 358 rare faults**, across the 50 patterns. The classifier's score was available before simulation. These counts measure what the patterns actually detected. The experiment defines a rare fault as one observed 1–20 times in an independent sample of 4,096 patterns.
4. Click the **rank 2** point on the coverage curve. You can also focus the plot with Tab, press Home, press the right arrow once, and press Enter. The inspector should open **pattern 190**. It detects **1,015** faults by itself and adds **566** that rank 1 hadn't covered. You can switch between all faults and rare faults on the chart. The diamonds are the recorded random-order checkpoints.
5. With rank 2 selected, click **Compare with previous pattern**. In **Compare two patterns**, A is **859** and B is **190**. They differ on **15 of 33** input pins. The pair detects **622** faults only in A, **449** in both, and **566** only in B. Adding these three groups gives **1,637 distinct faults** after the first two ranks.

Changing the pool, ranking method, or budget starts a new selection. Click **Simulate selected patterns** again to measure it. The **Recorded experiment** tab also lets you look up the original study's results for the chosen pool and budget.

## 5. Download and read the CSV

Return to **Explore patterns** after simulation and click **Download selection trace (CSV)** below the inspector. The default run's file is `c1908-19081001-rare_logistic-50.csv`. It contains a header and **50 data rows**, one per simulated pattern in rank order.

| Columns | What they tell you |
| --- | --- |
| `rank`, `pattern_id`, `inputs`, `score` | Position, original candidate ID, ordered 33-bit input, and model score. Baseline methods leave the score blank. |
| `detected`, `new_total`, `new_rare` | Faults detected by this pattern, faults first seen at this rank, and the rare subset of those new faults. |
| `cumulative_total`, `cumulative_rare` | Distinct faults and distinct rare faults seen through this rank, counting each fault once. |
| `circuit`, `pool_seed`, `method` | Experiment settings that identify the selection. |

Open the file in a text editor, or import it into a spreadsheet with **`inputs` set to Text** to preserve leading zeros and all 33 digits. The first row should have `pattern_id` = `859` and `inputs` = `000000000010111000000110101001010`. On the row with `rank` = `50`, check `cumulative_total` = `3182` and `cumulative_rare` = `358`.

## Stop, restart, and troubleshoot

Press **Ctrl+C** in the terminal to stop the server. To return later, open a terminal in the cloned folder and repeat the launch command in step 3. Keep downloaded CSVs if you want to refer to a previous session.

| Symptom | What to do |
| --- | --- |
| Python 3.12 command unavailable or pip reports an unsupported Python version | Install Python 3.12 for your OS. Repeat the version check in step 1 and create the virtual environment with that interpreter. On Linux, if `venv` reports that `ensurepip` is missing, install your distribution's Python 3.12 venv package first. |
| `can't open file 'app.py'` or pip can't find `requirements-lock.txt` | Change to the cloned `ml-dft-pattern-effectiveness` folder and rerun the command. |
| `ModuleNotFoundError` for `gradio` or `dft_effectiveness` | Use the `.venv` Python path for your platform in both the install and launch commands. Rerun the install command from step 2, including the quotes around `.[demo]`. |
| The browser can't connect or says the server connection was lost | Look at the terminal for an error or a stopped process. Start the server if needed, open the URL it currently prints, and rerun your selection after reconnecting. |
| The default port is busy and you want a specific port | On macOS/Linux, run `GRADIO_SERVER_PORT=7865 .venv/bin/python app.py`. In PowerShell, run `$env:GRADIO_SERVER_PORT = "7865"`, then the launch command from step 3. Pick another unused port if needed. |
| The chart, fault overlap, or download is missing | Click **Simulate selected patterns** for the current settings and wait for the result. For a pair, choose two different IDs from a budget of at least two. |

For the experiment design and full results, see the [held-out c1908 evaluation](c1908-final.md).
