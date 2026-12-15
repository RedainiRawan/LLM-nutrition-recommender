# CarbMetSim Setup

> This page covers **installing** the CarbMetSim binary. For **running** it against real LLM-generated meals, reading its output, and finding its logs, see [`docs/simulator_usage.md`](../docs/simulator_usage.md).

CarbMetSim is a **native C++** carbohydrate metabolism simulator used to predict postprandial glucose responses. It has no JVM, no JAR, no Maven — it's built with `make`/g++ and produces a small native binary named `carbmetsim`.

**On Windows, it must be built and run inside WSL (Windows Subsystem for Linux).** A native Windows build is not reliable: MSYS2's GCC has a compiler-hardening setting that crashes on a legitimate zero-mean random-number draw CarbMetSim relies on during its first simulated tick, while stock Ubuntu's GCC does not have this problem. `src/validation/simulator.py` always invokes the compiled binary through `wsl.exe`, even though the rest of this project's Python runs natively on Windows — you do not need to run Python inside WSL, only the CarbMetSim binary itself.

Everything below only needs to be done **once per machine**.

---

## Step 1 — Install WSL and Ubuntu

1. Open **PowerShell as Administrator** and run:
   ```powershell
   wsl --install -d Ubuntu
   ```
2. If this is the first time WSL has been used on this machine, Windows may ask you to **restart your computer** to finish enabling it. Restart, then the Ubuntu setup will continue automatically (or re-run the command above if it doesn't).
3. You may briefly see a line like `Error: 0x80248014` followed by `Attempting web download...` — that's just Windows falling back from the Microsoft Store to a direct download. It's expected and installation still succeeds.
4. Once Ubuntu launches, it will ask you to **create a UNIX username and password** — pick anything, this account is local to WSL only. You'll land in a Linux shell prompt like:
   ```
   yourname@yourpc:~$
   ```

**Check it worked**, from PowerShell:
```powershell
wsl -l -v
```
You should see `Ubuntu` listed with STATE `Running` (or `Stopped` — either is fine, it starts on demand) and VERSION `2`. If you also see other distros like `docker-desktop`, that's normal and unrelated — just make sure `Ubuntu` is there.

> **If `wsl --install -d Ubuntu` reports Ubuntu is "already installed" but `wsl -l -v` doesn't show it**: the app was downloaded but never launched to finish setup. Find and run its launcher once — Start Menu → search "Ubuntu" → open it — which completes the one-time setup and registers it properly.

---

## Step 2 — Install build tools inside Ubuntu

Open the Ubuntu app (or run `wsl -d Ubuntu` from PowerShell) to get a Linux shell, then run:

```bash
sudo apt-get update
sudo apt-get install -y build-essential git
```

`build-essential` includes `g++` and `make`. Confirm it worked:

```bash
g++ --version
make --version
```

---

## Step 3 — Clone and build CarbMetSim

Still inside the Ubuntu shell, navigate to this project's `carbmetsim` folder. Your Windows `C:\` drive is available at `/mnt/c/...` inside WSL, e.g. if the project is at `C:\Users\yourname\...\nutrition-recommender\carbmetsim`, that's:

```bash
cd "/mnt/c/Users/yourname/.../nutrition-recommender/carbmetsim"
```

Then clone and build:

```bash
git clone https://github.com/mukulgoyalmke/CarbMetSim.git src
cd src
make
```

Expect output ending in:
```
carbmetsim has been compiled
```
with no warnings or errors, and a new file `carbmetsim` (no extension) sitting in that folder.

---

## Step 4 — Verify the build

Run the CarbMetSim authors' own validation scenario:

```bash
cd conf_files_and_scripts/validation_meal_event
../../carbmetsim Food.txt Exercise.txt ParamsDiab.txt Events.txt seed42 /dev/stdout | grep -c "HumanBody:: BGL"
```

This must print exactly:
```
1080
```

If it prints anything else, or the command errors out, the build is not usable — see Troubleshooting below.

---

## Step 5 — Point the project at your build

Back in `config/carbmetsim.yaml` (already set up in this repo):

```yaml
simulator:
  binary_path: "carbmetsim/src/carbmetsim"   # relative to the repo root
  wsl_distro: "Ubuntu"                       # must match the name in `wsl -l -v`
```

No `.env` variables, `JAVA_HOME`, or Java installation are needed — the Windows-side Python code calls `wsl.exe` directly.

**Smoke test** from a normal Windows terminal, with the project's virtualenv active:
```powershell
python -c "from src.validation.simulator import load_carbmetsim_config; print(load_carbmetsim_config()['simulator'])"
```

Installation is done at this point. To actually run it against LLM-generated meals and see real output, continue to [`docs/simulator_usage.md`](../docs/simulator_usage.md).

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `wsl: command not found` / `wsl` not recognized | You're on an old Windows build without WSL support, or it's disabled. Update Windows, or enable it via `Control Panel → Programs → Turn Windows features on or off → Windows Subsystem for Linux`. |
| Ubuntu installs but `wsl -d Ubuntu` says "distribution not found" | Setup didn't finish — launch the Ubuntu app once from the Start Menu and complete the username/password prompt. |
| `make` fails with "command not found" | `build-essential` isn't installed — repeat Step 2. Make sure you're running these commands **inside the Ubuntu shell**, not PowerShell. |
| The verification count isn't `1080`, or the binary crashes with an `Assertion` error | This has been seen when a Windows-native (MinGW/MSYS2) build is used by mistake instead of a WSL/Ubuntu one — double check you ran `make` from inside the Ubuntu shell against the Linux toolchain, not a Windows terminal. |
| Python can't find/run the binary | Check `config/carbmetsim.yaml`'s `binary_path` matches where `make` actually produced the `carbmetsim` file, and that `wsl_distro` matches the exact name shown by `wsl -l -v`. |

---

## CLI contract

```
carbmetsim  foodsfile  exercisefile  paramsfile  eventsfile  seed  outputfile
```

All six arguments are positional and mandatory — **four** input files, not one. `outputfile` is opened and `dup2`'d over stdout; passing `/dev/stdout` streams the simulation live instead of writing a temp file (the simulator emits roughly 58 lines per simulated minute across all organs, so streaming avoids tens of MB of disposable I/O per run).

## Integration

`src/validation/carbmetsim_inputs.py` maps a `PatientProfile` + `Meal` into the four input files (see that module and `config/carbmetsim.yaml` for the RAG/SAG mapping, patient-to-params mapping, and event schedule). `src/validation/simulator.py` writes those files to a temp directory, invokes the binary once per configured seed via `wsl.exe -d <distro> -- <binary> ...`, streams and parses the `HumanBody:: BGL` lines from stdout, and aggregates all seeds into a `SimulationResult`.
