# WarmPilot

Code and results for the paper *WarmPilot: Fleet-Wide Hazard Prediction for Cost-Aware Keep-Alive and Pre-Warming in Serverless Computing*.

WarmPilot decides once per minute whether an idle serverless application should stay in memory. One LightGBM model, trained on all applications together, predicts the probability of an invocation in the next minute (the hazard). The application is kept or loaded when this probability is above a threshold that follows from the price of a cold start and the memory size of the application.

## Contents

| Path | What it is |
|---|---|
| `code/sim.c` | Minute-resolution simulator, baseline policies and feature generator |
| `code/faascache.c` | FaasCache (greedy-dual) baseline |
| `code/preprocess.py`, `code/preprocess2021.py` | Convert the two Azure traces |
| `code/train.py`, `code/score.py` | Train the hazard model and score the test days |
| `code/lstm.py` | LSTM baseline |
| `code/evaluate.py`, `code/analysis.py` | Cold starts, wasted memory, cost and confidence intervals |
| `code/robust1.py`, `robust2.py`, `robust3.py`, `daily.py`, `scaling.py` | Robustness experiments |
| `code/trace2021.py` | Test on the 2021 trace |
| `code/test_causality.py`, `check_accounting.py`, `check_trace2021.py` | Leakage test and independent checks |
| `code/figures.py` | Figures |
| `results/` | Result files and trained models (`hazard_*.txt`) |
| `data/azure2021_apps.npz` | 2021 trace, reduced to active minutes per application |

## Requirements

Python 3.10, `gcc`, and Bash (Git Bash on Windows). No GPU is needed.

```
pip install -r requirements.txt
```

## Data

The traces were published by Microsoft in the [Azure Public Dataset](https://github.com/Azure/AzurePublicDataset) under the CC-BY license.

- **2019 trace:** download and unpack *Azure Functions Trace 2019*. The converted file is too large for GitHub, so `run_all.sh` builds it.
- **2021 trace:** a converted copy is included in `data/`.

Please cite the original papers when you use the traces: Shahrad et al., USENIX ATC 2020 (2019 trace) and Zhang et al., SOSP 2021 (2021 trace).

## Run

From the repository folder:

```
bash code/run_all.sh <folder with the 2019 CSV files> <2021 trace .txt file>
```

The second argument is optional. The full run takes several hours on a laptop and writes about 10 to 15 GB of temporary files to `work/`.

To redraw a figure that needs only the stored results:

```
python code/figures.py tradeoff
```
