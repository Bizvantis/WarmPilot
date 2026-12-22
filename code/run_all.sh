#!/usr/bin/env bash
# Reproduce every number and figure. Run from the project folder in Git Bash:
#   bash code/run_all.sh <folder with the unpacked Azure Functions 2019 CSV files>
set -e
export WARMPILOT_WORK=${WARMPILOT_WORK:-work/}; W=$WARMPILOT_WORK; mkdir -p "$W" data results figures
[ -f data/azure2019_apps.npz ] || python -I code/preprocess.py "$1" data/azure2019_apps.npz
python code/prepare_bins.py
gcc -O3 -std=gnu99 -o "${W}sim.exe" code/sim.c -lm
gcc -O3 -std=gnu99 -o "${W}fc.exe" code/faascache.c
"${W}sim.exe" policies "${W}ptr.bin" "${W}min.bin" 11520 20160 "${W}base.bin"
"${W}sim.exe" costwin "${W}ptr.bin" "${W}min.bin" 11520 20160 "${W}mem.bin" "${W}cw.bin"
"${W}fc.exe" "${W}tptr.bin" "${W}tapp.bin" "${W}mem.bin" "${W}fc.bin" 11520 900 1100 1300 1500 1700 2000 2400
python code/test_causality.py
python code/train.py
python code/score.py 11520 20160 test results/hazard_{full,light,noperiod,nohist,notrig}.txt
python code/lstm.py
python code/check_accounting.py
python code/analysis.py; python code/hysteresis.py; python code/extra.py
# robustness experiments (several hours on a laptop)
gcc -O3 -std=gnu99 -o "${W}sim3.exe" code/sim.c -lm
python code/trace_stats.py; python code/robust1.py; python code/robust2.py
python code/train_repeats.py && python code/score_repeats.py
python code/daily.py; python code/robust3.py; python code/scaling.py
# second trace: bash code/run_all.sh <2019 folder> <AzureFunctionsInvocationTraceForTwoWeeksJan2021.txt>
if [ -n "$2" ]; then
  python -I code/preprocess2021.py "$2" data/azure2021_apps.npz; mkdir -p "${W}t21"
  LSTM_SAVE="${W}t21/lstm2019.pt" python code/lstm.py
  gcc -O3 -std=gnu99 -DDOW=6 -o "${W}t21/sim.exe" code/sim.c -lm; cp "${W}fc.exe" "${W}t21/fc.exe"
  WARMPILOT_DATA=data/azure2021_apps.npz WARMPILOT_WORK="${W}t21/" python code/trace2021.py
  WARMPILOT_DATA=data/azure2021_apps.npz WARMPILOT_WORK="${W}t21/" python code/check_trace2021.py
fi
python code/figures.py                       # all figures of the paper
