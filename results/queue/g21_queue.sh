#!/bin/bash
cd llmfe
export MGTABDIR=~/doan_work/raw/dl_mgtab/MGTAB NTH=3 FAIR=1 SAVEP=~/doan_work/preds_fl
for f in 0.01 0.02; do for s in 1 2 3 4; do d=mgtab_stance_off$s
  echo "### OURS FP $d $f $(date +%H:%M)"; SELIDX=~/doan_work/selidx/${d}_fp$f.npy SELTAG=fp$f nice -n 19 ~/.venvs/doan/bin/python stack2.py $d - 2 2>&1 | grep -v -i warn
done; done
cd ../social3
for f in 0.01 0.02; do echo "### RGT FP $f stance seeds 1-4 $(date +%H:%M)"
  SELIDX="~/doan_work/selidx/mgtab_stance_off{sd}_fp$f.npy" nice -n 19 ~/.venvs/doan/bin/python repro_official.py ~/doan_work/raw/dl_cresci/Cresci-15 ~/doan_work/raw/dl_mgtab/MGTAB stance RGT official 1-4 2>&1 | grep -v -i warn
done; echo G21DONE
