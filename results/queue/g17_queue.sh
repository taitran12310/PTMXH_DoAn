#!/bin/bash
cd llmfe
export MGTABDIR=~/doan_work/raw/dl_mgtab/MGTAB NTH=3 FAIR=1 SAVEP=~/doan_work/preds_fl
for c in "mgtab_stance_off3 0.01" "mgtab_stance_off4 0.01" "mgtab_stance_off3 0.02" "mgtab_stance_off4 0.02"; do
  set -- $c
  echo "### $1 RANDOM $2 $(date +%H:%M)"; LOWLAB=$2 nice -n 19 ~/.venvs/doan/bin/python stack2.py $1 - 2 2>&1 | grep -v -i warn
  echo "### $1 FL $2 $(date +%H:%M)"; SELIDX=~/doan_work/selidx/$1_$2.npy SELTAG=fl$2 nice -n 19 ~/.venvs/doan/bin/python stack2.py $1 - 2 2>&1 | grep -v -i warn
done
echo G17DONE
