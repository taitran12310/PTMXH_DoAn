#!/bin/bash
cd llmfe
export NTH=3 FAIR=1 SAVEP=~/doan_work/preds_fl
for s in 0 1 2 3 4; do for f in 0.01 0.02; do d=twiusd_biden_s$s
  echo "### $d RANDOM $f $(date +%H:%M)"; LOWLAB=$f nice -n 19 ~/.venvs/doan/bin/python stack2.py $d - 2 2>&1 | grep -v -i warn
  echo "### $d FL $f $(date +%H:%M)"; SELIDX=~/doan_work/selidx/${d}_$f.npy SELTAG=fl$f nice -n 19 ~/.venvs/doan/bin/python stack2.py $d - 2 2>&1 | grep -v -i warn
done; done
echo G19DONE
