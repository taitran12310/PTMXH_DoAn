#!/bin/bash
cd llmfe
export NTH=3 FAIR=1 SAVEP=~/doan_work/preds_cite; mkdir -p $SAVEP; S=~/doan_work/selcite
for d in cora citeseer; do for r in 0 1 2; do for per in 5 20; do for a in rand fl fp; do
  echo "### $d r$r $per $a $(date +%H:%M)"
  SELIDX=$S/${d}_r${r}_${per}_$a.npy TEIDX=$S/${d}_r${r}_te.npy SELTAG=r${r}_${per}_$a nice -n 19 ~/.venvs/doan/bin/python stack2.py $d - 2 2>&1 | grep -v -i warn
done; done; done; done
echo G20DONE
