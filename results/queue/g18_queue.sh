#!/bin/bash
cd social3
for f in 0.01 0.02; do
  echo "### RGT FL $f stance seeds 1-4 $(date +%H:%M)"
  SELIDX="~/doan_work/selidx/mgtab_stance_off{sd}_$f.npy" NTH=3 nice -n 19 ~/.venvs/doan/bin/python repro_official.py ~/doan_work/raw/dl_cresci/Cresci-15 ~/doan_work/raw/dl_mgtab/MGTAB stance RGT official 1-4 2>&1 | grep -v -i warn
done
echo G18DONE
