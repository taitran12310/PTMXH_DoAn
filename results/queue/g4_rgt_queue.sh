cd social3
for job in "0.01 bot" "0.02 stance" "0.02 bot"; do set -- $job
  echo "### RGT LOWLAB=$1 $2 seeds 1-2 $(date +%H:%M)"
  LOWLAB=$1 NTH=3 nice -n 19 ~/.venvs/doan/bin/python repro_official.py <tmp>/dl_cresci/Cresci-15 <tmp>/dl_mgtab/MGTAB $2 RGT official 1-2
done
echo RGTDONE
