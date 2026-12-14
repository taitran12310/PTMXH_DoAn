cd llmfe
export CRDIR=~/doan_work/raw/dl_cresci/Cresci-15 MGTABDIR=~/doan_work/raw/dl_mgtab/MGTAB NTH=3
for s in 5 6 7 8 9; do for t in stance bot; do d=mgtab_${t}_off$s; echo "### $d $(date +%H:%M)"; FAIR=1 REL=1 BRG=1 nice -n 19 ~/.venvs/doan/bin/python stack2.py $d - 2; done; done
echo G24DONE
