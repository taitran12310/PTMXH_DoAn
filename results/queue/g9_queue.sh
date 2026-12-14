cd llmfe
export CRDIR=~/doan_work/raw/dl_cresci/Cresci-15 MGTABDIR=~/doan_work/raw/dl_mgtab/MGTAB NTH=3
echo "### cresci15_off $(date +%H:%M)"; FAIR=1 BRG=1 nice -n 19 ~/.venvs/doan/bin/python stack2.py cresci15_off - 2
for d in mgtab_stance_off0 mgtab_bot_off0 mgtab_stance_off1 mgtab_bot_off1; do echo "### $d $(date +%H:%M)"; FAIR=1 REL=1 BRG=1 nice -n 19 ~/.venvs/doan/bin/python stack2.py $d - 2; done
echo G9DONE
