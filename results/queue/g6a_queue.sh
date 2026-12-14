cd llmfe
for d in mgtab_bot_off3 mgtab_bot_off4; do echo "### $d $(date +%H:%M)"
FAIR=1 REL=1 UREL=1 MGTABDIR=~/doan_work/raw/dl_mgtab/MGTAB NTH=3 nice -n 19 ~/.venvs/doan/bin/python stack2.py $d - 2; done
echo G6ACDONE
