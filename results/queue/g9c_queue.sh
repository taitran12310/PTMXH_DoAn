cd llmfe
export CRDIR=~/doan_work/raw/dl_cresci/Cresci-15 MGTABDIR=~/doan_work/raw/dl_mgtab/MGTAB NTH=3
for d in mgtab_stance_off2 mgtab_bot_off2 mgtab_stance_off3 mgtab_bot_off3 mgtab_stance_off4 mgtab_bot_off4; do echo "### $d $(date +%H:%M)"; FAIR=1 REL=1 BRG=1 nice -n 19 ~/.venvs/doan/bin/python stack2.py $d - 2; done
echo G9CDONE
