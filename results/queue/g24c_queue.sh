# G24 completion (ADDENDUM 26: 10 splits pre-registered; 26a reduced bot to 6 for time). Deadline moved to 09/12 -> run bot off6-9.
cd llmfe
export CRDIR=~/doan_work/raw/dl_cresci/Cresci-15 MGTABDIR=~/doan_work/raw/dl_mgtab/MGTAB NTH=3
for d in mgtab_bot_off6 mgtab_bot_off7 mgtab_bot_off8 mgtab_bot_off9; do echo "### $d $(date +%H:%M)"; FAIR=1 REL=1 BRG=1 nice -n 19 ~/.venvs/doan/bin/python stack2.py $d - 2 2>&1 | grep -v -i warn; done
~/.venvs/doan/bin/python g24_sig.py > ~/doan_work/g24_result_full.txt 2>&1; echo G24CDONE
