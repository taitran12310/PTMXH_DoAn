cd llmfe
export CRDIR=~/doan_work/raw/dl_cresci/Cresci-15 MGTABDIR=~/doan_work/raw/dl_mgtab/MGTAB NTH=3
while kill -0 9218 2>/dev/null; do sleep 15; done
for d in mgtab_stance_off6 mgtab_stance_off7 mgtab_stance_off8 mgtab_stance_off9 mgtab_bot_off5; do echo "### $d $(date +%H:%M)"; FAIR=1 REL=1 BRG=1 nice -n 19 ~/.venvs/doan/bin/python stack2.py $d - 2; done
~/.venvs/doan/bin/python llmfe/g24_sig.py > ~/doan_work/g24_result.txt 2>&1; echo G24DONE
