cd llmfe
P=~/.venvs/doan/bin/python
for a in "cresci15_off - 2" "instagram - 3" "reddit - 2" "fox8 0-4 2" "botsim 0-4 2" "twiusd_biden 0-4 2"; do echo "### $a $(date +%H:%M)"; NTH=3 nice -n 10 $P cs_baseline.py $a 2>&1 | grep -v -i warn; done
echo G33CDONE
