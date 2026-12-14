cd llmfe
P=~/.venvs/doan/bin/python
for s in 0 1 2 3 4; do echo "### fox8f_s$s $(date +%H:%M)"; FAIR=1 NTH=3 nice -n 10 $P stack2.py fox8f_s$s - 2 2>&1 | grep -v -i warn; done
echo "### baselines fox8f $(date +%H:%M)"; NTH=3 nice -n 10 $P baselines.py fox8f 0-4 2 2>&1 | grep -v -i warn
echo G33DDONE
