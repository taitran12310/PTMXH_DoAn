cd llmfe
for d in fox8 botsim twiusd_biden; do echo "### $d $(date +%H:%M)"; NTH=3 nice -n 19 ~/.venvs/doan/bin/python baselines.py $d 0-4 2 2>&1 | grep -v Warning; done
echo G23DONE
