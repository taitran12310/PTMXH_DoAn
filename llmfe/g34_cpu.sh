#!/bin/bash
# G34a + G34c (ADDENDUM 36), CPU chain
cd "$(dirname "$0")"; PY=${PY:-python}
echo "### g34c reddit gcn $(date +%H:%M)"; NTH=3 $PY g34c_gcn.py reddit ~/doan_work/g34 2>&1 | grep -v -i warn
for d in twiusd_biden fox8 botsim; do for s in 0 1 2 3 4; do
  echo "### ${d}_s$s $(date +%H:%M)"; SAVEP=~/doan_work/g34/savep FAIR=1 NTH=3 $PY stack2.py ${d}_s$s - 2 2>&1 | grep -v -i warn | grep -E "OURS-FAIR\+FB|CRITERION|==|Error|Traceback"
done; done
echo "G34CPU DONE $(date +%H:%M)"
