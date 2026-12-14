#!/bin/bash
# G31 (ADDENDUM 33): Qwen3-Embedding-0.6B text encoder -> stack2 FAIR ABL arms, 2 seeds
cd zeroshot
PY=~/.venvs/doan/bin/python
for d in citeseer instagram reddit twiusd_biden; do
  f=$([ $d = twiusd_biden ] && echo ~/doan_work/data/${d}_qwen3e06.npy || ([ $d = citeseer ] && echo ~/doan_work/glbench_dl/${d}_qwen3e06.npy || echo ~/doan_work/data/${d}_qwen3e06.npy))
  [ -f $f ] && continue
  echo "### embed $d $(date +%H:%M)"; $PY embed_qwen3.py $d 2>&1 | grep -v -i warn | grep -E "saved|Error|Traceback|assert|/[0-9]+ [0-9]+s" | tail -3
done
cd ../llmfe
for d in cora citeseer instagram reddit; do echo "### $d $(date +%H:%M)"; TEMB=qwen3e06 FAIR=1 ABL=1 NTH=6 $PY stack2.py $d - 2 2>&1 | grep -v -i warn; done
for s in 0 1 2 3 4; do echo "### twiusd_biden_s$s $(date +%H:%M)"; TEMB=qwen3e06 FAIR=1 ABL=1 NTH=6 $PY stack2.py twiusd_biden_s$s - 2 2>&1 | grep -v -i warn; done
for d in cora citeseer instagram reddit; do echo "### bge-ref $d $(date +%H:%M)"; FAIR=1 ABL=1 NTH=6 $PY stack2.py $d - 2 2>&1 | grep -v -i warn; done
echo "G31DONE $(date +%H:%M)"
