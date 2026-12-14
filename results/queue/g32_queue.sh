#!/bin/bash
# G32 (ADDENDUM 34): instruction embeddings, then bge + LLM-encoder expert, 2 seeds
cd zeroshot
PY=~/.venvs/doan/bin/python
for d in cora citeseer instagram twiusd_biden reddit; do
  echo "### embed-inst $d $(date +%H:%M)"; INST=1 $PY embed_qwen3.py $d Qwen/Qwen3-Embedding-0.6B qwen3e06i 2>&1 | grep -E "saved|Error|Traceback|assert" | tail -3
done
cd ../llmfe
for d in cora citeseer instagram reddit twiusd_biden_s0 twiusd_biden_s1 twiusd_biden_s2 twiusd_biden_s3 twiusd_biden_s4; do
  echo "### $d $(date +%H:%M)"; TEMB2=qwen3e06,qwen3e06i FAIR=1 ABL=1 NTH=6 $PY stack2.py $d - 2 2>&1 | grep -v -i warn
done
echo "G32DONE $(date +%H:%M)"
