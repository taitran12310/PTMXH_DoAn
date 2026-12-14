#!/bin/bash
# G34e (ADDENDUM 36): bge-large embedding on MPS, then TEMB2=bgel stacking on TwiUSD 5 splits
cd "$(dirname "$0")/../zeroshot"; PY=${PY:-python}
echo "### embed bgel $(date +%H:%M)"; $PY embed_qwen3.py twiusd_biden BAAI/bge-large-en-v1.5 bgel 2>&1 | grep -v -i warn | grep -E "saved|Error|Traceback|assert|/[0-9]+ [0-9]+s" | tail -4
cd ../llmfe
for s in 0 1 2 3 4; do echo "### twiusd_biden_s$s $(date +%H:%M)"; TEMB2=bgel,qwen3e06 FAIR=1 ABL=1 NTH=3 $PY stack2.py twiusd_biden_s$s - 2 2>&1 | grep -v -i warn; done
echo "G34GPU DONE $(date +%H:%M)"
