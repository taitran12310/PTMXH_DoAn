cd llmfe
echo "### instagram caches $(date +%H:%M)"
FAIR=1 IREL=1 NTH=3 nice -n 19 ~/.venvs/doan/bin/python stack2.py instagram instagram_qwen7b_layers.pt,instagram_llama3b_layers.pt 3
echo "### reddit $(date +%H:%M)"
FAIR=1 IREL=1 NTH=3 nice -n 19 ~/.venvs/doan/bin/python stack2.py reddit - 2
echo "### cresci15_off $(date +%H:%M)"
FAIR=1 IREL=1 NTH=3 nice -n 19 ~/.venvs/doan/bin/python stack2.py cresci15_off - 2
echo G8DONE
