cd pilot
G=~/doan_work/glbench_dl
echo "### cache reddit llama3b $(date +%H:%M)"
[ -f $G/reddit_llama3b_layers.pt ] || nice -n 19 ~/.venvs/doan/bin/python llmstack/cache_mlx.py $G/reddit.pt $G/reddit_llama3b_layers.pt mlx-community/Llama-3.2-3B-Instruct-4bit 96 2>&1 | grep -v -i warn | grep -E "layers|000 /|saved|Error|Traceback"
cd llmfe
for d in cora citeseer instagram reddit; do echo "### $d $(date +%H:%M)"; FAIR=1 ABL=1 NTH=3 nice -n 19 ~/.venvs/doan/bin/python stack2.py $d ${d}_llama3b_layers.pt 2 2>&1 | grep -v -i warn; done
for s in 0 1 2 3 4; do echo "### twiusd_biden_s$s $(date +%H:%M)"; FAIR=1 ABL=1 NTH=3 nice -n 19 ~/.venvs/doan/bin/python stack2.py twiusd_biden_s$s - 2 2>&1 | grep -v -i warn; done
echo G25DONE
