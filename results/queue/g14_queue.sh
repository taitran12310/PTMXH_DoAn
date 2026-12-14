cd llmfe
echo "### instagram G14 $(date +%H:%M)"; FAIR=1 SELF=1 NTH=3 PRIOR=instagram_prior_llama3b.npy nice -n 19 ~/.venvs/doan/bin/python stack2.py instagram instagram_qwen7b_layers.pt,instagram_llama3b_layers.pt,instagram_glbx_layers.pt 3
echo G14DONE
