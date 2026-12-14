cd llmstack
export HF_HUB_OFFLINE=1 G=~/doan_work/glbench_dl
echo "### prior llama3b $(date +%H:%M)"; nice -n 19 ~/.venvs/doan/bin/python prior_mlx.py $G/instagram.pt $G/instagram_prior_llama3b.npy mlx-community/Llama-3.2-3B-Instruct-4bit 2>&1 | grep -v -i warn
echo "### cache qwen7b $(date +%H:%M)"; nice -n 19 ~/.venvs/doan/bin/python cache_mlx.py $G/instagram.pt $G/instagram_qwen7b_layers.pt mlx-community/Qwen2.5-Coder-7B-Instruct-4bit 2>&1 | grep -v -i warn
echo "### cache llama3b $(date +%H:%M)"; nice -n 19 ~/.venvs/doan/bin/python cache_mlx.py $G/instagram.pt $G/instagram_llama3b_layers.pt mlx-community/Llama-3.2-3B-Instruct-4bit 2>&1 | grep -v -i warn
cd ../llmfe
echo "### instagram G12 $(date +%H:%M)"; FAIR=1 NTH=3 PRIOR=instagram_prior_llama3b.npy nice -n 19 ~/.venvs/doan/bin/python stack2.py instagram instagram_qwen7b_layers.pt,instagram_llama3b_layers.pt 3
echo G12DONE
