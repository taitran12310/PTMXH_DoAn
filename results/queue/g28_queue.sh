# G28 (stack2.py ADDENDUM 30). Usage: bash ~/doan_work/g28_queue.sh  (all 3 sizes x 4 datasets, 2 seeds)
cd llmfe
O=~/doan_work/kaggle_ft/out
for TAG in 1.5b 3b 7b; do
  exec > ~/doan_work/g28_$TAG.txt 2>&1
  for d in instagram reddit cora citeseer; do
    echo "### $d $TAG $(date +%H:%M)"; FAIR=1 ABL=1 FTP=$O/${d}_ft_$TAG.npz FTJ=~/doan_work/ft_jobs/$TAG NTH=4 nice -n 10 ~/.venvs/doan/bin/python stack2.py $d ${d}_llama3b_layers.pt 2 2>&1 | grep -v -i warn
  done
  echo G28DONE $TAG
done
exec > ~/doan_work/g28_result.txt 2>&1
~/.venvs/doan/bin/python g28_sum.py
