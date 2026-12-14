# G29 (stack2.py ADDENDUM 31): rerun G28 1.5B with SAVEP for the degree analysis. Runs beside G28 with 2 threads.
cd llmfe
O=~/doan_work/kaggle_ft/out
exec > ~/doan_work/g29_savep.txt 2>&1
for d in instagram reddit cora citeseer; do
  echo "### $d $(date +%H:%M)"; SAVEP=~/doan_work/g29_savep FAIR=1 ABL=1 FTP=$O/${d}_ft_1.5b.npz FTJ=~/doan_work/ft_jobs/1.5b NTH=2 nice -n 15 ~/.venvs/doan/bin/python stack2.py $d ${d}_llama3b_layers.pt 2 2>&1 | grep -v -i warn
done
echo G29DONE
