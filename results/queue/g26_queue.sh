# G26/G27 (stack2.py ADDENDUM 28/28a/29). Usage: TAG=1.5b|3b|7b bash ~/doan_work/g26_queue.sh
# needs ~/doan_work/kaggle_ft/out/<ds>_ft_<TAG>.npz (1.5b also accepts the old name <ds>_ft.npz). Missing datasets are skipped.
TAG=${TAG:-1.5b}
exec > ~/doan_work/g26_ft_$TAG.txt 2>&1
cd llmfe
O=~/doan_work/kaggle_ft/out
for d in cora citeseer instagram reddit; do
  F=$O/${d}_ft_$TAG.npz; [ -f $F ] || { [ $TAG = 1.5b ] && [ -f $O/${d}_ft.npz ] && F=$O/${d}_ft.npz; }
  [ -f $F ] || { echo "### $d SKIPPED (no $F)"; continue; }
  echo "### $d $TAG $(date +%H:%M)"; FAIR=1 ABL=1 FTP=$F NTH=3 nice -n 19 ~/.venvs/doan/bin/python stack2.py $d ${d}_llama3b_layers.pt 2 2>&1 | grep -v -i warn
done
echo G26DONE $TAG
~/.venvs/doan/bin/python g26_sum.py ~/doan_work/g26_ft_$TAG.txt > ~/doan_work/g26_result_$TAG.txt 2>&1
~/.venvs/doan/bin/python g27_sum.py > ~/doan_work/g27_result.txt 2>&1
~/.venvs/doan/bin/python report/fig_g27.py > ~/doan_work/g27_fig.txt 2>&1
