"""Write npz copies with the splits the official MGTAB scripts actually use (see repro_official.py P1/P2):
cresci15_off.npz (val/test swapped), mgtab_{bot,stance}_off{s}.npz (sklearn shuffle(random_state=s), s=0..4).
Usage: prep_official_splits.py <npz dir>"""
import sys, os, numpy as np
from sklearn.utils import shuffle
d = sys.argv[1]
z = dict(np.load(os.path.join(d, 'cresci15.npz'))); z['va'], z['te'] = z['te'], z['va']; np.savez(os.path.join(d, 'cresci15_off.npz'), **z)
for t in ('mgtab_bot', 'mgtab_stance'):
    z = dict(np.load(os.path.join(d, t + '.npz'))); N = len(z['y'])
    for s in range(5):
        i = shuffle(np.arange(N), random_state=s); z.update(tr=i[:int(.7 * N)], va=i[int(.7 * N):int(.9 * N)], te=i[int(.9 * N):])
        np.savez(os.path.join(d, f'{t}_off{s}.npz'), **z)
print('done')
