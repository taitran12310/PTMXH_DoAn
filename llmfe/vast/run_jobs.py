"""Multi-GPU job queue for ft_worker.py (G27 7B, stack2.py ADDENDUM 29/29b). Called by run.sh.
One (dataset, seed, fold) job per process, one process per GPU at a time; a free GPU takes the next job.
Finished jobs (<out>/<ds>_s<seed>_f<fold>.npz) are skipped, so re-running resumes. A failed job is retried once.

  python run_jobs.py run   --out DIR --logs DIR --datasets cora,citeseer,instagram,reddit [--seeds 2]
  python run_jobs.py smoke --out DIR --logs DIR      # 1 tiny job (FT_LIMIT=32) per GPU on Cora, then checks the files
Hyper-parameters come from the environment set by run.sh (same values as the Kaggle 1.5B/3B runs)."""
import argparse, gzip, json, os, signal, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')


def gpus():
    vis = os.environ.get('CUDA_VISIBLE_DEVICES')
    if vis: return [g.strip() for g in vis.split(',') if g.strip()]
    try: out = subprocess.run(['nvidia-smi', '--query-gpu=index', '--format=csv,noheader'], capture_output=True, text=True).stdout
    except FileNotFoundError: out = ''
    return [l.strip() for l in out.splitlines() if l.strip()] or ['0']


def hms(s):
    s = int(s); return f'{s // 3600}h{s % 3600 // 60:02d}m'


def output_ok(fn, limited=False):
    """Full-run job file must hold finite probabilities summing to 1 on every node (catches fp16 overflow -> NaN)."""
    try:
        z = np.load(fn); P = z['P'].astype(np.float32)
        if limited: return bool(np.isfinite(P).all())  # FT_LIMIT runs predict only a few rows; smoke() checks those
        return bool(np.isfinite(P).all() and np.allclose(P.sum(1), 1, atol=2e-2) and 0 <= float(z['val']) <= 1)
    except Exception as e:  # noqa: BLE001
        print(f'  cannot read {fn}: {e}', flush=True); return False


RUNNING = {}


def _stop(sig, frm):
    for p in list(RUNNING): p.terminate()
    print(f'  stopped by signal {sig}: terminated {len(RUNNING)} running job(s)', flush=True); sys.exit(1)


signal.signal(signal.SIGTERM, _stop); signal.signal(signal.SIGINT, _stop); signal.signal(signal.SIGHUP, _stop)


def run_queue(jobs, out, logs, extra_env=None, retries=1):
    """jobs: list of (ds, seed, fold). Returns list of failed jobs."""
    os.makedirs(out, exist_ok=True); os.makedirs(logs, exist_ok=True)
    free, todo, running, failed, tries, dur = gpus(), list(jobs), RUNNING, [], {}, {}
    total, t_start = len(todo), time.time()
    print(f'  {total} jobs on GPU {",".join(free)}', flush=True)
    while todo or running:
        while todo and free:
            g = free.pop(0); job = todo.pop(0); ds, s, f = job
            tries[job] = tries.get(job, 0) + 1
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, TOKENIZERS_PARALLELISM='false', **(extra_env or {}))
            log = open(os.path.join(logs, f'{ds}_s{s}_f{f}.log'), 'a')
            log.write(f'\n===== start {time.strftime("%Y-%m-%d %H:%M:%S")} GPU {g} try {tries[job]}\n'); log.flush()
            p = subprocess.Popen([sys.executable, os.path.join(HERE, 'ft_worker.py'), os.path.join(DATA, f'{ds}.json.gz'), out, f'{s}:{f}'],
                                 env=env, stdout=log, stderr=subprocess.STDOUT)
            running[p] = (job, g, time.time(), log)
            print(f'  {time.strftime("%H:%M")} start {ds} s{s} f{f} on GPU {g} (try {tries[job]})', flush=True)
        time.sleep(5)
        for p in [p for p in running if p.poll() is not None]:
            job, g, t0, log = running.pop(p); log.close(); free.append(g); ds, s, f = job
            fn = os.path.join(out, f'{ds}_s{s}_f{f}.npz'); okfile = os.path.exists(fn)
            if p.returncode == 0 and okfile and not output_ok(fn, limited=bool((extra_env or {}).get('FT_LIMIT') or os.environ.get('FT_LIMIT'))):
                os.replace(fn, fn + '.bad'); okfile = False
                print(f'  {ds} s{s} f{f}: output has NaN/inf or rows not summing to 1 -> moved to {fn}.bad', flush=True)
            if p.returncode == 0 and okfile:
                dur.setdefault(ds, []).append(time.time() - t0)
                left = len(todo) + len(running)
                print(f'  {time.strftime("%H:%M")} DONE  {ds} s{s} f{f} in {hms(time.time() - t0)} | {total - left - len(failed)}/{total} done, '
                      f'elapsed {hms(time.time() - t_start)}, ETA ~{hms(eta(todo, running, dur, len(gpus())))}', flush=True)
            else:
                tail = ''.join(open(os.path.join(logs, f'{ds}_s{s}_f{f}.log'), errors='replace').readlines()[-25:])
                print(f'  {time.strftime("%H:%M")} FAIL  {ds} s{s} f{f} on GPU {g} (exit {p.returncode}). Last log lines:\n{tail}', flush=True)
                if tries[job] <= retries: todo.insert(0, job)
                else: failed.append(job)
    return failed


SIZES = {}


def eta(todo, running, dur, ng):
    """Rough remaining time: mean finished-job time per dataset (unknown datasets: scaled by number of texts (inference over all nodes dominates; training steps are fixed))."""
    if not dur: return 0
    known = {d: np.mean(v) for d, v in dur.items()}
    ref_d, ref_t = next(iter(known.items()))
    size = lambda d: SIZES.setdefault(d, len(json.load(gzip.open(os.path.join(DATA, f'{d}.json.gz'), 'rt'))['texts']))
    cache = {}

    def t(d):
        if d in known: return known[d]
        if d not in cache: cache[d] = ref_t * size(d) / size(ref_d)
        return cache[d]
    rest = sum(t(d) for d, _, _ in todo) + sum(max(0, t(j[0]) - (time.time() - t0)) for j, _, t0, _ in running.values())
    return rest / max(ng, 1)


def smoke(out, logs):
    import shutil
    shutil.rmtree(out, ignore_errors=True)
    g = gpus(); jobs = [('cora', 0, i % 5) for i in range(len(g))]
    t0 = time.time()
    failed = run_queue(jobs, out, logs, extra_env={'FT_LIMIT': '32'}, retries=0)
    if failed: print('SMOKE: FAILED (job crashed, see log above)'); return 1
    D = json.load(gzip.open(os.path.join(DATA, 'cora.json.gz'), 'rt'))
    N, K = len(D['y']), D['K']; tr, va = np.array(D['tr']), np.array(D['va'])
    pset = np.r_[tr[:32], va[:32]]; bad = []
    for ds, s, f in jobs:
        z = np.load(os.path.join(out, f'{ds}_s{s}_f{f}.npz'))
        P = z['P'].astype(np.float32)
        checks = {'shape': P.shape == (N, K), 'finite': bool(np.isfinite(P).all()),
                  'rows sum to 1': bool(np.allclose(P[pset].sum(1), 1, atol=2e-2)),
                  'model': str(z['model']) == os.environ['FT_MODEL'], '4bit': bool(z['q4']) == (os.environ.get('FT_4BIT') == '1'),
                  'val acc': 0 <= float(z['val']) <= 1}
        print(f'  {ds} s{s} f{f}: ' + ', '.join(f'{k} {"ok" if v else "BAD"}' for k, v in checks.items()) +
              f' | val acc {100 * float(z["val"]):.1f} (tiny run, value not meaningful)', flush=True)
        if not all(checks.values()): bad.append((ds, s, f))
    print(f'SMOKE: {"PASSED" if not bad else "FAILED " + str(bad)} in {hms(time.time() - t0)}', flush=True)
    return 0 if not bad else 1


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['run', 'smoke']); ap.add_argument('--out', required=True); ap.add_argument('--logs', required=True)
    ap.add_argument('--datasets', default='cora,citeseer,instagram,reddit'); ap.add_argument('--seeds', type=int, default=2)
    a = ap.parse_args()
    if a.mode == 'smoke': sys.exit(smoke(a.out, a.logs))
    dss = [d for d in a.datasets.split(',') if d]
    jobs = [(d, s, f) for d in dss for s in range(a.seeds) for f in range(5) if not os.path.exists(os.path.join(a.out, f'{d}_s{s}_f{f}.npz'))]
    done = len(dss) * a.seeds * 5 - len(jobs)
    if done: print(f'  {done} jobs already finished earlier -> skipped', flush=True)
    failed = run_queue(jobs, a.out, a.logs)
    if failed: print(f'RUN: {len(failed)} job(s) failed twice: {failed}. Fix the cause, then run run.sh again (finished jobs are kept).'); sys.exit(1)
    print('RUN: all jobs finished', flush=True)
