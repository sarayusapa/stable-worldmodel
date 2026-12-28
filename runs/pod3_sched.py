"""Pod 3 (Dec 28, 6 h budget, no omen): priority-ordered job DAG with N parallel slots.

  cd /workspace/swm && .venv/bin/python runs/pod3_sched.py      (inside tmux)

Re-reads runs/pod3_jobs.py every cycle (edit it to add / reorder jobs) and runs/logs/pod3/slots
(number of parallel jobs). A job is done when runs/logs/pod3/done/<name> exists; a failed job
gets runs/logs/pod3/failed/<name> (delete it to requeue). CUDA OOM is retried up to 6 times.
Status every cycle in runs/logs/pod3/status.txt, events in runs/logs/pod3/events.log.
"""
import os
import subprocess
import time

ROOT = '/workspace/swm'
L = f'{ROOT}/runs/logs/pod3'
os.chdir(ROOT)
for d in ('done', 'failed', 'jobs'):
    os.makedirs(f'{L}/{d}', exist_ok=True)


def ev(msg):
    with open(f'{L}/events.log', 'a') as f:
        f.write(time.strftime('%F %T ') + msg + '\n')


def load_jobs():
    g = {}
    exec(open(f'{ROOT}/runs/pod3_jobs.py').read(), g)
    return g['JOBS'], g.get('CAPS', {})


running, ooms = {}, {}
ev('scheduler start')
while True:
    try:
        jobs, caps = load_jobs()
    except Exception as e:  # keep running on a bad edit
        ev(f'jobs file error: {e!r}')
        time.sleep(30)
        continue
    slots = int(open(f'{L}/slots').read()) if os.path.exists(f'{L}/slots') else 12
    done = set(os.listdir(f'{L}/done'))
    failed = set(os.listdir(f'{L}/failed'))
    for name, (p, t0, grp) in list(running.items()):
        rc = p.poll()
        if rc is None:
            continue
        del running[name]
        dt = (time.time() - t0) / 60
        log = f'{L}/jobs/{name}.log'
        if rc == 0:
            open(f'{L}/done/{name}', 'w').write(f'{dt:.1f} min\n')
            ev(f'done {name} ({dt:.1f} min)')
        else:
            txt = open(log, errors='ignore').read()[-20000:]
            if ('out of memory' in txt or 'OutOfMemoryError' in txt) and ooms.get(name, 0) < 6:
                ooms[name] = ooms.get(name, 0) + 1
                ev(f'OOM retry {ooms[name]} {name}')
            else:
                last = [ln for ln in txt.strip().splitlines() if ln.strip()][-1:] or ['']
                open(f'{L}/failed/{name}', 'w').write(f'rc={rc} after {dt:.1f} min: {last[0][:300]}\n')
                ev(f'FAILED {name} rc={rc} ({dt:.1f} min): {last[0][:200]}')
    done = set(os.listdir(f'{L}/done'))
    failed = set(os.listdir(f'{L}/failed'))
    pending = []
    for j in jobs:
        n = j['name']
        if n in done or n in failed or n in running:
            continue
        pending.append(j)
        deps_ok = all((os.path.exists(d[5:]) if d.startswith('file:') else d in done) for d in j.get('deps', []))
        if not deps_ok or len(running) >= slots:
            continue
        grp = j.get('group')
        if grp and sum(1 for r in running.values() if r[2] == grp) >= caps.get(grp, 99):
            continue
        p = subprocess.Popen(['bash', '-c', j['cmd']], stdout=open(f'{L}/jobs/{n}.log', 'w'),
                             stderr=subprocess.STDOUT, start_new_session=True)
        running[n] = (p, time.time(), grp)
        ev(f'start {n}')
    blocked = [j['name'] for j in pending if j['name'] not in running]
    with open(f'{L}/status.txt', 'w') as f:
        f.write(time.strftime('%F %T') + f'  slots={slots} running={len(running)} done={len(done)} '
                f'failed={len(failed)} waiting={len(blocked)}\n')
        for n, (p, t0, g) in running.items():
            f.write(f'  RUN {n} {(time.time() - t0) / 60:.0f} min\n')
        for n in sorted(failed):
            f.write(f'  FAIL {n}\n')
        f.write('  next: ' + ' '.join(blocked[:15]) + '\n')
    if not running and not blocked:
        ev('all jobs finished')
    time.sleep(10)
