"""rec_tables: compression and performance tables of the reconnection section (one .tex file, also printed).

    python3 publication/rec_tables.py

On turso: `module load Python/3.12.16` and use the installed analysator package; the performance table calls sacct.
Runs: rec_common.py.

compression  spectra run, per bulk file TABLE_FILES and over all bulk files: t, share of cells at the order cap, mean
             order, median stored Parseval delta, compression ratio = dense VDF bytes of the VLSV file / float32
             coefficient bytes (both from the log).
performance  sacct: nodes, allocated hardware threads, walltime and allocated CPU-hours = walltime x allocated
             threads (turso does not record the CPU time used); phiprof_0.txt: timesteps, the Hermite timer (round
             trip or forward transform), its share of main and the matching CPU-hours. The runs used different
             nodes, so walltimes and CPU-hours are not one to one between them; the Hermite share is.
Output: PLOTDIR/rec_tables.tex (needs \\usepackage{booktabs}).
"""
import os, re, subprocess
import numpy as np
from common import PLOTDIR
import analysator as pt
from rec_common import SPECTRA, PERF_RUNS, read_cfg

TABLE_FILES = [0, 1, 45]  # bulk files of the per-write rows of the compression table


def hermite_log(rundir):
    """Per Hermite write of the log: (what, t, coefficient bytes, dense block bytes); what = initial, bulk N, restart."""
    out, what, t, nb = [], None, None, 0
    w = re.compile(r'\(IO\): Writing (initial state|spatial cell and reduced system data|restart data) to disk'
                   r'(?:, tstep = \d+ t = ([-\d.eE+]+))?')
    h = re.compile(r'Hermite VDF output.*coefficient bytes (\d+) vs dense block bytes (\d+)')
    with open(os.path.join(rundir, 'logfile.txt')) as fh:
        for line in fh:
            if m := w.search(line):
                kind = m.group(1)
                what = 'initial' if kind == 'initial state' else 'restart' if kind == 'restart data' else f'bulk {nb}'
                nb += kind.startswith('spatial')
                t = float(m.group(2)) if m.group(2) else 0.0
            elif m := h.search(line):
                out.append((what, t, int(m.group(1)), int(m.group(2))))
    return out


def phiprof(rundir):
    """{timer name: (count, average time [s])} from phiprof_0.txt, first occurrence of each name."""
    out = {}
    with open(os.path.join(rundir, 'phiprof_0.txt')) as fh:
        for line in fh:
            p = line.split('|')
            if len(p) > 7:
                try:
                    out.setdefault(p[4].strip(), (float(p[5]), float(p[6])))
                except ValueError:
                    pass
    return out


def sacct(rundir):
    """Job id, nodes, allocated threads, walltime [s], allocated CPU time [s] and node list of the run's job."""
    job = max(re.findall(r'slurm-(\d+)\.out', ' '.join(os.listdir(rundir))), key=int)
    line = subprocess.run(['sacct', '-M', 'turso', '-j', job, '-X', '-n', '-P',
                           '--format=NNodes,AllocCPUS,ElapsedRaw,CPUTimeRAW,NodeList'],
                          capture_output=True, text=True, check=True).stdout.splitlines()[0].split('|')
    return dict(job=job, nodes=int(line[0]), threads=int(line[1]), wall=float(line[2]), cpu=float(line[3]),
                nodelist=line[4])


def compression_table():
    cfg = read_cfg(SPECTRA)
    cap, tol = int(cfg['Asterix', 'hermite_max_order']), float(cfg['Asterix', 'hermite_tolerance'])
    bulk = {what: (t, c, d) for what, t, c, d in hermite_log(SPECTRA) if what.startswith('bulk')}
    stored = {}                                                            # bulk file -> (order, delta) per cell
    for what in bulk:
        i = int(what.split()[1])
        r = pt.vlsvfile.VlsvReader(os.path.join(SPECTRA, f'bulk_compressed.{i:07d}.vlsv'))
        stored[i] = (np.atleast_1d(r.read(name='proton', tag='HERMITEORDER')).astype(int),
                     np.asarray(r.read(name='proton', tag='HERMITEMETA'), dtype=float).reshape(-1, 5)[:, 4])
    row = lambda t, order, delta, c, d: [t, f'{100 * np.mean(order == cap):.0f} %', f'{order.mean():.1f}',
                                         f'{np.median(delta):.4f}', f'{d / c:.0f}']
    header = ['t [s]', 'cells at cap', 'mean order', r'median $\delta$', 'compression ratio']
    rows = [row(f'{bulk[f"bulk {i}"][0]:.1f}', *stored[i], *bulk[f'bulk {i}'][1:]) for i in TABLE_FILES]
    t = [v[0] for v in bulk.values()]
    rows.append(row(f'all ({min(t):.0f}-{max(t):.0f})', np.concatenate([o for o, _ in stored.values()]),
                    np.concatenate([d for _, d in stored.values()]), sum(v[1] for v in bulk.values()),
                    sum(v[2] for v in bulk.values())))
    p = phiprof(SPECTRA)
    calls, forward = p['hermite-transform']
    sim, steps = p['Simulation'][1], int(p['Propagate'][0])
    caption = (f'Compression of the reconnection run (max order {cap}, tolerance {tol}) at single bulk files and over '
               f'all {len(bulk)}: compression ratio = bytes of the dense VDF in the VLSV file / bytes of the float32 '
               f'Hermite coefficients. The forward transform took {forward:.0f} s of the {sim:.0f} s simulation '
               f'({100 * forward / sim:.1f} %): {forward / calls:.2f} s per write against {sim / calls:.0f} s of '
               f'simulation between writes (one write every {cfg["io", "system_write_t_interval"]} s of simulated '
               f'time, ~{steps / calls:.0f} time steps).')
    return header, rows, caption


def performance_table():
    header = ['run', 'nodes', 'threads', 'walltime [h]', 'timesteps', 'CPU-h', 'Hermite [s]', 'Hermite share',
              'Hermite CPU-h']
    rows = []
    for label, (rundir, timer) in PERF_RUNS.items():
        s, p = sacct(rundir), phiprof(rundir)
        kind = re.match(r'[a-z]+\d*', s['nodelist']).group(0)
        main, steps = p['main'][1], int(p['Propagate'][0])
        cpuh = s['cpu'] / 3600
        if timer:
            count, avg = p[timer]
            herm = [f'{avg:.0f} ({int(count)} x {avg / count:.1f})', f'{100 * avg / main:.1f} %',
                    f'{cpuh * avg / main:.1f}']
        else:
            herm = ['-', '-', '-']
        rows.append([label, f'{s["nodes"]} {kind}', f'{s["threads"]}', f'{s["wall"] / 3600:.2f}', f'{steps}',
                     f'{cpuh:.1f}'] + herm)
    caption = ('Cost of the reconnection runs: CPU-h = walltime x allocated hardware threads (all threads used); Hermite '
               'CPU-h = CPU-h x Hermite share of the main timer (phiprof). The runs used different nodes, so walltimes '
               'and CPU-hours are not one to one between them.')
    return header, rows, caption


def as_text(header, rows, caption):
    w = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    line = lambda r: '  '.join(str(x).ljust(n) for x, n in zip(r, w))
    return '\n'.join([caption, line(header), '  '.join('-' * n for n in w)] + [line(r) for r in rows])


def as_latex(header, rows, caption):
    esc = lambda s: str(s).replace('%', r'\%').replace('_', r'\_')
    return '\n'.join([r'\begin{table}', r'\centering', r'\caption{' + esc(caption) + '}',
                      r'\begin{tabular}{l' + 'r' * (len(header) - 1) + '}', r'\toprule',
                      ' & '.join(esc(h) for h in header) + r' \\', r'\midrule']
                     + [' & '.join(esc(x) for x in r) + r' \\' for r in rows]
                     + [r'\bottomrule', r'\end{tabular}', r'\end{table}', ''])


def main():
    tables = [compression_table(), performance_table()]
    os.makedirs(PLOTDIR, exist_ok=True)
    out = os.path.join(PLOTDIR, 'rec_tables.tex')
    with open(out, 'w') as fh:
        fh.write('% written by publication/rec_tables.py; needs \\usepackage{booktabs}\n')
        fh.write('\n'.join(as_latex(*tb) for tb in tables))
    for tb in tables:
        print('\n' + as_text(*tb))
    print(f'\nsaved -> {out}')


if __name__ == '__main__':
    main()
