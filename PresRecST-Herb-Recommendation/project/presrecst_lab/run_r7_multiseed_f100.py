"""Multi-Seed Full-100% Refit Runner for Top Round-7 PresRecST-v3 Models (6 parallel seeds per wave!).
Zero CV leakage: uses exact same fixed epochs (`_full_ep`) and hyperparameters as 5-fold CV,
fitting 6 independent random seeds on 100% of train_ids (including 100% of Fold-4 and rare modern symptoms)
and saving the averaged raw logits/scores to `presrecst_lab/cache_test_full100_ms/{name}.npy`.

Usage:
  python -u presrecst_lab/run_r7_multiseed_f100.py [--seeds=6] [model_name ...]
"""
import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['NUMEXPR_NUM_THREADS'] = '2'
os.environ['LOKY_MAX_CPU_COUNT'] = '8'
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys, time
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kdhr_lab.cv_utils import load_competition_data
from presrecst_lab.presrecst_models import PresRecSTPlusConfig, train_presrecst_plus_fold
from presrecst_lab.run_r7_v3 import ALL_SPECS


def _worker_f100(args):
    cfg_dict, seed, threads = args
    data = load_competition_data()
    tr_ids, ts_ids = data['train_ids'], data['test_ids']
    fixed_ep = int(cfg_dict.get('_full_ep', 22))
    clean = {k: v for k, v in cfg_dict.items() if not k.startswith('_')}
    cfg = PresRecSTPlusConfig(**clean)
    out = train_presrecst_plus_fold(
        data, tr_ids, None, cfg, fold_tag='full', test_ids=ts_ids,
        seed=seed, threads=threads, fixed_epoch=fixed_ep,
    )
    return out['ts_scores'].astype(np.float64)


DEFAULT_TARGETS = [
    'V3_Pure_HyperDCN_SH80_JEM065',
    'V3_Pure_HyperDCN_SH80_JEM065_W224',
    'V3_Pure_HyperDCN_SH80_EM095_W224',
    'V3_Pure_HyperDCN_SH80_EM110',
    'V3_Pure_HyperDCN_SH80_EM000',
    'V3_Pure_MLP_SH80_JEM065',
    'V3_Pure_CrossAttnDCN_SH80_JEM065',
    'V3_Pure_CrossAttn_SH80_EM110',
    'V3_Dual_HyperDCN_SH80_EM080',
    'V3_Dual_CrossAttn_SH80_EM080',
    'V3_Dual_CrossAttn_SH80_EM065',
    'V3_Dual_MLP_SH80_EM065',
    'V3_Dual_HyperDCN_SH80_EM000',
    'V3_Dual_MLP_SH80_EM000',
]


def main():
    n_seeds = 6
    targets = []
    for a in sys.argv[1:]:
        if a.startswith('--seeds='):
            n_seeds = int(a.split('=', 1)[1])
        else:
            targets.append(a)
    if not targets:
        targets = DEFAULT_TARGETS

    spec_map = {nm: (fam, cfg) for nm, fam, cfg in ALL_SPECS}
    out_dir = Path(__file__).resolve().parent / 'cache_test_full100_ms'
    out_dir.mkdir(parents=True, exist_ok=True)
    orig_f100_dir = Path(__file__).resolve().parent / 'cache_test_full100'

    print(f'Running {n_seeds}-seed Full-100% refit for {len(targets)} models (6-worker wave)...', flush=True)
    for m_i, nm in enumerate(targets):
        if nm not in spec_map:
            print(f'[SKIP] Unknown model: {nm}', flush=True)
            continue
        fam, cfg = spec_map[nm]
        if fam != 'presrecst':
            print(f'[SKIP] Non-neural model: {nm}', flush=True)
            continue
        out_p = out_dir / f'{nm}.npy'
        if out_p.exists():
            print(f'[CACHED] {nm}', flush=True)
            continue
        t0 = time.time()
        # Use fresh disjoint seeds from run_r7_v3 (32026 + ...) so we can also average with original Full-100% seed!
        tasks = [(cfg, 51000 + 131 * m_i + 37 * s, 2) for s in range(n_seeds)]
        acc = None
        cnt = 0
        with ProcessPoolExecutor(max_workers=min(6, n_seeds)) as ex:
            for sc in ex.map(_worker_f100, tasks):
                acc = sc if acc is None else (acc + sc)
                cnt += 1
        orig_p = orig_f100_dir / f'{nm}.npy'
        if orig_p.exists():
            acc = acc + np.load(orig_p).astype(np.float64)
            cnt += 1
        np.save(out_p, (acc / cnt).astype(np.float32))
        print(f'[{time.time()-t0:5.1f}s] {nm:36s} | saved {cnt}-seed Full-100% average -> {out_p.name}', flush=True)


if __name__ == '__main__':
    main()
