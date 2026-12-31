"""Precompute & cache strictly leak-free Dual Inner-OOF Priors (GraphBayes++ R5 + HypergraphKRR P100)
across all 6 folds (f0..f4 + full) and 6 Exact-F1 Dedup-EM weight modes (~2.5 min total!).
Also prints the 28-Treatment-Method SDTKG-EM herb shift & sanity-checks the inner-OOF prior quality.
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

from kdhr_lab.cv_utils import load_competition_data, make_block_kfold_splits, per_user_f1_at_5, scores_to_top5
from kdhr_lab.tcm_kg import EFFICACIES
from presrecst_lab.sdtkg_and_priors import compute_sdtkg_treatment_em_herb_shift, get_or_build_dual_priors


def _worker(args):
    fold_idx, wmode = args
    data = load_competition_data()
    if fold_idx == -1:
        tr_ids, va_ids, tag = data['train_ids'], None, 'full'
    else:
        tr_ids, va_ids = make_block_kfold_splits(data['train_ids'], 5)[fold_idx]
        tag = f'f{fold_idx}'
    p = get_or_build_dual_priors(data, tr_ids, wmode, fold_tag=tag, va_ids=va_ids, test_ids=data['test_ids'], n_inner=4, use_krr=True)
    return fold_idx, va_ids, p['gb_va'], p['krr_va']


def main():
    data = load_competition_data()
    # 1. Inspect 28-Treatment-Method SDTKG-EM shift (zero test labels!)
    tm_delta, pi_tr, pi_em = compute_sdtkg_treatment_em_herb_shift(data, damp=0.10)
    print('=== 28-Treatment-Method SDTKG-EM Shift (PresRecST 治法先验漂移, zero test labels!) ===', flush=True)
    ratios = sorted([(EFFICACIES[k], pi_tr[k]*100, pi_em[k]*100, pi_em[k]/max(pi_tr[k],1e-6)) for k in range(len(EFFICACIES))], key=lambda x: -x[3])
    print('  TOP 10 UP  :', ', '.join(f'{n}({r:.2f}x)' for n, _, _, r in ratios[:10]))
    print('  TOP 10 DOWN:', ', '.join(f'{n}({r:.2f}x)' for n, _, _, r in ratios[-10:]))
    herbs = data['herbs']
    print('  Herb delta UP  :', ', '.join(f'{herbs[h]}({tm_delta[h]:+.2f})' for h in np.argsort(-tm_delta)[:12]))
    print('  Herb delta DOWN:', ', '.join(f'{herbs[h]}({tm_delta[h]:+.2f})' for h in np.argsort(tm_delta)[:12]))

    # 2. Precompute dual priors in parallel (6 workers = 5 CV folds + 1 full refit)
    wmodes = ['dedup_f1_sh075', 'dedup_f1_em050', 'dedup_f1_em065', 'dedup_f1_jem065', 'dedup_f1_em080', 'dedup_f1_em095']
    if len(sys.argv) > 1:
        wmodes = sys.argv[1:]
    tr_ids, labs = data['train_ids'], data['labels']
    uid2pos = {u: i for i, u in enumerate(tr_ids)}
    H = data['num_herbs']

    print(f'\nPrecomputing cached Dual Inner-OOF Priors for {len(wmodes)} weight modes...', flush=True)
    for wm in wmodes:
        t0 = time.time()
        tasks = [(f, wm) for f in [0, 1, 2, 3, 4, -1]]
        oof_g = np.zeros((len(tr_ids), H), dtype=np.float32)
        oof_k = np.zeros((len(tr_ids), H), dtype=np.float32)
        with ProcessPoolExecutor(max_workers=6) as ex:
            for fi, va_ids, gv, kv in ex.map(_worker, tasks):
                if fi != -1:
                    pos = [uid2pos[u] for u in va_ids]
                    oof_g[pos] = gv; oof_k[pos] = kv
        fg = per_user_f1_at_5(scores_to_top5(oof_g, tr_ids), labs, tr_ids).mean()
        fk = per_user_f1_at_5(scores_to_top5(oof_k, tr_ids), labs, tr_ids).mean()
        fb = per_user_f1_at_5(scores_to_top5(0.55 * oof_g + 0.45 * oof_k, tr_ids), labs, tr_ids).mean()
        print(f'  [{time.time()-t0:5.1f}s] {wm:18s} | GB_All={fg:.5f} | KRR_All={fk:.5f} | 0.55GB+0.45KRR_All={fb:.5f}', flush=True)


if __name__ == '__main__':
    main()
