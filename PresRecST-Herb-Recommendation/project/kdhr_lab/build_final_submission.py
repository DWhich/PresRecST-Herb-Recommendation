"""Step 6: Reproducible Final Super-Ensemble Pipeline (5-Fold Block Bagging + 100% Full-Train Multi-Seed Refit)
Generates and strictly validates result/submission.csv.
"""
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data import id_list, read_csv, write_submission
from kdhr_lab.cv_utils import (
    compute_test_importance_weights,
    evaluate_score_matrix,
    format_report,
    load_competition_data,
    make_block_kfold_splits,
    scores_to_top5,
)
from kdhr_lab.ensemble_optimizer import calibrate_scores
from kdhr_lab.hypergraph_krr import HypergraphKRRModel
from kdhr_lab.kdhr_apex import KDHRAplexConfig, train_kdhr_apex_fold
from kdhr_lab.kdhr_hyper_dcn import HyperDCNConfig, train_hyper_dcn_fold
from kdhr_lab.kdhr_max import KDHRMaxConfig, run_kdhr_max_cv, train_kdhr_max_fold
from kdhr_lab.kdhr_ultimate import (
    DEFAULT_GB_KWARGS,
    KDHRUltimateConfig,
    build_inner_oof_gb_priors,
    train_kdhr_ultimate_fold,
)
from kdhr_lab.spectral_graph_models import GraphDeconvRidgePP
from kdhr_lab.tune_graph_bayes import GraphBayesPP


# Final Super-Ensemble configuration verified on strictly leak-free Nested Block 5-Fold CV
MODEL_SPECS = {
    'U3_KDHR_Ult_HyperDCN_F1BCE':   ('norm_sigmoid', 1.0),
    'U4_KDHR_Ult_HyperDCN_F1ASL':   ('softmax',      1.0),
    'U1_KDHR_Ult_GNN_F1BCE':        ('norm_sigmoid', 1.0),
    'A1_KDHR_Apex_CosF1BCE':        ('norm_sigmoid', 1.0),
    'A2_KDHR_Apex_CosF1CE':         ('softmax',      1.0),
    'M8_Full_KDHRMax_CosF1CE':      ('softmax',      1.0),
    'U5_Standalone_HyperDCN_F1BCE': ('norm_sigmoid', 1.0),
    'U0_GraphBayesPP_Tuned':        ('norm_sigmoid', 1.0),
    'K6_HyperKRR_L2_2.5_H0.65':     ('norm_pos',     1.0),
    'K7_HyperKRR_L2_2.5_P1.0':      ('norm_pos',     1.0),
    'S4_GraphRidgePP_NoGFCF':       ('norm_pos',     1.0),
}

W_1SYM = {
    'A1_KDHR_Apex_CosF1BCE':        0.24,
    'M8_Full_KDHRMax_CosF1CE':      0.14,
    'U3_KDHR_Ult_HyperDCN_F1BCE':   0.14,
    'U1_KDHR_Ult_GNN_F1BCE':        0.13,
    'U5_Standalone_HyperDCN_F1BCE': 0.10,
    'U0_GraphBayesPP_Tuned':        0.09,
    'U4_KDHR_Ult_HyperDCN_F1ASL':   0.07,
    'A2_KDHR_Apex_CosF1CE':         0.04,
    'S4_GraphRidgePP_NoGFCF':       0.03,
    'K6_HyperKRR_L2_2.5_H0.65':     0.02,
}

W_MSYM = {
    'U3_KDHR_Ult_HyperDCN_F1BCE':   0.20,
    'U4_KDHR_Ult_HyperDCN_F1ASL':   0.20,
    'U0_GraphBayesPP_Tuned':        0.20,
    'K6_HyperKRR_L2_2.5_H0.65':     0.12,
    'K7_HyperKRR_L2_2.5_P1.0':      0.05,
    'A1_KDHR_Apex_CosF1BCE':        0.07,
    'M8_Full_KDHRMax_CosF1CE':      0.06,
    'U1_KDHR_Ult_GNN_F1BCE':        0.05,
    'S4_GraphRidgePP_NoGFCF':       0.03,
    'U5_Standalone_HyperDCN_F1BCE': 0.02,
}


def blend_super_ensemble(score_dict, user_ids, features):
    lens = np.array([len(features[u]) for u in user_ids], dtype=np.int64)
    is_1 = (lens == 1)[:, None]
    p085, lp = {}, {}
    for k, (mode, temp) in MODEL_SPECS.items():
        arr = score_dict[k]
        p085[k] = calibrate_scores(arr, mode=mode, temp=temp, power=0.85)
        p1 = calibrate_scores(arr, mode=mode, temp=temp, power=1.0)
        lp[k] = np.log(np.clip(p1, 1e-7, 1.0)).astype(np.float32)

    s1_pow = sum(w * p085[k] for k, w in W_1SYM.items())
    sm_pow = sum(w * p085[k] for k, w in W_MSYM.items())
    b_pow = np.where(is_1, s1_pow, sm_pow)

    s1_log = sum(w * lp[k] for k, w in W_1SYM.items())
    sm_log = sum(w * lp[k] for k, w in W_MSYM.items())
    b_log = np.where(is_1, s1_log, sm_log)
    b_log_p = calibrate_scores(b_log, mode='softmax', temp=1.0, power=0.85)

    # 75% power-probability arithmetic mean + 25% calibrated geometric log-prob mean
    return (0.75 * b_pow + 0.25 * b_log_p).astype(np.float32)


def validate_submission_file(path, data):
    rows = read_csv(path, ['user_id', 'item_ids'])
    test_ids = data['test_ids']
    if len(rows) != len(test_ids):
        raise ValueError(f'Row count mismatch: got {len(rows)}, expected {len(test_ids)}')
    seen_u = []
    herb_cnt = Counter()
    for row in rows:
        uid = int(row['user_id'])
        seen_u.append(uid)
        items = id_list(row['item_ids'], data['num_herbs'])
        if len(items) != 5 or len(set(items)) != 5:
            raise ValueError(f'Invalid Top-5 recommendation for user {uid}: {items}')
        herb_cnt.update(items)
    if seen_u != test_ids:
        raise ValueError('Submission user_ids do not exactly match sorted test.csv user_ids')
    return herb_cnt


def main():
    t0 = time.time()
    data = load_competition_data()
    splits = make_block_kfold_splits(data['train_ids'], 5)
    tw = compute_test_importance_weights(data)
    all_tr = data['train_ids']
    test_ids = data['test_ids']

    cd_oof = ROOT / 'kdhr_lab' / 'cache_block'
    cd_ts_5f = ROOT / 'kdhr_lab' / 'cache_test_block'
    cd_ts_full = ROOT / 'kdhr_lab' / 'cache_test_full100'
    cd_ts_5f.mkdir(parents=True, exist_ok=True)
    cd_ts_full.mkdir(parents=True, exist_ok=True)

    # 1. Ensure M8_Full_KDHRMax_CosF1CE has its 5-Fold Block Test predictions cached
    m8_cfg = KDHRMaxConfig(
        dim=160, use_full_graph=True, use_gnn_path=True, use_bge_skip=True,
        use_cross_modal_kg=True, use_sym_spec=True, use_pair_emb=True, min_pair_cnt=3, use_exact_emb=False,
        use_hh_refine=True, use_ease_refine=False, use_cosine_gnn=True,
        loss_type='f1_ce', cl_weight=0.015,
        lr_full=1.6e-2, lr_gnn=6e-3, wd_full=2.5e-2, wd_bge=3.5e-2, wd_pair=6.0e-2, wd_gnn=1e-3,
        epochs=24, batch_size=384, eval_every=4,
    )
    if not (cd_ts_5f / 'M8_Full_KDHRMax_CosF1CE.npy').exists():
        print('=== Step 1: Generating 5-Fold Block Test predictions for M8_Full_KDHRMax_CosF1CE ===', flush=True)
        res_m8 = run_kdhr_max_cv(
            'M8_Full_KDHRMax_CosF1CE', data, splits, m8_cfg,
            sample_weights=tw, predict_test=True, seed=2026,
        )
        np.save(cd_oof / 'M8_Full_KDHRMax_CosF1CE.npy', res_m8['oof'])
        np.save(cd_ts_5f / 'M8_Full_KDHRMax_CosF1CE.npy', res_m8['test'])

    # 2. Verify exact OOF score of the locked-in Super-Ensemble
    print('\n=== Step 2: Final Verified Block 5-Fold OOF Evaluation ===', flush=True)
    oof_dict = {k: np.load(cd_oof / f'{k}.npy') for k in MODEL_SPECS}
    ens_oof = blend_super_ensemble(oof_dict, all_tr, data['features'])
    uid2idx = {u: i for i, u in enumerate(all_tr)}
    rep = evaluate_score_matrix(ens_oof, all_tr, data['labels'], sample_weights=tw)
    st = {'single_sym': [], 'multi_sym': [], 'seen_set': [], 'unseen_combo': [], 'cold_sym': []}
    for tr_ids, va_ids in splits:
        sr = evaluate_score_matrix(ens_oof[[uid2idx[u] for u in va_ids]], va_ids, data['labels'], data['features'], tr_ids)
        for k in st:
            if sr.get(f'{k}_n', 0) > 0:
                st[k].append((sr[f'{k}_f1'], sr[f'{k}_n']))
    for k, items in st.items():
        if items:
            tn = sum(n for _, n in items)
            rep[f'{k}_f1'] = sum(f * n for f, n in items) / tn
            rep[f'{k}_n'] = tn
    print(format_report('FINAL SuperEnsemble OOF', rep), flush=True)

    # 3. 100% Full-Data Refit (all 27,012 prescriptions) for maximum coverage of rare/modern test symptoms!
    print('\n=== Step 3: Training 100% Full-Data Multi-Seed Refit Models (all 27,012 prescriptions) ===', flush=True)

    # 3a. Closed-form models on 100% data
    t1 = time.time()
    print('  [Closed-Form 100%] Fitting GraphBayes++, HyperKRR(H0.65 & P1.0), GraphRidgePP...', flush=True)
    full_priors = build_inner_oof_gb_priors(data, all_tr, va_ids=None, test_ids=test_ids, gb_kwargs=DEFAULT_GB_KWARGS, n_inner=5)
    np.save(cd_ts_full / 'U0_GraphBayesPP_Tuned.npy', full_priors[2])
    np.save(cd_ts_full / 'K6_HyperKRR_L2_2.5_H0.65.npy', HypergraphKRRModel(l2_reg=2.5, target_power=0.65).fit(data, all_tr).predict(data, test_ids))
    np.save(cd_ts_full / 'K7_HyperKRR_L2_2.5_P1.0.npy', HypergraphKRRModel(l2_reg=2.5, target_power=1.0).fit(data, all_tr).predict(data, test_ids))
    np.save(cd_ts_full / 'S4_GraphRidgePP_NoGFCF.npy', GraphDeconvRidgePP(gfcf_alpha=0.0).fit(data, all_tr).predict(data, test_ids))
    print(f'  [Closed-Form 100%] Done in {time.time()-t1:.1f}s', flush=True)

    # 3b. Neural KDHR models on 100% data (2 deterministic seeds each, fixed median optimal epoch from Block 5-Fold!)
    seeds = [2026, 2027]

    neural_full_jobs = [
        (
            'U3_KDHR_Ult_HyperDCN_F1BCE',
            lambda s: train_kdhr_ultimate_fold(
                data, all_tr, None,
                KDHRUltimateConfig(
                    backbone='hyper_dcn', dim=144, n_cross_layers=2, use_full_resid=True,
                    use_bge_fm=True, use_pair_emb=True, use_exact_emb=True, use_hh_refine=True,
                    loss_type='f1_bce', cl_weight=0.01,
                    lr_full=1.0e-2, lr_deep=4.0e-3, wd_full=3.5e-2, wd_bge=4.5e-2, wd_pair=7.0e-2, wd_exact=8.0e-2,
                    epochs=28, batch_size=384,
                ),
                precomputed_priors=full_priors, test_ids=test_ids, seed=s, threads=8, fixed_epoch=18,
            )['ts_scores'],
        ),
        (
            'U4_KDHR_Ult_HyperDCN_F1ASL',
            lambda s: train_kdhr_ultimate_fold(
                data, all_tr, None,
                KDHRUltimateConfig(
                    backbone='hyper_dcn', dim=144, n_cross_layers=2, use_full_resid=True,
                    use_bge_fm=True, use_pair_emb=True, use_exact_emb=True, use_hh_refine=True,
                    loss_type='f1_asl_hybrid', bce_weight=0.40, asl_gamma_neg=2.0, cl_weight=0.01,
                    lr_full=1.0e-2, lr_deep=4.0e-3, wd_full=3.5e-2, wd_bge=4.5e-2, wd_pair=7.0e-2, wd_exact=8.0e-2,
                    epochs=28, batch_size=384,
                ),
                precomputed_priors=full_priors, test_ids=test_ids, seed=s, threads=8, fixed_epoch=6,
            )['ts_scores'],
        ),
        (
            'U1_KDHR_Ult_GNN_F1BCE',
            lambda s: train_kdhr_ultimate_fold(
                data, all_tr, None,
                KDHRUltimateConfig(
                    backbone='gnn', dim=144, use_cosine_gnn=False, use_full_resid=True,
                    use_bge_fm=True, use_pair_emb=True, use_exact_emb=True, use_hh_refine=True,
                    loss_type='f1_bce', cl_weight=0.015,
                    lr_full=1.0e-2, lr_deep=4.5e-3, wd_full=3.5e-2, wd_bge=4.5e-2, wd_pair=7.0e-2, wd_exact=8.0e-2,
                    epochs=28, batch_size=384,
                ),
                precomputed_priors=full_priors, test_ids=test_ids, seed=s, threads=8, fixed_epoch=20,
            )['ts_scores'],
        ),
        (
            'A1_KDHR_Apex_CosF1BCE',
            lambda s: train_kdhr_apex_fold(
                data, all_tr, None,
                KDHRAplexConfig(
                    dim=160, use_cosine_gnn=True, use_decorr=True, use_degree_gate=True,
                    use_hypergraph=True, use_bge_fm=True, use_cross_modal_kg=True,
                    use_pair_emb=True, use_exact_emb=True, use_hh_refine=True,
                    loss_type='f1_bce', cl_weight=0.015,
                    lr_full=1.6e-2, lr_gnn=6e-3, wd_full=2.5e-2, wd_bge=3.5e-2, wd_pair=6.0e-2, wd_exact=7.0e-2,
                    epochs=28, batch_size=384,
                ),
                test_ids=test_ids, seed=s, threads=8, fixed_epoch=18,
            )['ts_scores'],
        ),
        (
            'A2_KDHR_Apex_CosF1CE',
            lambda s: train_kdhr_apex_fold(
                data, all_tr, None,
                KDHRAplexConfig(
                    dim=160, use_cosine_gnn=True, use_decorr=True, use_degree_gate=True,
                    use_hypergraph=True, use_bge_fm=True, use_cross_modal_kg=True,
                    use_pair_emb=True, use_exact_emb=True, use_hh_refine=True,
                    loss_type='f1_ce', cl_weight=0.015,
                    lr_full=1.6e-2, lr_gnn=6e-3, wd_full=2.5e-2, wd_bge=3.5e-2, wd_pair=6.0e-2, wd_exact=7.0e-2,
                    epochs=24, batch_size=384,
                ),
                test_ids=test_ids, seed=s, threads=8, fixed_epoch=18,
            )['ts_scores'],
        ),
        (
            'M8_Full_KDHRMax_CosF1CE',
            lambda s: train_kdhr_max_fold(
                data, all_tr, None, m8_cfg, test_ids=test_ids, seed=s, threads=8, fixed_epoch=18,
            )['ts_scores'],
        ),
        (
            'U5_Standalone_HyperDCN_F1BCE',
            lambda s: train_hyper_dcn_fold(
                data, all_tr, None,
                HyperDCNConfig(
                    dim=144, n_cross_layers=2, use_degree_gate=True, use_hypergraph=True, use_dcn=True,
                    use_bge_fm=True, use_pair_emb=True, use_exact_emb=True, use_hh_refine=True,
                    loss_type='f1_bce', lr_full=1.8e-2, lr_deep=4.5e-3,
                    wd_full=2.0e-2, wd_bge=3.0e-2, wd_pair=5.5e-2, wd_exact=6.5e-2,
                    epochs=32, batch_size=384,
                ),
                test_ids=test_ids, seed=s, threads=8, fixed_epoch=20,
            )['ts_scores'],
        ),
    ]

    for name, fn in neural_full_jobs:
        tm = time.time()
        preds = [fn(s) for s in seeds]
        np.save(cd_ts_full / f'{name}.npy', np.mean(preds, axis=0))
        print(f'  [Full 100% 2-seed] {name:30s} done in {time.time()-tm:.1f}s', flush=True)

    # 4. Blend 50% (5-Fold Block Bagged Test) + 50% (100% Full-Data Multi-Seed Refit Test)
    print('\n=== Step 4: Combining 5-Fold Bagged + 100% Full-Data Super-Ensemble & Generating Submission ===', flush=True)
    ts_5f_dict = {k: np.load(cd_ts_5f / f'{k}.npy') for k in MODEL_SPECS}
    ts_full_dict = {k: np.load(cd_ts_full / f'{k}.npy') for k in MODEL_SPECS}

    ens_ts_5f = blend_super_ensemble(ts_5f_dict, test_ids, data['features'])
    ens_ts_full = blend_super_ensemble(ts_full_dict, test_ids, data['features'])
    ens_ts_final = 0.50 * ens_ts_5f + 0.50 * ens_ts_full

    # Agreement check between 5-Fold Bagged and 100% Full-Data Top-5 predictions
    p_5f = scores_to_top5(ens_ts_5f, test_ids)
    p_full = scores_to_top5(ens_ts_full, test_ids)
    p_final = scores_to_top5(ens_ts_final, test_ids)
    overlap_5f_full = np.mean([len(set(p_5f[u]) & set(p_full[u])) / 5.0 for u in test_ids])
    print(f'  Top-5 overlap between 5-Fold Bagged & 100% Full-Refit: {overlap_5f_full:.4f}', flush=True)

    # Write final submission to result/submission.csv
    result_dir = ROOT / 'result'
    result_dir.mkdir(parents=True, exist_ok=True)
    sub_path = result_dir / 'submission.csv'
    write_submission(sub_path, p_final)

    # 5. Strict validation & clinical sanity audit
    herb_cnt = validate_submission_file(sub_path, data)
    print(f'\n=== Step 5: Submission Audit PASSED -> {sub_path} ===', flush=True)
    print(f'  Total test users: {len(test_ids)} | Distinct herbs recommended: {len(herb_cnt)} / {data["num_herbs"]}', flush=True)
    print('  Top 12 most recommended herbs:', [(data['herbs'][h], c) for h, c in herb_cnt.most_common(12)], flush=True)

    # Clinical sanity check on key modern & unseen cold-start test symptoms
    print('\n=== Clinical Sanity Check on Unseen Cold-Start & Modern Shifted Test Symptoms ===', flush=True)
    sym_names = data['symptoms']
    herb_names = data['herbs']
    tr_syms = set(s for u in all_tr for s in data['features'][u])
    shown = set()
    for u in test_ids:
        ss = data['features'][u]
        if len(ss) == 1 and ss[0] not in tr_syms and ss[0] not in shown:
            shown.add(ss[0])
            recs = [herb_names[h] for h in p_final[u]]
            print(f'  [COLD UNSEEN] sym={ss[0]:3d} ({sym_names[ss[0]]:6s}) -> {recs}', flush=True)
    for target_sym in [96, 169, 22, 100, 111, 208, 160, 145]:
        for u in test_ids:
            if data['features'][u] == [target_sym]:
                recs = [herb_names[h] for h in p_final[u]]
                print(f'  [MODERN TEST] sym={target_sym:3d} ({sym_names[target_sym]:6s}) -> {recs}', flush=True)
                break

    # Save reproducible summary JSON
    summary = {
        'oof_metrics_block_5fold': rep,
        'weights_1sym': W_1SYM,
        'weights_msym': W_MSYM,
        'top5_overlap_5fold_vs_full100': float(overlap_5f_full),
        'distinct_herbs_predicted': len(herb_cnt),
        'submission_path': str(sub_path),
    }
    (result_dir / 'kdhr_ensemble_summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    print(f'\nTotal Step 6 elapsed: {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
