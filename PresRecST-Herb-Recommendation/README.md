# 基于 PresRecST 的中药处方推荐

课程项目源码。给定症状集合，从 805 个候选药物中选出 5 味药。最终平台 F1@5 为 0.197222，本地五折验证 F1@5 为 0.234596。

## 实现与实验

- [方法与代码对应](docs/代码与汇报对应.md)
- [模型实现](project/presrecst_lab/presrecst_models.py) 与 [辅助目标](project/presrecst_lab/sdtkg_and_priors.py)
- [预测入口](project/r9/build_b.py) 与 [融合逻辑](project/r9/engine.py)
- [对照与消融脚本](report_eval.py) 和 [汇总得分](report_scores.csv)

## 复现条件

本仓库只提供源码与汇总指标。竞赛数据、逐条预测、模型缓存及校验所需的参考文件未随仓库发布。单独克隆仓库无法生成完整提交。请通过课程指定的私有渠道获取配套材料。

使用 Python 3.12。在授权的离线复现包中解压出 PresRecST_R9B 目录，将仓库内容复制到该目录下，保留原有数据及缓存。复核对照实验还需要将报告补充包中的 report_controls.npz 放在 report_eval.py 旁。

```powershell
python -m pip install -r requirements.txt
python -B -X utf8 verify.py
python -B -X utf8 -u run_final.py --run runs/demo
python -B -X utf8 -u audit_folds.py --work runs/demo/work --out runs/demo/analysis
python -B -X utf8 -u report_eval.py
```

运行时使用新的输出目录。以上命令从模型分数缓存重建最终预测，不重新训练分支模型。需要阅读或运行 PyTorch 训练模块时可参照 requirements-full.txt。

基础研究来源为 Dong 等的 [PresRecST](https://doi.org/10.1093/jamia/ocae066)。源码保留原工程的模块名和依赖结构。请遵守课程及原项目的共享要求。
