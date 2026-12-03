# 离线实验工具与本地产物

这些脚本用于既有实验的准备、复核、报告和交付，不改变生产检测器默认配置。
实验结论须结合对应运行目录的输入清单、参数、评价协议和原始记录解读。

| 工具组 | 入口与说明 |
| --- | --- |
| 算法诊断 | `scripts/run_algorithm_diagnosis.py` 及 `diagnosis_*.py`；见 [算法诊断说明](algorithm_diagnosis.md) |
| 行人模型恢复与验收 | `scripts/run_pedestrian_model_validation.py`、`validate_pedestrian_*.py` 及相关报告、核查脚本；见 [模型验收说明](pedestrian_model_validation.md) |
| 人脸专项复核 | `scripts/validation_face_*.py`：资源、标注、端到端运行及分析报告 |
| INRIA 复核 | `scripts/validation_inria_*.py`：冻结数据、全图评估和报告 |
| 行人专项诊断 | `scripts/validation_ped_diag_*.py`：窗口、阶段、视频、图表及输出审计 |
| 性能与归档 | `scripts/validation_resources.py`、`validation_performance.py`、`validation_finalize.py` |
| 审阅包生成 | `scripts/validation_review_package.py`：汇总已有证据并生成审阅包 |

## 复现边界

部分脚本绑定了历史运行目录、冻结清单或 Windows 资源采样接口，不能视为通用的一键实验入口。
从仓库根目录运行；支持命令行参数的脚本可先查看 `--help`，无参数脚本应先阅读其路径配置。
仅获取 Git 仓库不足以复现实验：还需要相应原始数据、模型、历史运行输入及绘图运行库。
绘图依赖和历史环境记录保留在本地产物中，本次整理没有新增生产依赖或重新运行检测实验。

## 本地产物保留策略

- `data/raw/`、`data/samples/`、`data/processed/`：数据、模型及实验原始证据，保留并忽略。
- 根目录 `processed.zip`、`processed/`：收到的原始交付资源，保留并忽略。
- 根目录 `review_package.zip` 及 `.sha256`：保留并忽略；内容一致的根目录解压副本已清理。
- `.tmp/independent_review_audit.py` 和三张 `independent_review_*.jpg`：暂存的独立审阅代码与材料，保留并忽略，尚未纳入正式工具。
- Python、pytest、Ruff 缓存及已核实的重复测试数据可清理；测试后可能重新生成缓存。

报告中引用的本地实验目录不会随 Git 提交。其详细报告、预测和视频仍是本地证据，不能把本说明作为这些结果的替代。

## 本次整理验证

2026-12-03，在当前项目虚拟环境中将 `TEMP`、`TMP` 指向仓库 `.tmp` 后执行：

```powershell
.venv/Scripts/python.exe -m pytest -q --basetemp=.tmp/pytest-repo-cleanup-verified
```

结果为 121 passed。首次未调整系统临时目录的运行有 2 项因临时目录权限失败，随后使用上述环境设置通过。
本次验证覆盖代码测试，没有重新执行完整数据集实验或性能基准。
