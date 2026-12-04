# d15f405 独立审查收尾（2026-12-05）

本轮仅处理特征数量说明、评价来源角色隔离、底层训练尺寸契约。没有重新训练候选模型，没有调整数学算法、参数、性能实现或默认检测器。回归测试中的小型合成训练按测试要求执行，不属于候选重训。

## 特征数量核实

当前候选为 `data/processed/python_haar/20261204_validation_prototype_01/model.json`，大小2,814,194字节，SHA256 `45ca361aa062acc1cf22ff0a460726ae78224a561d82c48548a013b7b27fa210`，本轮未改变。

- 模型实际保存2056个特征。
- `TRAINING.json` 的 `feature_count` 为2056，且与模型内嵌training元数据完全相等。
- 配置为window_size=24、feature_step=3、max_features=4096；4096是上限，当前网格只产生2056个候选。
- 当前生成器生成的2056个特征与模型的全部特征逐项相等，不只是数量相等。
- `executed_source` 中features.py与本轮修改前源码逐字节一致，SHA256为 `f54b6f05176254051546449bed06db8f61da42e2e5e9adcfc01bea71edaf1e4f`。

修正 `python_haar_prototype_checkpoint_20261204.md` 和 `python_haar.md` 的当前候选描述，区分实际数量与预算上限。旧实验采用其他网格配置的4096描述未批量替换。没有更改模型、TRAINING或历史归档。

## 来源角色隔离

`evaluate_manifest()` 原先把 `training.sources` 全部当作训练来源。但当前候选的来源清单也记录100张 `development_evaluation` 图片，仅用于开发评价。

现在只有显式角色 `development_evaluation` 从禁止重合哈希集合中排除。拟合正负样本、validation正负样本、full_image_calibration、background_validation、mining_background仍禁止作为评价输入；旧positive/negative、缺失角色及未知角色继续保守禁止。如果同一哈希同时出现在开发评价和训练/校准角色中，仍然禁止。允许开发复测不意味着这些图片被认定为新的独立测试集。

## train_stage 尺寸契约

在启动计算或多进程之前，检查训练正/负及传入的验证正/负样本均非空，并要求每张图的宽高都等于配置的window_size。不隐式缩放直接调用者的输入，避免训练特征按首张训练图宽度归一化、验证特征按配置窗口归一化造成不一致。没有修改积分图、特征或AdaBoost公式。

## 历史源码差异（单独记录）

核对归档全部文件的SHA256，均符合 `TRAIN_SOURCE_SNAPSHOT.json`。对比审查基线d15f405：

- 所有归档Haar核心模块AST相同；training.py只有长行换行格式差异，features.py逐字节相同。
- `scripts/run_haar_prototype.py` 有超出格式化的实质性工具差异：当前脚本增加源码副本写入、评价mean_best_iou汇总、适配器框/分数核对、实际视频及缺失模型检查、独立verify/HNM重放入口。
- 该脚本的 `prepare()`、`train()` AST与归档一致；上述工具变化不是训练数学/特征生成的改变，不能解释2056与4096的表述差异。

没有为消除差异而回写历史源码或重新训练。机器可读核查结果保存在 `data/processed/python_haar/20261205_review_closeout/FEATURE_AND_SOURCE_AUDIT.json`。

## 验证

新增 `tests/unit/test_haar_review_closeout.py` 共23项：来源角色允许/禁止、同哈希多角色优先禁止、缺失/未知角色保守禁止，以及四组训练/验证数据在顺序/多进程模式下的尺寸检查。测试确认错误尺寸在矩阵计算和进程启动前被拒绝。

- 针对性测试：`test_haar_review_closeout.py`、`test_haar_validation.py`、`test_python_haar.py`、`test_haar_parallel.py`，57 passed。
- 全仓库：`python -m pytest -q --basetemp .tmp/haar-closeout-full`，230 passed、1 skipped，7.18秒；TEMP/TMP指向仓库内专用临时目录。
- 修改的两个源码文件及新增测试的ruff检查通过，`git diff --check`通过。

未提交或推送。原工作区未跟踪视频未触碰。
