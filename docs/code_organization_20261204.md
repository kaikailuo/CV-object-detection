# 当前代码结构与提交整理说明（2026-12-04）

本次整理保留当前算法与系统行为，将未提交内容按“第三方基线研究记录”和“自研Haar原型”分开提交，更新文档入口，不重新训练、不开展算法重构，也不执行原型冻结。最新实际训练结果以[检查点报告](python_haar_prototype_checkpoint_20261204.md)为准。

## 代码职责

| 位置 | 职责与边界 |
|---|---|
| `src/cv_object_detection/system.py` | 视频系统入口，选择人脸后端并接入现有Pipeline；默认仍为OpenCV |
| `src/cv_object_detection/detection/third_party/` | OpenCV Haar、HOG-SVM等第三方检测器适配；本次没有更改其实现 |
| `src/cv_object_detection/detection/custom/python_haar.py` | 自研模型的统一检测器接口适配，负责BGR转灰度、生命周期、结果协议和模型元数据 |
| `src/cv_object_detection/detection/custom/haar/image.py` | PGM读写、裁剪和双线性缩放 |
| `haar/features.py` | 积分图、平方积分图、直立Haar特征生成与计算 |
| `haar/training.py` | Discrete AdaBoost、可选验证校准、级联阶段决策、HNM及过程指标 |
| `haar/parallel.py` | CPU多进程特征计算和树桩搜索；级联阶段仍顺序训练 |
| `haar/model.py` | JSON模型协议、参数校验、保存加载及级联窗口分类 |
| `haar/detector.py` | 多尺度滑窗、坐标还原与候选框分组 |
| `haar/evaluation.py` | IoU、最大数量一对一匹配、Precision/Recall/F1 |
| `haar/cli.py`、`haar/demo.py`、`haar/profiles.py` | 独立PGM命令行、合成流程检查和历史参考配置 |
| `scripts/run_haar_prototype.py` | 当前固定预算实验：prepare/train/verify/evaluate/integrate |
| `tests/unit/test_python_haar*.py`、`test_haar_*.py` | 核心数学、模型、训练、验证隔离、HNM、并行与适配器测试 |
| `tests/integration/test_python_haar_pipeline.py` | 实际训练模型经视频解码、检测、渲染和资源释放的集成测试 |

表中的 `haar/` 简写均相对 `src/cv_object_detection/detection/custom/haar/`。算法核心仅使用Python标准库；原系统及数据准备/评价中的图片解码仍使用项目既有NumPy/OpenCV。自研分支不加载OpenCV预训练权重；基线对照分支按实验要求使用OpenCV模型。没有引入新依赖。

## 训练与运行入口

当前可复现实验使用固定4096候选特征、最多6级、每级最多64个弱分类器，验证样本不参与弱分类器拟合。完整配置、数据选择和停止规则由实验脚本与每次生成的PLAN/SPLIT记录决定。

```powershell
$env:PYTHONPATH = 'src'
$run = 'data/processed/python_haar/my_prototype_run'
.venv/Scripts/python.exe scripts/run_haar_prototype.py prepare --output $run
python -S scripts/run_haar_prototype.py train --output $run
python -S scripts/run_haar_prototype.py verify --output $run
.venv/Scripts/python.exe scripts/run_haar_prototype.py evaluate --output $run
.venv/Scripts/python.exe scripts/run_haar_prototype.py integrate --output $run
```

需要现有CBCL、MIT+CMU及INRIA本地数据；输出目录必须新建。训练脚本归档实际执行源码，记录配置、样本和模型哈希，保存逐级指标与检查点。`integrate` 在存在根目录 `*_raw.mp4` 时取首个视频的前3帧进行小分辨率联调，否则使用真实图片构造短视频，并在结果中标明来源。

独立PGM入口为 `python -S -m cv_object_detection.detection.custom.haar`，支持train/detect/evaluate/demo。其历史 `train` 默认profile仍为最多162336特征、25级的参考配置；本次未更改历史CLI行为，当前原型复现使用上面的固定预算脚本。demo成绩仅验证流程，不代表人脸精度。

显式接入视频系统：

```powershell
.venv/Scripts/python.exe -m cv_object_detection.system --video example.mp4 --mode face --face-backend python --face-model data/processed/python_haar/20261204_validation_prototype_01/model.json --face-scale-factor 1.25 --python-face-stride 4 --python-face-min-support 1 --max-frames 30 --output data/processed/python_haar/new_video_check
```

切回OpenCV使用 `--face-backend opencv` 或省略该选项。自研模型使用JSON，OpenCV使用XML，不能互换；自研得分为末级margin，不是置信度概率。

## 文档与本地产物

- 当前权威状态：[原型检查点报告](python_haar_prototype_checkpoint_20261204.md)、[自研模块说明](python_haar.md)。
- OpenCV研究与阶段决策：[阶段冻结记录](face_detection_stage_freeze_20261204.md)，以及其中链接的标注审核、参数搜索、分组追踪和论文对照记录。
- 历史自研训练报告继续保留，首页已区分“当前检查点”和“历史实验”，不将不同模型或不同评价集成绩混写。
- 当前候选本地目录：`data/processed/python_haar/20261204_validation_prototype_01/`，包含模型、配置、划分、逐级指标、HNM重放、预测、效果图、测试日志和视频联调结果。

Git提交包含源码、测试、实验入口和文档；原始数据、训练模型、视频、缓存、虚拟环境和临时产物不纳入提交。根目录已有34MB原始视频保留在原位置，仍为未跟踪文件。其他本地产物继续受现有.gitignore保护，未删除或覆盖；因此单独克隆Git仓库不会自动获得当前候选模型或训练数据。

## 验证与能力边界

本次提交前全仓库回归为 **207 passed, 1 skipped，5.53秒**（`.venv/Scripts/python.exe -m pytest -q --basetemp .tmp/haar-commit-pytest`）；跳过为既有可选资源测试。相关源码与测试的 `ruff check`、`git diff --check` 均通过。没有重复训练或新增参数扫描。

候选为6级/384个弱分类器，训练225.40秒。本轮100图开发评价：自研TP155/FP23063/FN253，F1为1.31%；同图OpenCV F1为47.34%。窗口分类、整图检测和视频工程联调具有不同口径，不互相替代。现有数据有开发使用史，不能称为全新独立测试。完整流程可运行，当前检测效果有限，未替换正式默认检测器。
