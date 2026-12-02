# 多类别目标检测初步集成交付报告

日期：2026-12-02（Asia/Shanghai）。范围：系统集成与兼容修复；不训练模型、不开展算法研发、不决定最终配置。

## 1. Git 状态与提交

开始时工作区干净，位于 `main`。`origin` 为 `https://github.com/kaikailuo/CV-object-detection.git`。
已执行 `git fetch origin`，远程最新状态与此前审查一致：

| 分支 | 合并前提交 | 本次处理 |
|---|---|---|
| main / origin/main | `126920b` | 本地 main 集成；origin/main 未修改 |
| origin/feat/htl | `86d2ad1` | 首先非快进合并 |
| origin/feat/pedestrian-detection | `936fccf`（另含 `35b9409`） | 其次非快进合并 |

新增提交按职责分开：

| 提交 | 父提交 | 用途 |
|---|---|---|
| `d1c24a8` | `126920b`、`86d2ad1` | 人脸分支 merge commit |
| `2381de6` | `d1c24a8`、`936fccf` | 行人分支 merge commit 与文字冲突解决 |
| `08afe69` | `2381de6` | 系统入口、资源检查、后处理路由及集成测试 |
| `docs(system): 记录初步集成验证与模型交付边界` | `08afe69` | 本报告及 README、架构、契约、依赖文档；哈希由 git log 查看 |

两次合并均为 `--no-ff`，没有 squash、rebase、历史重写或分支删除。
`git merge-base --is-ancestor origin/feat/htl HEAD` 与行人分支同类检查均返回 0。
交付文档与代码分开提交；最终 main 相对 origin/main 共领先 7 个提交（含组员 3 个原始提交）。
最终提交后的工作区状态通过 git status 复核。
未执行 push，远程功能分支保留原样。

## 2. 冲突与组员成果保留

唯一实际冲突为 `src/cv_object_detection/detection/third_party/__init__.py` 的 add/add：
两边都是包说明，无可执行算法。统一描述 Haar、HOG-SVM 及 IPOL 离线适配，强调第三方来源。

人脸分支的 Haar/IPOL、数据准备、评价、模型记录、视频输出、独立脚本与全部测试保留。
行人分支的 Default/Daimler、自训练权重加载、专属预处理、几何标定、内部 NMS/加权聚合、
二阶段传统特征精排、INRIA 数据工具、训练与实验脚本、评价代码、`hycdocs/` 图文及测试保留。
没有修改 `hog_svm_pedestrian.py`、`pedestrian_features.py` 或训练/实验核心代码。

## 3. 合并后审计与兼容修复

| 审计项 | 结论及处理 |
|---|---|
| Detector / Detection | 两分支均符合 load/detect/release 和统一 Detection；沿用原图 BGR uint8、xyxy 零基半开像素框、显式 score_type |
| DetectionManager | 原有顺序调度、每检测器输入副本和来源校验适用；未修改 |
| PipelineRunner | 原阶段计时、EOF/max_frames/窗口停止/异常清理可复用；未修改 |
| 公共预处理 | 默认关闭；显式 `--blur-kernel` 才启用；各检测器内部灰度/特征/缩放保留 |
| 后处理阈值 | 原 ClassAwareNMS 虽分组，score_threshold 作用于所有输入；新增 DetectorPostprocessor，仅将行人结果交给行人策略，其余验框保留 |
| NMS 分组 | 增补 score_type 维度，避免同检测器不同评分语义混排；不改变单一评分组内算法 |
| 两级行人聚合 | 原演示确实存在内部 weighted_cluster，再执行外部 weighted_cluster 和 score>=0。V4 是内部聚合→精排/融合/过滤→外部聚合/过滤。两级均保留，未假定第二次幂等 |
| 模型缺失 | 原演示 V3/V4/V5 会自动改为 OpenCV 模型，缺标定时用固定先验，缺 V4 时省略精排。共享预设改为列出全部缺失文件并报错，不降级 |
| 预设复用 | 将原构建逻辑移入 detection/pedestrian_presets.py；原独立演示重新导入同名函数；配置数值和处理顺序不变 |
| OpenCVRenderer | 复用人脸分支的视频输出及窗口功能，无需另造渲染器；输入原帧保持不变 |
| 依赖与独立脚本 | 实时系统不增依赖；离线训练需 scikit-learn、实验绘图需 matplotlib，当前环境缺这两包且锁文件未声明，见 dependencies.md |

ClassAwareNMS 的通用 score_threshold 仍是单一输入策略；混合检测器调用方必须通过路由隔离。
统一系统对 Haar 不施加任何行人阈值，也不进行跨类别/跨检测器抑制或分数比较。

## 4. 文件清单

合并后的后续集成修改（新增 A / 修改 M）：

| 状态 | 文件 | 内容 |
|---|---|---|
| A | src/cv_object_detection/system.py | 统一 CLI 装配、模型元数据、流式预测、计时及失败记录 |
| A | src/cv_object_detection/detection/pedestrian_presets.py | 原预设迁移复用与严格资源检查 |
| A | tests/integration/test_system.py | 30 项参数展开后的新集成用例 |
| M | pyproject.toml | 项目描述与 cv-detect 入口；依赖不变 |
| M | scripts/run_pedestrian_demo.py | 导入共享预设，保持独立演示 |
| M | src/cv_object_detection/__init__.py | 更新包说明 |
| M | src/cv_object_detection/postprocessing/results.py | 按检测器路由，前后验框及来源校验 |
| M | src/cv_object_detection/postprocessing/nms.py | 按 score_type 分组及阈值适用范围说明 |
| M | README.md | 当前状态、完整入口命令和资源要求 |
| M | docs/architecture.md | 现有同步架构与集成边界 |
| M | docs/module_contracts.md | 新路由策略契约 |
| M | docs/dependencies.md | HOG/训练产物来源和离线依赖缺口 |
| A | docs/integration_report.md | 本交付与验证记录 |

原始分支合并引入/修改的全部文件见文末 Git 清单。
数据、权重、测试临时产物和 Smoke 输出均不提交；现有 `.gitignore` 已覆盖。

## 5. 统一入口与运行命令

以下命令从仓库根目录执行，Windows 无需激活环境。其他 OS 将 Scripts/python.exe 换成 bin/python。
已有环境无需重复安装；本次实际使用无网络、无依赖更新的 editable 安装验证了命令入口：

```powershell
.venv/Scripts/python.exe -m pip install --no-index --no-deps --no-build-isolation -e .
.venv/Scripts/cv-detect.exe --help
```

三种视频模式及摄像头（输出目录必须不存在）：

```powershell
.venv/Scripts/python.exe -m cv_object_detection.system --video path/to/input.mp4 --mode face --output data/processed/system_face
.venv/Scripts/python.exe -m cv_object_detection.system --video path/to/input.mp4 --mode pedestrian --pedestrian-preset baseline --output data/processed/system_pedestrian
.venv/Scripts/python.exe -m cv_object_detection.system --video path/to/input.mp4 --mode both --pedestrian-preset baseline --display --output data/processed/system_both
.venv/Scripts/python.exe -m cv_object_detection.system --camera 0 --mode both --display --max-frames 300 --output data/processed/system_camera
```

`--mode` 必选，`--pedestrian-preset baseline` 只是集成基线，不冻结最终默认算法。
`--display` 启用窗口，按 q 停止；默认 EOF/q 退出，可用 `--max-frames N` 限制。
`--output-format video|frames|both` 默认 video，输出 detections.mp4、run.json、frames.jsonl。
`--video-fps` 默认 30，仅控制回放，不等于处理 FPS；需要源速率时自行指定。
`--face-model`、`--face-scale-factor`、`--face-min-neighbors`、`--face-min-size`、
`--face-equalize-hist` 可配置人脸；`--blur-kernel 3` 显式开启公共高斯模糊。
IPOL 和 DummyDetector 不在此入口的运行链中。

取得原训练产物后可接入 V4/V5：

```powershell
.venv/Scripts/python.exe -m cv_object_detection.system --video path/to/input.mp4 --mode both --pedestrian-preset two_stage_best --models-dir data/processed/pedestrian_models --output data/processed/system_v4
.venv/Scripts/python.exe -m cv_object_detection.system --video path/to/input.mp4 --mode both --pedestrian-preset realtime_fast --models-dir data/processed/pedestrian_models --output data/processed/system_v5
```

原独立入口也保留，例如：

```powershell
.venv/Scripts/python.exe scripts/run_face_demo.py --image data/samples/voc2007/JPEGImages/000911.jpg --output data/processed/face_image_review
.venv/Scripts/python.exe scripts/run_pedestrian_demo.py --video path/to/input.mp4 --preset baseline --max-frames 30 --output data/processed/pedestrian_review
```

## 6. 实际模型与缺失资源

已检查本地工作仓库（含 ignored 数据目录，排除环境与本次测试临时产物）；没有发现三份原训练 NPZ。
没有搜索用户整台机器的其他项目目录，也没有已确认的模型发布下载地址。

| 模型/产物 | 状态、来源与用途 |
|---|---|
| haarcascade_frontalface_default.xml | 已有：固定 opencv-python wheel 的 cv2/data；Haar 实时基线；作者及模型许可见 dependencies.md |
| OpenCV Default People Detector | 已有：cv2.HOGDescriptor_getDefaultPeopleDetector() 内置 SVM；真实行人基线，无 NPZ |
| OpenCV Daimler People Detector | 原工厂与测试保留；统一演示预设维持原有四档，不擅加/改实验档位 |
| inria_hnm_linear_svm.npz | 缺失：预期由原 train_inria_hog_svm.py 的训练/HNM 流程产出；V3/V4/V5 的 3781 维含偏置 SVM 向量及 gamma 标记 |
| train_box_calibration.npz | 缺失：预期由同脚本 Train 标定流程产出；V3/V4/V5 的四方向收缩比例 |
| inria_stage2_multifeature_svm.npz | 缺失：预期由同脚本二阶段训练产出；V4 多特征权重、偏置、均值/标准差和 recommended_alpha |
| IPOL 原生实现与模型 | 离线对照代码保留；未为本次实时流程构建或加载 |

获取方式：向原组员索取上述 NPZ 以及对应训练代码提交、数据划分、参数/日志、SHA256 和适用许可，
默认保存到 `data/processed/pedestrian_models/`，或由 `--models-dir` 指定。
文件名与生成代码只证明预期接口，不能代替真实产物的来源核验。
本次没有重新训练、下载权重或把测试构造的常量权重当成实验模型。

实测模型哈希：

- Haar XML SHA256：`0f7d4527844eb514d4a4948e822da90fbb16a34a0bbbbc6adc6498747a5aafb0`。
- OpenCV Default SVM 的原生 float32 向量字节 SHA256：`cb2198952eaa5bc7e43d950b9f2aa1966528063c7295c7262133e7fa0d3d564c`。

## 7. 测试与检查

### 全量 pytest

```powershell
$env:TEMP = Join-Path (Get-Location) '.tmp'
$env:TMP = $env:TEMP
.venv/Scripts/python.exe -m pytest -q --basetemp .tmp/pytest-final --tb=short
```

结果：**104 passed in 3.76s，无跳过**。合并原始基线共有 74 项，本次新增 30 项。
首次直接运行因沙箱系统临时目录权限出现错误；指定 basetemp 后 72 通过、2 个 IPOL 临时目录失败；
将 TEMP/TMP 一并指向仓库 `.tmp` 后全部通过，没有绕过或禁用测试。
新增失败报告用例曾将 OpenCV 非法 XML 的异常预期仅设为 cv2.error；当前绑定会抛 SystemError，
已将测试预期调整为这两种实际可传播的错误，未吞掉异常。

覆盖：真实 Haar/HOG 同帧、实际 VOC 正预测、共同数据结构、原始帧不变、负 Haar 分数保留、
异类别/异来源/异评分语义隔离、单独缺各模型产物、缺模型时清理先加载人脸与源、
三模式×三输出格式、视频解码回读、异常回调关闭编码器、窗口 q 退出、摄像头设备路由、
公共模糊、CLI 进程错误码及失败状态。V3/V4/V5 接线另用明确标记的常量测试数组运行，
验证完整预设与 V4 精排输出语义；它们不提供真实训练模型的效果或性能证据。
窗口 q 与摄像头设备路由测试模拟了 I/O，硬件情况另见 Smoke 记录。

### Ruff lint

`.venv/Scripts/python.exe -m ruff check src scripts tests`：**All checks passed!**

### Ruff format check

`.venv/Scripts/python.exe -m ruff format --check src scripts tests`：**71 files already formatted**。

### pip check

`.venv/Scripts/python.exe -m pip check`：**No broken requirements found.**
不等于未声明的离线训练/实验依赖齐备。

### git diff --check

`git diff --check` 及提交前 `git diff --cached --check`：**无空白错误**。
曾出现 Windows CRLF→LF 的 Git 规范化提示，不是检测失败。

## 8. 真实图片与短视频 Smoke Test

环境：Windows 11 build 26200、Intel Core Ultra X7 358H、CPython 3.13.18、
NumPy 2.2.6、opencv-python 4.12.0.88 / OpenCV 4.12.0；cv2.getNumThreads()=16。
Python 按原机制同步调度；未限制 OpenCV 内部线程，未进行冷/热启动分离或多轮统计。
本节是一次短时功能 Smoke，不是可靠的实时能力或精度基准。

输入来自已有 PASCAL VOC 2007 trainval 确定性 30 图抽样，seed=2007；
源档案 SHA256 `7d8cd951101b0957ddfd7a530bdc8a94f06121cfc1e511bb5937e973020c7508`。
逐图清单及原图哈希见本地 `data/samples/voc2007/manifest.json`。
实际直接运行 30 张原图，000911.jpg（500×324）输出 face=1/person=1；
007798.jpg（375×500）和 008720.jpg（333×500）也分别输出 face=1/person=1。
这些是模型检出框数量，不是核验过的 TP，也不计算人脸精度（VOC person 标注不能代替人脸标注）。

使用原 make_sample_video.py 将 30 图按 manifest 顺序缩放为 640×480、每图一帧的 MJPG AVI，5 FPS，
共 30 帧/6 秒回放；缩放会改变部分原图纵横比。输入是静态图片序列，不能验证真实运动稳定性。
视频 SHA256：`d3919ed5cd4519e6738fc5d67bd699b874e0113fbea8bec815bb685e4dbc5d4e`。

实际执行命令（下列输出已存在；重跑请使用新的输出目录）：

```powershell
.venv/Scripts/python.exe scripts/make_sample_video.py --limit 30 --output data/processed/integration_smoke/input.avi
.venv/Scripts/python.exe -m cv_object_detection.system --video data/processed/integration_smoke/input.avi --mode face --output data/processed/integration_smoke/face --video-fps 5
.venv/Scripts/python.exe -m cv_object_detection.system --video data/processed/integration_smoke/input.avi --mode pedestrian --pedestrian-preset baseline --output data/processed/integration_smoke/pedestrian --video-fps 5
.venv/Scripts/python.exe -m cv_object_detection.system --video data/processed/integration_smoke/input.avi --mode both --pedestrian-preset baseline --output data/processed/integration_smoke/both --video-fps 5
```

配置：Haar scale_factor=1.1/min_neighbors=3/min_size=24×24/不均衡直方图；
行人 Default baseline：stride=8×8/padding=8×8/scale=1.05/hit_threshold=0/
final_threshold=2/gamma_correction=False；不做专属预处理、收缩、内部 NMS 或精排；
公共预处理关闭。无窗口的三轮按 face→pedestrian→both 顺序执行，无并发竞争；均包含绘框和 MP4 编码。

| 模式 | 帧数 | 输出框总数 | 主循环秒 | 主循环吞吐 FPS | 平均 processing ms | 平均 total ms |
|---|---:|---|---:|---:|---:|---:|
| 人脸 | 30 | face=24 | 0.675471 | 44.41 | 17.916 | 22.452 |
| 行人基线 | 30 | person=8 | 0.791447 | 37.91 | 21.919 | 26.322 |
| 联合 | 30 | face=24/person=8 | 1.188649 | 25.24 | 35.380 | 39.548 |

| 平均阶段 ms/帧 | 人脸 | 行人 | 联合 |
|---|---:|---:|---:|
| capture | 1.376 | 1.331 | 1.293 |
| preprocessing | <0.001 | <0.001 | <0.001 |
| detector:opencv_haar_face | 17.897 | — | 13.685 |
| detector:pedestrian_v0_baseline | — | 21.888 | 21.660 |
| detection（含上述子项） | 17.906 | 21.903 | 35.364 |
| postprocessing | 0.007 | 0.012 | 0.012 |
| rendering | 2.994 | 3.010 | 2.816 |

吞吐=处理帧数/完整主循环时间，包含采集、复制、检测、后处理、绘制/编码、回调与 EOF 检查，
不含初始化、加载和关闭。total 是单帧采集至渲染结束，不含回调；processing 不含采集和渲染。
阶段互相嵌套，不可相加；不测传感器到显示的真实端到端延迟，也不把单检测器速度代替联合速度。
单次短运行及线程调度/缓存会造成不同模式子项波动，不能据此推断联合时 Haar 算法更快。

另执行：

```powershell
.venv/Scripts/python.exe -m cv_object_detection.system --video data/processed/integration_smoke/input.avi --mode both --output data/processed/integration_smoke/display --video-fps 5 --display --max-frames 3
.venv/Scripts/python.exe -m cv_object_detection.system --camera 0 --mode both --output data/processed/integration_smoke/camera --max-frames 3
```

窗口调用完成 3 帧并正常关闭，检出 face=4/person=3，吞吐 17.97 FPS（含窗口与编码，样本过少）。
没有人工检查窗口视觉质量；q 键逻辑由模拟 I/O 测试覆盖。
摄像头 0 打开失败，OpenCV 报 Camera index out of range，入口抛 OSError 并写入 failed 状态；
因此摄像头真实采集与长时间运行尚未通过硬件验收，不能确定是设备不可用还是执行环境限制。

分别解码三模式 MP4 均为 30 帧、640×480、5 FPS，窗口轮为 3 帧；编码器已正确关闭。
将三份 frames.jsonl 逐帧比较，全部 30 帧联合 detections **精确等于人脸结果列表+行人结果列表**，
验证无跨模式误过滤。原始 run.json、frames.jsonl、detections.mp4 留在上述本地忽略目录供审查。

## 9. 已知未解决问题与证据

1. **真实 V3/V4/V5 权重缺失**：只能验证适配与接线，无法复核组员的精度、速度及训练来源。
2. **实验选择使用 Test 数据**：evaluate_pedestrian_experiments.py:617–618 加载 Test 图像；
   728–733 在这些图像上按 AP 选择 best_pre_mode，745/790 用于后续 V3/V5。
   这使后续配置依赖测试集表现，相关结果不能不加说明地解释为独立留出测试；本次未改实验或重跑。
3. **演示预设与离线实验并非完全相同配置**：共享预设按原演示保留：V3 hit=-0.2、V4=-0.4、
   V5=0，均 gaussian；实验代码 V3=-0.8、V4=-0.5、V5=-0.4，预处理由 Test AP 选择。
   不能只凭 V3/V4/V5 标签认为是同一个工作点，run.json 记录完整实际配置。
4. **外部二次聚合保留**：在精排后重聚合可能改变坐标与输出，尚无原权重对照证据支持删除；
   后续需独立检查“检测器内部链”和“演示完整链”的指标口径。
5. **离线依赖缺口**：scikit-learn/matplotlib 未安装、未锁版本；本次不执行训练/完整实验。
6. **数据和硬件覆盖有限**：本次短视频为静态序列，没有真实运动、长视频、真实摄像头或其他 OS 验证；
   模型检出数量不等于精度，MIT+CMU 派生框亦沿用原人工审核边界。

上述证据不否定或验收组员此前实验，只划清此次能够确认的范围。无算法修复、重新训练或新框架引入。

## 10. 后续开发建议

先补齐组员原模型与训练来源记录，核对原环境版本；在独立验证集固定预处理、阈值和两级后处理，
再对独立测试集报告效果。按完整数值配置而非版本名复核 V4/V5，同时单列单模式与联合吞吐。
补做真实摄像头、真实运动视频、长时间资源稳定性和人工显示验收，再讨论最终配置及是否需要优化。
暂维持同步调度与当前模块边界。负责人审查本地提交后再决定是否推送。

## 附录：两分支合并的全部文件

以下为 `git diff --name-status 126920b..2381de6`，原始功能和实验文件均保留：

```text
M	.gitignore
M	CONTRIBUTING.md
M	README.md
M	data/README.md
M	docs/PROJECT_SPEC_V1.md
M	docs/architecture.md
M	docs/dependencies.md
A	docs/face_baseline.md
A	docs/face_validation.md
A	docs/mit_cmu_protocol.md
M	docs/module_contracts.md
A	hycdocs/00_项目总体设计思路与组员B方案详解.md
A	hycdocs/01_原代码基线评估与论文差距分析.md
A	hycdocs/02_行人检测基线实现与架构说明.md
A	hycdocs/03_行人检测指标提升实验与消融记录.md
A	hycdocs/04_与聊天记录设定差异及新增内容说明.md
A	hycdocs/05_行人检测实验简洁总结报告.md
A	hycdocs/06_行人检测子功能设计文档.md
A	hycdocs/figures/ablation_metrics_and_speed.png
A	hycdocs/figures/det_fppi_comparison.png
A	hycdocs/figures/det_fppw_comparison.png
A	hycdocs/figures/pedestrian_system_diagram.png
A	hycdocs/figures/pr_curve_comparison.png
A	hycdocs/figures/system_pipeline_demo_showcase.png
A	hycdocs/figures/visual_detection_comparison.png
M	pyproject.toml
A	scripts/build_ipol.py
A	scripts/download_inria_person.py
A	scripts/evaluate_face_baseline.py
A	scripts/evaluate_pedestrian_experiments.py
A	scripts/frames_to_video.py
A	scripts/prepare_mit_cmu.py
A	scripts/run_face_demo.py
A	scripts/run_pedestrian_demo.py
A	scripts/train_inria_hog_svm.py
M	src/cv_object_detection/__init__.py
A	src/cv_object_detection/datasets/face_evaluation.py
A	src/cv_object_detection/datasets/inria_person.py
A	src/cv_object_detection/datasets/mit_cmu.py
A	src/cv_object_detection/detection/third_party/__init__.py
A	src/cv_object_detection/detection/third_party/hog_svm_pedestrian.py
A	src/cv_object_detection/detection/third_party/ipol_face.py
A	src/cv_object_detection/detection/third_party/opencv_haar.py
A	src/cv_object_detection/detection/third_party/pedestrian_features.py
A	src/cv_object_detection/evaluation/__init__.py
A	src/cv_object_detection/evaluation/pedestrian_metrics.py
A	src/cv_object_detection/postprocessing/nms.py
A	src/cv_object_detection/visualization/frame_video.py
M	src/cv_object_detection/visualization/opencv_renderer.py
A	src/cv_object_detection/visualization/video_writer.py
A	tests/integration/test_face_pipeline.py
A	tests/integration/test_video_output.py
A	tests/unit/test_face_evaluation.py
A	tests/unit/test_inria_and_metrics.py
A	tests/unit/test_ipol_face.py
A	tests/unit/test_mit_cmu.py
A	tests/unit/test_nms_postprocessor.py
A	tests/unit/test_opencv_haar.py
A	tests/unit/test_pedestrian_detector.py
A	tests/unit/test_video_writer.py
```
