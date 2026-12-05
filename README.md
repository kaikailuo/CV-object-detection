# 传统计算机视觉多类别目标检测系统

北京邮电大学 2026 年计算机视觉课程设计第 5 题。系统使用传统视觉方法检测人脸和行人，支持视频/摄像头输入、逐帧检测、结果整理、窗口展示和带框视频输出，不使用深度学习或大模型。

本工程交付完整源码、训练流程及 JSON 预设，**不附带自主训练模型、标定参数、checkpoint、数据集或实验结果**。OpenCV 自带预训练模型通过依赖安装取得；enhanced 行人模型与自主 Haar JSON 需要使用者训练生成。

## 系统架构与算法来源

```text
视频/摄像头 → 帧采集 → 可选公共图像处理 → 检测器顺序调度
           → 按类别/检测器整理结果 → 绘制 → 窗口、视频、JSONL
```

| 组件 | 实际实现 |
|---|---|
| 人脸免训练推理 | OpenCV CascadeClassifier + 安装包自带 frontalface_default XML，第三方预训练模型 |
| 自研 Haar 级联检测引擎 | 项目使用 Python 编写，支持固定 OpenCV XML 预训练模型与自主训练 JSON 模型的两条推理路径；共享图像表示、Haar 特征及积分图。自主训练路径实现直立 Haar、积分图/平方积分图、Discrete AdaBoost 树桩、验证驱动级联、HNM、CPU 多进程搜索、多尺度滑窗、分组、JSON 保存加载及评价 |
| 行人免训练 baseline | OpenCV HOG + 内置 Default People SVM，无需自主训练资源 |
| 行人 enhanced | OpenCV HOG 与多尺度扫描、scikit-learn LinearSVC 训练；项目代码组织两轮 HNM、训练集边框标定、HOG/LBP/LAB 二阶段特征、标准化、评分融合与后处理 |
| 工程封装 | 本项目组织公共协议、采集、预处理、调度、坐标还原、后处理和渲染；解码、绘图、编码调用 OpenCV |

方法依据为 [Viola and Jones, Robust Real-Time Face Detection, IJCV 2004](https://faculty.cc.gatech.edu/~hic/CS7616/Papers/Viola-Jones-2004.pdf)。自主训练模型路径存在粗网格特征子集、有界挖掘、独立归一化/分组等简化，不能称为原论文的完全复现。OpenCV 使用其[级联检测 API](https://docs.opencv.org/4.12.0/db/d28/tutorial_cascade_classifier.html)，enhanced 是本项目既有传统二阶段方案，不是 Viola–Jones。

所有框统一为原图像素、左上角原点、零基半开 xyxy。结果保留类别、检测器和 score_type；Haar level weight、Haar 最后一级 margin、SVM 决策值不是概率，不直接跨检测器排序或融合。

## 目录

```text
src/
  __init__.py
  configuration.py         JSON 读取、路径与参数校验
  core/                    帧与检测结果协议
  sources/                 视频输入、取帧和时间信息
  preprocessing/           可关闭的公共图像处理
  detection/
    base.py / manager.py   检测接口及顺序调度
    haar/                  OpenCV/自主检测器、完整训练及推理核心、CLI
    pedestrian/            enhanced/baseline、特征、标定、训练及 CLI
  datasets/                CBCL/MIT+CMU/INRIA 准备与适配
  evaluation/              框匹配、人脸/行人指标
  pipeline/                处理流程与资源释放
  postprocessing/          验框、NMS、按检测器路由
  visualization/           绘制、窗口和视频编码
  system.py                视频系统入口
configs/
  face.json                参考结构、OpenCV推理参数、自研训练预设
  pedestrian.json          enhanced/baseline、HOG、多特征、标定、HNM、SVM及融合规则
  dataset.json             数据路径、版本、来源和准备/划分规则
data/
  README.md                数据获取与组织说明；其余内容均由本地生成
README.md / pyproject.toml / .gitignore
```

## 环境安装

Python 3.11–3.13。以下 PowerShell 命令均在项目根目录运行，不需要修改 PYTHONPATH 或 sys.path：

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install .
```

生产推理依赖锁定 NumPy 2.2.6、opencv-python 4.12.0.88。enhanced 训练额外需要：

```powershell
.venv/Scripts/python.exe -m pip install ".[training]"
```

训练依赖锁定 scikit-learn 1.7.2、SciPy 1.16.3、joblib 1.5.2、threadpoolctl 3.6.0；这是本工程可安装的依赖组合，不声称是旧模型原训练环境。自研 Haar 独立 PGM 核心只需标准库。数据解码和视频适配的第三方依赖属于工程接入层。

macOS/Linux 将 .venv/Scripts/python.exe 替换成 .venv/bin/python。安装需网络或对应平台 wheels；摄像头及 --display 需要可用硬件/桌面。若解释器缺少 ensurepip，可用已有 pip 22.3+ 引导：

```powershell
python -m venv .venv --without-pip
python -m pip --python .venv/Scripts/python.exe install setuptools==80.9.0
python -m pip --python .venv/Scripts/python.exe install --no-build-isolation ".[training]"
```

## 无自主权重即可运行

自备有权使用的视频，将 input.mp4 替换为真实文件。输出目录必须不存在，程序拒绝覆盖旧输出。

```powershell
# OpenCV 预训练人脸
.venv/Scripts/python.exe -m src.system --video input.mp4 --mode face --output data/outputs/face
# OpenCV 免训练行人 baseline：必须显式选择
.venv/Scripts/python.exe -m src.system --video input.mp4 --mode pedestrian --pedestrian-preset baseline --output data/outputs/pedestrian_baseline
# 无自主权重的联合演示
.venv/Scripts/python.exe -m src.system --video input.mp4 --mode both --pedestrian-preset baseline --output data/outputs/both_baseline
```

添加 --display 打开窗口，按 q 停止；默认处理到 EOF，--max-frames 30 可限制帧数。摄像头例如：

```powershell
.venv/Scripts/python.exe -m src.system --camera 0 --mode both --pedestrian-preset baseline --display --max-frames 300 --output data/outputs/camera
```

输出 detections.mp4、run.json（配置/实际模型哈希/环境/状态）及 frames.jsonl（原图坐标/每阶段耗时）；--output-format both 还保存 JPEG。--video-fps 25 只设输出播放速率，不限速检测、不重采样、不保存声音。OpenCV线程默认4，公共高斯滤波默认关闭，只有显式 --blur-kernel 3 才启用。

## JSON 配置和人脸规模梯度

程序实际读取 configs/ 中的 JSON。路径以包含 configs/ 的项目根目录为基准；自定义配置可通过 --face-config/--pedestrian-config（系统）、--config（对应算法CLI）、--dataset-config（训练/评价）指定。CLI 的显式选项覆盖推理参数；保存的训练计划和模型记录实际使用的配置。

face.json 分开保存 references、opencv、training_presets、scan。reference 仅供理解规模；XML 不能恢复原始训练数据和完整配方，论文参考也不是可直接执行的完整训练配置。

| 结构/预设 | 窗口 | 候选特征池 | 级联级数 | 弱分类器/选中特征 | 状态 |
|---|---|---|---|---|---|
| Viola–Jones 2004 |24×24|论文约160000矩形特征|38|6060个选中特征|文献结构；各级预算不固定 |
| OpenCV frontalface_default |24×24|原训练池未知；XML保存2913个特征|25|2913个弱分类器|第三方已训练 XML；每级9–211个 |
| smoke |24×24|step4，至多256，实际256|至多3|每级至多8，总预算至多24|小流程训练预算，不是可靠人脸模型 |
| lightweight|24×24|step3，上限4096，实际2056|至多6|每级至多64，总预算384|参数对应既有原型；不随交付附模型 |
| standard（默认自研训练预设）|24×24|step2，上限8192|至多15|每级至多96，总预算1440|训练预算，不代表实际模型结构 |


OpenCV 人脸推理默认 scale=1.1、minNeighbors=3、minSize=24×24、灰度、不均衡；固定 Default XML 通过内容哈希识别，并应用 level weight>=1.0。Alt 可选但没有同一分数门限；不把两模型评分当概率。

## 人脸数据准备、训练与推理

先按 [data/README.md](data/README.md) 准备 CBCL、MIT+CMU 和 INRIA。完整验证驱动原型入口：

```powershell
.venv/Scripts/python.exe -m src.datasets.cli prepare-haar --preset standard --output data/processed/haar_standard
.venv/Scripts/python.exe -S -m src.detection.haar.cli train --prepared data/processed/haar_standard --workers 4 --output data/models/haar_standard
.venv/Scripts/python.exe -m src.detection.haar.cli evaluate --model data/models/haar_standard/model.json --prepared data/processed/haar_standard --output data/outputs/haar_evaluation
```

prepare-haar 从 JSON 读取路径和划分，生成 PGM 窗口、PLAN.json 和 SPLIT.json；拟合与验证像素去重，按源图分配30张MIT+CMU图用于校准，其余为开发评价；24组INRIA背景用于HNM、其余12组用于背景验证。已有数据在开发中暴露过，不能称为全新独立测试。详见数据说明。

自备少量8位P2/P5 PGM，可直接用轻量预算训练；正样本为裁剪人脸，负样本默认为背景图。若负样本已裁成窗口，传 --negative-crops：

```powershell
.venv/Scripts/python.exe -S -m src.detection.haar.cli train --preset smoke --positives data/raw/my_faces --negatives data/raw/my_backgrounds --output data/models/haar_smoke
.venv/Scripts/python.exe -S -m src.detection.haar.cli detect --model data/models/haar_smoke/model.json --image data/raw/my_scene.pgm --output data/outputs/haar_image
```

直接目录训练不自动产生独立验证划分，阈值按训练正例校准；需要验证驱动训练时使用 prepare-haar/--prepared。准备后的训练参数来自 PLAN，仅允许 --workers 覆盖进程预算；选另一训练规模须重新准备新目录，不静默忽略参数。

自主模型的视频推理：

```powershell
.venv/Scripts/python.exe -m src.system --video input.mp4 --mode face --face-backend python --face-model data/models/haar_standard/model.json --output data/outputs/haar_video
```

自定义评价清单使用相对清单路径、原图半开xyxy，例如：

```json
{"purpose":"held_out_face_evaluation","images":[{"image":"scene.pgm","boxes":[[10,12,34,36]]},{"image":"background.pgm","boxes":[]}]}
```

```powershell
.venv/Scripts/python.exe -S -m src.detection.haar.cli evaluate --model data/models/haar_smoke/model.json --manifest data/raw/my_test/manifest.json --output data/outputs/haar_custom_evaluation
```

默认IoU>=0.5最大数量一对一匹配，输出Precision/Recall/F1；无定义值为null。拒绝评价重复文件及与模型拟合/验证/挖掘来源的精确哈希重合；这不能替代身份/场景隔离。已有MIT+CMU派生框评价须显式接受其限制：

```powershell
.venv/Scripts/python.exe -m src.evaluation.face --allow-derived-boxes --output data/outputs/opencv_face_evaluation
```

## enhanced 标定、完整训练与推理

enhanced 目标方案需要三类训练产物：train_box_calibration.npz、inria_hnm_linear_svm.npz、inria_stage2_multifeature_svm.npz，默认输出 data/models/pedestrian。四个边距、SVM权重、标准化均值/标准差及融合alpha都从训练产物加载，不写入预设冒充训练结果。

```powershell
# 可单独执行标定检查（与完整训练使用不同的新输出目录）
.venv/Scripts/python.exe -m src.detection.pedestrian.cli calibrate --output data/models/calibration
# 完整训练：重新估计标定 → 第一阶段SVM与两轮HNM → 二阶段SVM及融合校准
.venv/Scripts/python.exe -m src.detection.pedestrian.cli train
# 训练完毕才能执行enhanced
.venv/Scripts/python.exe -m src.system --video input.mp4 --mode pedestrian --pedestrian-preset enhanced --output data/outputs/pedestrian_enhanced
.venv/Scripts/python.exe -m src.system --video input.mp4 --mode both --pedestrian-preset enhanced --output data/outputs/both_enhanced
# 开发评价；Test历史已暴露，不视为新的独立测试
.venv/Scripts/python.exe -m src.detection.pedestrian.cli evaluate --preset enhanced --output data/outputs/enhanced_evaluation
```

enhanced 是行人默认目标配置。缺失资源会给出训练指引并失败；免训练演示必须显式 baseline，不自动替换enhanced。--models-dir可加载另一训练输出目录。

pedestrian.json 中保留的实际enhanced规则：

- 标准HOG窗口64×128，block16×16/stride8×8/cell8×8/9bins，gamma=False。
- Train标准裁剪取中心64×128；每负图初采10窗；Train内部80/20选择C∈{0.005,0.01,0.05}；两轮HNM各图最多25窗、每轮最多18000，门限-0.2；3次拟合迭代预算6000/6000/8000。
- 标定用Train全图：匹配IoU>=0.30、至少20对，中位数裁剪到[0,0.30]，水平对称平均并保留4位小数。这些是估计规则，四个估计结果不在JSON内。
- 二阶段6676维：Fine HOG3780、Coarse HOG756、Uniform LBP1888、空间LAB252；训练特征按均值/标准差标准化。提案训练门限-0.5、scale1.05、border0.06、不做额外通用预处理；每5张提案图留1张内部校准；IoU>=0.5为正、<0.08为负。
- 二阶段C∈{0.001,0.005,0.02}，alpha∈{0,0.25,0.4,0.5,0.65,0.8,1}，以内部提案AP选择，再合并提案样本重拟合。融合为(1-alpha)*stage1+alpha*stage2，alpha从NPZ读取。若没有内部校准提案，沿用配置中明确标记的fallback预算值并在产物记录未校准，不冒充学习所得。
- enhanced推理使用scale1.03、hitThreshold=-0.4、Gaussian专属预处理、border0.06、group0；内层与原外层weighted-cluster处理及IoU0.45均保留，展示融合分>=0，二阶段分>=0。该两层处理是既有enhanced定义，保持其两阶段处理定义。

参数依据是既有enhanced训练和推理实现。原脚本未显式指定的LinearSVC求解选项在配置中按锁定的scikit-learn 1.7.2默认值列出，历史环境对应值未获确认，不宣称已恢复原始训练执行环境。其内部校准仅留出部分提案；第一阶段与标准正裁剪仍使用全部Train，随机负窗补充也未按源图完整隔离，因此不是严格场景独立验证。训练入口不读取Test，但这不能等同于独立泛化验收。行人评价沿用得分排序的贪心IoU匹配、AP/FPPI/MR指标；Haar固定工作点评价使用最大数量匹配，两种协议不可隐式混用。AP基于已经过门限和后处理的输出，不代表未过滤提案的完整评分曲线。配置变更后应重新训练；新产物记录特征/HOG schema，推理拒绝不匹配配置。

## 能力与使用限制

仅检测人脸与行人，没有身份识别、跟踪和任意类别检测。遮挡、小目标、姿态、弱光和复杂背景会影响效果。自主Haar为教学原型，不承担默认人脸检测，不承诺精度或实时性；本次工程不提供训练结果，实际实验结论另见课程设计报告。

完整真实训练需要合法数据与足够CPU/内存；预设预算不是性能承诺，也不保证达到阶段目标。本次整理没有执行真实数据训练或参数搜索。摄像头、桌面窗口、持续弱光及全量INRIA训练仍需在目标环境验收。处理FPS、单帧处理时间与传感器到显示延迟不同，输出播放FPS不能作为检测速度。

项目自身许可证尚未确定。NumPy/SciPy/scikit-learn/joblib/threadpoolctl遵循各自许可；OpenCV主库为Apache-2.0，opencv-python打包层为MIT，wheel二进制组件另有条款。Default Haar XML文件头含Rainer Lienhart及Intel许可声明，不能只套用主库许可。源码未复制第三方完整实现或权重；使用依赖和数据时保留原LICENSE/NOTICE及引用。[OpenCV模型来源](https://github.com/opencv/opencv/blob/4.12.0/data/haarcascades/haarcascade_frontalface_default.xml)、[scikit-learn](https://scikit-learn.org/1.7/)及数据说明提供可追溯入口。


## 可选 Vue Web 应用

可选应用层复用现有 Pipeline 和 JSON 配置，提供视频上传、后端摄像头、SSE 预览、任务停止、历史逐帧回看、结果下载与同输入任务对比。对比展示运行数据，不提供标注准确率评价。核心 CLI 无需 Web 依赖。

需要 Node.js ≥ 22.12；以下命令均在仓库根目录执行：

```powershell
python -m pip install -r requirements-web.lock
npm ci --prefix App
npm run typecheck --prefix App
npm run build --prefix App
python -m src.web
```

访问 http://127.0.0.1:8000 。服务仅监听本机。可用参数：`--port 8001`、`--data-dir <目录>`、`--models-dir <目录>`、`--opencv-threads 4`；安装后也可执行 `cv-web`。

默认 enhanced 需前文训练生成的全部兼容资源，缺失时明确报错，不自动降级。免训练演示请显式选择 baseline 或仅人脸模式。Web 不提供自研 Haar 选择，其独立 CLI 保持不变。界面参数只用于本次运行，不写回 JSON。能力接口提供当前配置默认值及资源加载状态。

运行产物默认位于 `data/outputs/web_app/`，模型目录从现有配置解析。摄像头是后端主机设备；关闭服务将停止任务并释放 Pipeline 资源，重启恢复历史记录，将未完成任务标记中断。

处理 FPS 仅覆盖算法处理；主循环吞吐还包含采集、编码及预览回调；SSE 与浏览器绘制有额外开销。输出视频播放 FPS 使用输入标称值，摄像头录像固定 25 FPS，不代表检测速度。

Web 扩展沿用前文 Python 3.11–3.13 环境。`requirements-web.lock` 另含 HTTP 验证依赖（web-test），不会加入基础推理依赖。前端构建产物不随源码提交；未构建时根地址仅返回构建提示。可用 `--frontend-dir <目录>` 指定已有构建目录。

默认模型目录为 `data/models/pedestrian/`，enhanced 需要配置指定的 `train_box_calibration.npz`、`inria_hnm_linear_svm.npz` 和 `inria_stage2_multifeature_svm.npz`；本交付不附带这些训练产物。OpenCV 人脸 XML 来自 opencv-python 安装包，baseline 使用 OpenCV 内置 SVM，无需另下载自主权重。所有相对路径均以启动时的仓库根目录为基准；前端开发方式见 App/README.md，生产展示使用上述构建后由 FastAPI 托管的方式。

## 人脸 A/B/C 模型与实现对照评价

项目自主实现的 Python Haar 级联检测引擎位于 `src/detection/haar/`。OpenCV 预训练模型路径由 `xml_cascade.py`（XML 与数值计算）、`exact_resize.py`（精确缩放）、`cascade_search.py`（级联扫描与候选框处理）提供，对照入口为 `src/evaluation/face_comparison.py`，资产与输入辅助位于 `src/evaluation/face_comparison_inputs.py`。从项目根目录运行，使用项目现有依赖，不接入正式检测 Pipeline。

### 原理与固定配置

- A：OpenCV 原生检测器 + OpenCV 预训练模型。使用项目适配器加载 Default XML；scaleFactor=1.1、minNeighbors=3、minSize=24×24、不均衡直方图、原生 level_weight≥1.0；单线程、关闭 OpenCL。
- B：自研 Haar 检测器 + OpenCV 预训练模型。`xml_cascade.py` 用标准库解析同一 XML，实现 22×22 内圈归一化、低方差拒绝、float32 特征响应/阈值/实值叶、按序累加与阶段早退。有效阶段阈值为 float32(float32(XML 阈值)−float32(1e−5))；相等取右叶，阶段和相等通过。仅支持固定的 24×24、25 级、2913 个直立特征树桩模型，不调用 OpenCV 推理。
- C：自研 Haar 检测器 + 自主训练模型。加载项目自主 Haar JSON 模型，保留其全窗口标准差下限及离散 AdaBoost 语义。
- B：复用公共 Haar 特征和整数积分图；按 OpenCV 4.12.0 标量 CPU 流程进行 INTER_LINEAR_EXACT 定点缩放、float32 尺度与坐标映射、随尺度变化的扫描步长、首级拒绝额外跳步、相似框连通分组、嵌套抑制及分组后边界裁剪。scale_factor=1.1、min_neighbors=3、min_size=24×24、max_size=(0,0)；分数为末级实值叶之和（opencv_level_weight），分组保留最高拒绝级别及对应最大分数，最后过滤 score≥1.0，不调用 OpenCV 原生级联检测接口。
- C 使用原有双线性缩放、多尺度搜索和候选框分组：scale_factor=1.25、stride=4、min_support=1、group_epsilon=0.2、max_candidates=20000，无额外分数门限；候选超限报错。分数为末级 margin，分组取最大分数并记录 support，均不是概率。
- 三组共用整数 BGR 权重 29/150/77 灰度化、最长边 320 且不放大的输入。输出为原图零基半开像素 xyxy；输入边缘精确映至原图边缘，内部坐标按比例相乘并严格检查。
- 使用固定划分的 100 张开发图、408 个派生框；IoU≥0.5，最大数量一对一匹配，空分母指标为 null。`smoke` 按划分顺序取前两张有框图与第一张无框图。

项目使用 Python 编写 Haar 级联检测引擎，参考 Viola–Jones 算法原理及 OpenCV 源码中的成熟实现细节。自研指项目编写和集成检测代码，不代表原创 Haar、AdaBoost、级联方法或所参考的源码算法。B/C 核心推理均不调用 OpenCV 原生级联检测接口。A/B 使用相同 XML、搜索配置和兼容后处理；B/C 模型、搜索和归一化语义不同，不能将整体差异解释为纯实现效率差异。GT 为特征点派生方框，评价属于开发评价，不与论文协议直接比较。

### B/C 代码共享边界

B/C 实际共享 `image.py` 的 `GrayImage` 图像表示，以及 `features.py` 的 `Rectangle`、`HaarFeature`、`IntegralImage`、矩形求和与 Haar 加权计算；评价侧共享输入准备、原图坐标还原及框匹配指标。

两条模型推理路径分别为：B 的 `xml_cascade.py` + `exact_resize.py` + `cascade_search.py`，C 的 `model.py` + `image.py` 中的缩放 + `detector.py`。C 保留全窗口归一化、标准差下限、alpha×离散树桩预测及末级 margin；B 保留内圈归一化、低方差拒绝、float32 实值叶及末级叶和。

多尺度搜索、级联调度和分组目前分别实现，不能称为已统一复用。除模型语义外，两者还在窗口尺寸、缩放与尺度取整、扫描步长及跳步、坐标映射、分组取整、支持数门限、嵌套抑制和分数过滤上有差异。将 C 直接接入 B 会改变推理结果；若保持既有行为，需要将这些规则抽象为多套策略，超出最小适配范围，因此保留现有两条路径。自主训练流程与模型权重保持不变。

### 外部资产

遵循 [数据目录规范](data/README.md)：原始数据放 `data/raw/`，准备文件放 `data/processed/`，模型放 `data/models/`，输出放 `data/outputs/`，均不随代码交付。模型和数据须从有权使用的来源取得，保留原始许可与引用。

- XML 默认读取 `opencv-python==4.12.0.88` 安装包中的 `haarcascade_frontalface_default.xml`，也可用 `--xml` 指定原文件。SHA256：`0f7d4527844eb514d4a4948e822da90fbb16a34a0bbbbc6adc6498747a5aafb0`。
- C 默认读取 `configs/face.json` 的 `face_comparison.c_model`：`training_preset=standard`、`path=data/models/haar_standard/model.json`、`sha256=null`。Standard 训练产物尚未生成，不预填哈希，也不回退到旧六级 Lightweight 模型。缺失时入口明确报错并给出准备、训练命令。
- Standard 的8192候选特征、15级、每级96个弱分类器、总计1440个均为训练预算；实际结构由训练及提前停止决定，不要求达到预算。模型仍使用原有 `model.py` / `detector.py` 自主 Haar 推理路径。
- 可用 `--model-c` 显式指定另一位置的 Standard 产物，用 `--face-config` 指定资产配置。加载时校验 JSON 模型结构及训练元数据中的完整 Standard 参数（允许 workers 不同）；旧 Lightweight 参数不匹配会被拒绝。每次运行生成 `MODEL_C_IDENTITY.json`，记录实际文件 SHA256、训练参数、特征数、逐级弱数和停止原因。生成并确认模型后，可将实际哈希填入 `face_comparison.c_model.sha256` 锁定文件；非空时不匹配即报错。`null` 表示尚未固定可信哈希，此时结构与参数校验不能替代字节级来源认证。
- `--split` 指定固定 `SPLIT.json`，SHA256：`4217ae5da6d2cc74dde0b860d6aeccb4c78e4460f27fa336acf0a54c0d195bbc`。需包含 `development_images`（每行有 image_id、path、sha256、boxes）及 `sources` 来源角色；程序保留文件身份、图数、框数、去重和来源隔离检查。
- `--data-root` 为划分中相对图片路径的根目录，默认当前项目根目录；原始图片需与记录哈希一致。仅移动资产文件位置，不改写固定划分文件。

模型方法依据 Viola–Jones；Default XML 署名 Rainer Lienhart，附 Intel 许可，并非 Viola/Jones 原作者权重。B 数值语义依据 OpenCV 4.12.0 的 [cascadedetect.cpp](https://github.com/opencv/opencv/blob/4.12.0/modules/objdetect/src/cascadedetect.cpp) 和 [cascadedetect.hpp](https://github.com/opencv/opencv/blob/4.12.0/modules/objdetect/src/cascadedetect.hpp)，以及图像缩放的 [resize.cpp](https://github.com/opencv/opencv/blob/4.12.0/modules/imgproc/src/resize.cpp) 和 [fixedpoint.inl.hpp](https://github.com/opencv/opencv/blob/4.12.0/modules/imgproc/src/fixedpoint.inl.hpp)。项目 Python 实现保留所参考源码的数值计算和扫描规则以兼容该固定 XML；使用标量循环及共享积分图，不包含 SIMD、OpenCL、通用级联类型与并行扫描。上述成熟实现细节来自所引源码，不作为项目原创算法。

### 运行

以下路径为资产摆放示例。输出必须是新目录；从项目根目录执行，无需设置 PYTHONPATH。

```powershell
.venv/Scripts/python.exe -B -m src.evaluation.face_comparison evaluate --split data/processed/haar_standard/SPLIT.json --data-root . --output data/outputs/e3
```

将 `evaluate` 换成 `smoke` 可运行固定三图子集；添加 `--render` 输出 GT/A/B/C 拼图。两种入口均输出 A/B/C 名称、检测引擎、模型来源和实际推理路径，以及逐图框、分数、分数类型、support、TP/FP/FN/P/R/F1/FPPI、总体指标和逐图/均值/P95 检测耗时。B/C 计时含各自缩放、金字塔、积分图、级联及候选框处理；A 含适配器及灰度三通道桥接；不含加载、公共输入准备、坐标还原和评价，不代表视频 FPS。

自研 Haar 检测器加载 OpenCV 预训练模型的纯标准库 B 单张 PGM 推理（P2/P5，8 位，使用相同 B 默认配置；输出 rect 为输入像素 xywh，score 为 level weight）：

```powershell
.venv/Scripts/python.exe -B -S -m src.evaluation.face_comparison detect-b --xml .venv/Lib/site-packages/cv2/data/haarcascade_frontalface_default.xml --image data/raw/window.pgm --output data/outputs/e3_b
```
