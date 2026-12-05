# 训练与评价数据准备

Git中仅跟踪本文件。原始数据、生成窗口、学习权重和运行结果由用户在本地创建，不随源码交付：

```text
data/
  README.md
  raw/          用户获取及解压
  processed/    数据准备程序生成
  models/       训练程序生成
  outputs/      推理及评价输出
```

路径、来源版本、Train/Test布局和准备规则集中在 configs/dataset.json，程序实际读取。所有命令从项目根目录执行；输出必须是新目录，不覆盖原始数据或既有产物。

## CBCL Face Database #1

用途：自主Haar的裁剪正负样本训练、内部验证及窗口开发复测。原发布者 MIT Center for Biological and Computational Learning，原说明允许科研使用，发表时引用“CBCL Face Database #1, MIT Center For Biological and Computation Learning”。原说明记载测试集来自CMU Test Set 1的子集，不能假定与MIT+CMU独立。

实际使用的[第三方数据镜像固定提交](https://github.com/galeone/mlcnn/tree/a6bfe4e6e8a75a9ca1f4e216ef96be7253efdbb3/mitcbcl)为 a6bfe4e6e8a75a9ca1f4e216ef96be7253efdbb3。其[下载归档](https://codeload.github.com/galeone/mlcnn/zip/a6bfe4e6e8a75a9ca1f4e216ef96be7253efdbb3) SHA256 为 34dea8de4cea460e32308a5169015b7d8c73a20b6e7677d6c0d02640afc5ebbc（18191739字节）。脚本核对哈希，仅提取mitcbcl下README及PGM，不提取/执行镜像中的其他算法代码。

```powershell
.venv/Scripts/python.exe -m src.datasets.cli download-cbcl
# 已手工下载同一归档时
.venv/Scripts/python.exe -m src.datasets.cli prepare-cbcl --archive data/raw/cbcl-mirror.zip
```

只选择其中一种方式，目标目录不可预先存在。下载命令受远端可用性和网络限制；若无法访问，可取得同一固定版本合法归档后用prepare-cbcl，不能替换成来源不明数据而仍宣称同一版本。

```text
data/raw/cbcl_face_1/
  README
  train/face/*.pgm          2429
  train/non-face/*.pgm      4548
  test/face/*.pgm           472
  test/non-face/*.pgm       23573
```

原PGM为19×19、8位；准备时使用自研双线性缩为/放为模型窗口24×24。按规范化像素去重，每类按项目相对路径SHA256排序，前20%用于验证，其余拟合；无身份元信息，不保证身份隔离。Test历史已多次开发使用，不重新称独立测试。

## MIT+CMU 正面人脸集

用途：整图开发评价及既有原型的部分验证校准。来源为[原始发布页](https://www.cs.cmu.edu/afs/cs/project/vision/vasc/idb/images/face/frontal_images/)，文件images.tar、list.html；仅用test(A)、test-low(B)、newtest(C)，不将rotated混入正面评价。版本由实际下载文件的SHA256记录，原站不提供本项目式版本号。

```powershell
.venv/Scripts/python.exe -m src.datasets.cli download-mit-cmu
.venv/Scripts/python.exe -m src.datasets.cli prepare-mit-cmu
```

也可人工下载两文件到data/raw/mit_cmu，仅执行prepare。原GIF、无损PNG、原始六点标注及manifest保存在data/processed/mit_cmu，原包不改动。官方提供左/右眼、鼻、嘴部特征点，不是本项目xyxy框；内部派生方框以眼中点与嘴中心的中点为中心，边长为2×max(双眼距离,眼中点到嘴中心距离)，裁剪到图像边界，使用零基半开像素框。

协议landmark_square_v1_unreviewed，派生框尚未认证为完整脸框；评价须接受该限制，不能与原论文检测率直接比较。原站建议仅作测试，并致谢Sung/Poggio、Rowley/Baluja/Kanade。既有原型已经从中固定30图作校准、其余作开发评价，偏离纯测试建议；配置和程序保留这一真实协议，不称独立测试或官方复现。

prepare-haar按原始图片哈希分组排序，校准图用于提取验证正窗，其他图只作整图开发评价；该划分不改变数据此前已暴露或CBCL测试集可能重合的事实。

## INRIA Person

用途：enhanced的Train标定、标准HOG窗口训练、两轮HNM、二阶段训练；其Train/neg也为自主Haar提供背景。参考[原始项目入口](https://pascal.inrialpes.fr/data/human/)，引用 N. Dalal and B. Triggs, *Histograms of Oriented Gradients for Human Detection*, CVPR 2005。

既有数据由项目负责人提供，原压缩包的下载URL、版本校验及原训练环境证据不完整，不能编造为已认证归档。dataset.json因此将download_url置为null，不提供来源不明的自动下载。请从原发布者/已获许可的课程提供方取得数据，核对许可后解压并按以下目录组织；原站当前可用性受其维护状态限制。

```text
data/raw/INRIAPerson/
  Train/pos/                 全图正样本
  Train/neg/                 全图负样本
  Train/annotations/         PASannotation文本
  96X160H96/Train/pos/        标准正裁剪
  Test/pos/ 或 Test/images/  全图正样本
  Test/neg/
  Test/annotations/
  70X134H96/Test/pos/         测试正裁剪
```

既有原始布局Train正图/标注各614、负图1218、训练正裁剪2416；Test正图/标注各288、负图453、测试正裁剪1126。数量可用于检查布局，不能代替来源认证。配置支持显式相对目录；无需把Test/images重命名为pos。

```powershell
.venv/Scripts/python.exe -m src.datasets.cli inspect-inria
```

标注一基包含边界转换为原图零基半开xyxy，即(xmin-1,ymin-1,xmax,ymax)，并按既有适配器处理少量越界坐标。标准裁剪取中心64×128；旧PNG zlib头的兼容解码只在内存处理，不重写原文件。

enhanced训练只读Train；第一阶段按既有有序80/20窗口/负图划分选择C，再使用全部Train拟合和HNM。二阶段每5张提案图留1张作内部校准，但第一阶段、标准正裁剪和随机负窗并未实现完整源图隔离，因此不是严格独立验证。Test在历史开发中已暴露，只能作开发/回归评价。

Haar准备按负图文件名族SHA排序取36组，各组选择首张：24张用于HNM、12张提供网格验证负窗。行人负图不等于已认证无人脸图，使用者必须人工筛查；配置保留这一限制，不夸大标注可靠性。

## 准备、训练和评价顺序

取得三类数据并完成MIT+CMU转换后：

```powershell
.venv/Scripts/python.exe -m src.datasets.cli prepare-haar --preset standard
.venv/Scripts/python.exe -S -m src.detection.haar.cli train --prepared data/processed/haar --output data/models/haar
.venv/Scripts/python.exe -m src.detection.pedestrian.cli train
```

prepare-haar输出PLAN/SPLIT及PGM窗口，保存文件/像素哈希和来源角色。完整训练和推理命令见根README。独立Haar核心只支持8位P2/P5 PGM；通用训练也可用自备合法的人脸裁剪与无人脸背景，不强制采用上述数据集。

原始图片、标注、第三方README遵循各自许可；公开可下载不等于允许再分发。源码交付不包含数据及模型，不替数据权利人授予许可。全量真实训练需要另行执行和验收，不能由配置解析或小规模流程测试推断其完成。
