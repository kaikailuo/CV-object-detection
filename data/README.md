# 数据准备与资源目录

正式视频检测不需要下载训练集。安装固定 NumPy/OpenCV 后，XML 与 People SVM 随 OpenCV wheel 提供；必要标定和自研候选随分支提供：

```text
data/processed/pedestrian_models/train_box_calibration.npz
data/processed/python_haar/candidate/model.json
data/processed/python_haar/candidate/PLAN.json
```

文件哈希见 ../docs/resources.json，忽略规则只放行上述确切文件；运行输出及全部历史模型仍忽略。原始大型数据、演示视频和个人绝对路径不进入交付。自备合法视频即可运行正式系统；合成流程用根 README 的 demo，无需数据。

## 真实训练额外准备

```text
data/raw/
  cbcl_face_1/
    train/face/*.pgm
    train/non-face/*.pgm
    test/face/*.pgm
    test/non-face/*.pgm
  mit_cmu/images.tar
  mit_cmu/list.html
  INRIAPerson/
    Train/pos/  Train/neg/  Train/annotations/
    Test/images/  Test/neg/  Test/annotations/
data/processed/mit_cmu/manifest.json 及转换 PNG（由脚本生成）
```

1. CBCL Face Database #1：原发布者 MIT Center for Biological and Computational Learning。既有实验从保留原始说明的[第三方数据镜像固定提交](https://github.com/galeone/mlcnn/tree/a6bfe4e6e8a75a9ca1f4e216ef96be7253efdbb3/mitcbcl)取得，仅使用数据、不采用镜像算法代码。固定提交 a6bfe4e6e8a75a9ca1f4e216ef96be7253efdbb3；原说明允许科研使用并要求引用 MIT CBCL。取得镜像内数据包后按上述 train/test 目录解压至 cbcl_face_1，保留原许可。既有包 18,191,739 字节、SHA256 34dea8de4cea460e32308a5169015b7d8c73a20b6e7677d6c0d02640afc5ebbc；训练2429脸/4548非脸、测试472脸/23573非脸，19×19 PGM。请核对实际包，不以文件名代替认证。本次网络工具未能访问该镜像，不保证当前远端下载可用；原本地数据完整保留。
2. MIT+CMU：从[原始发布页](https://www.cs.cmu.edu/afs/cs/project/vision/vasc/idb/images/face/frontal_images/)获取 images.tar 和 list.html，保存在 data/raw/mit_cmu。执行下方 prepare 命令；也支持 --download 获取缺失文件，默认不下载。原站建议仅用于测试，并致谢 Sung/Poggio、Rowley/Baluja/Kanade；本项目曾用30图校准，已偏离纯测试用途，不能再宣称这批数据独立。派生框未审定，详见[评价协议](../docs/mit_cmu_protocol.md)。
3. INRIA Person：参考[原始项目入口](https://pascal.inrialpes.fr/data/human/)，引用 Dalal and Triggs, Histograms of Oriented Gradients for Human Detection, CVPR 2005。当前既有数据由负责人提供，原下载 URL 和压缩包校验尚未提供，本次网络工具也无法确认原站可访问。按上述目录保留 Train/neg（原型仅使用该部分挖掘背景），固定复现脚本按文件名族选择36组，24张挖掘、12张背景验证；需人工确认不存在人脸，不把行人负图等同于已认证无脸图。没有许可依据自动再分发数据。

```powershell
.venv/Scripts/python.exe scripts/prepare_mit_cmu.py --raw data/raw/mit_cmu --output data/processed/mit_cmu
```

执行 scripts/run_haar_prototype.py prepare 前须全部数据齐备；命令、固定选择规则及预算见[自研说明](../docs/python_haar.md)。输出目录必须不存在，数据准备不修改原图。CBCL 缺身份信息，像素去重不能保证身份隔离；历史 test 数据多次暴露，只能作为开发/回归数据。本次未下载或训练真实数据。

通用 CLI train 只要求自己准备的合法正脸裁剪和无人脸背景 PGM；不强制使用上述数据。评价 manifest 路径相对文件，见自研说明；8位 P2/P5 是独立核心支持的格式，视频入口仍使用 OpenCV。

## 可选 VOC 联调

保留 VOC2007 抽样/预览/幻灯片工具，供输入流程测试。人工将 VOCtrainval_06-Nov-2007.tar 放入 data/raw，运行 scripts/prepare_voc2007_sample.py，再运行 preview_voc2007_sample.py 和 make_sample_video.py。默认样本目录 data/samples/voc2007，输出必须新建。来源为[PASCAL VOC2007](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/)，引用 Everingham et al., VOC2007 Results。原图可能来自 Flickr，权利以原图为准。VOC 一基包含框转换为内部零基半开框；它是联调样本，不表示系统支持所有 VOC 类别。未提供样本时可选 sample 测试会跳过。
