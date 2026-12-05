# submission 课程设计交付审查报告

日期：2026-12-05。已完成本轮交付整理与全部当前可执行验收，停在负责人审查点。未开展算法研究、真实模型训练或参数搜索。

## Git 状态及保护

- main 和 origin/main 起点均为 6c417adcb8be324b8e3e83b85ef12ae841131ec9，执行 git fetch origin main 确认。main 指针未变，原工作区未切分支、未改源码；原未跟踪 MP4 保持原样，原始数据、processed.zip、历史模型和实验产物均未删除或覆盖。
- Haar 上轮收尾已在该提交完成：2056/4096特征说明、来源角色隔离、train_stage尺寸契约。没有未提交收尾修改；整理前完整回归通过。
- submission 位于独立 worktree `.tmp/submission`，不占用 main 工作区。分支独立，无远程上游；仅本地提交。准确提交ID可由 `git log main..submission --oneline` 查看。
- 最终Git核查：main仍为6c417ad，与origin/main一致；submission整理提交为0360c47、2255024、de1379b，核查时工作区干净。本段仅补录验收事实，报告补录提交可由git log查看。忽略的本地验证产物保留；未推送、未合并、未改写历史、未删除其他分支，未生成最终课程ZIP。

## 最终文件树与相对 main 变化

最终跟踪文件 123 个：新增 17、移除 105、内容修改 31、内容不变 75。全量逐文件列表在 [file_inventory.json](file_inventory.json)，同时区分新增、删除、修改和不变文件。

```text
.gitattributes / .gitignore / AGENTS.md
README.md / pyproject.toml / requirements-dev.lock
src/cv_object_detection/     完整系统、自研原型、数据与评价模块
scripts/                    11个必要准备、演示、固定复现、离线参考及自检入口
tests/                      核心系统/算法回归（含2项交付准备测试）
data/
  README.md
  processed/pedestrian_models/train_box_calibration.npz
  processed/python_haar/candidate/model.json
  processed/python_haar/candidate/PLAN.json
docs/
  module_contracts.md / mit_cmu_protocol.md / python_haar.md
  third_party.md / resources.json
  acceptance.md / submission_review.md / file_inventory.json
  evidence/                 精简机器记录与最终测试日志
```

保留全部 src Python 模块，没有删除算法实现；Dummy 保留作测试替身，IPOL仅保留适配/构建和离线参考，不提供第三方二进制。移除历史 docs阶段报告、hycdocs及其图片、内部协作文档、审计/诊断/V6/临时实验批处理和7个仅依赖已移除研究脚本的测试文件；旧行人再训练/研究脚本留在main，不影响正式V1b（内置SVM）或完整自研Haar训练。

删除前核查 src/tests 的脚本引用，整理后对全部保留文件做 AST 导入检查，未发现指向移除脚本的导入；正式视频测试要求的 run_face_demo.py 等仍保留。原测试先完整运行，后仅移出研究专属测试。没有把原始本地数据搬进/移出main。

修改主要为面向用户的README、算法/数据/来源文档、必要资源放行规则及代码格式。13个src文件格式整理后AST与main完全相同；NMS模块只改旧内部文档引用，计算AST不变。既有19个待格式化文件已规范。两处离线入口（run_haar_prototype.py、evaluate_face_baseline.py）使Git元数据可选，支持没有.git的源码交付。新增自检和合成准备测试，未改变数学算法或正式参数。

## 正式默认算法与配置

- 人脸：OpenCV 4.12.0 CascadeClassifier + wheel自带 frontalface_default XML，scale=1.1、neighbors=3、minSize=24、灰度、不均衡，level weight>=1.0。它是第三方预训练模型，不是自研训练成果。
- 行人：正式CLI默认v1b，OpenCV内置Default People SVM；stride/padding=8、scale=1.05、hitThreshold=-0.8、group=0、gamma=False；应用原NPZ标定、一次Greedy NMS IoU=0.45、展示score>=0。
- 公共预处理、额外嵌套框抑制默认关闭；同步顺序调度，OpenCV4线程。
- Python工厂仍保留既有baseline缺省值，直接调用API须显式v1b；README已说明，不擅自修改已有配置。正式用户CLI无需了解V0–V5演进。

## 自研算法原型完整性

保留 Haar特征生成/计算、积分图与平方积分图、Discrete AdaBoost、级联训练、验证集阈值校准、HNM、多进程搜索、金字塔滑窗、分组、JSON保存加载、评价与Python适配器，以及固定数据准备/训练脚本。全部核心源码计算AST不变，没有占位替换。

随附候选为6级、384个弱分类器、2056个特征；4096是max_features上限，不是实际数量。README显式给出轻量smoke训练；历史默认opencv-structure为25级参考，完整规模未执行，和当前候选区分。真实候选不承担正式默认任务；已有开发结果是高误检、无全新独立测试，不能夸大。

## 必要资源及可用性

| 资源 | 状态 |
|---|---|
| Haar XML | 通过固定opencv-python wheel可靠安装；哈希在自检中核对 |
| People SVM | wheel内置，无独立下载；记录向量哈希 |
| V1b标定NPZ | 已纳入分支，1320字节，SHA256 3bdd93aa…003b7d，原文件字节不变 |
| 自研候选JSON | 已纳入分支，2814194字节，SHA256 45ca361a…fa210，原文件字节不变 |
| 原型PLAN | 已纳入分支，含固定配置、原环境、来源和数据规模 |
| 真实训练数据 | 不打包，data/README记录目录、来源、原有包哈希和准备方法 |
| V3/V4/V5额外权重 | 不打包，不属于正式V1b所需；选择这些可选预设时明确报错 |

完整资源哈希在 [resources.json](resources.json)。为候选JSON/PLAN添加 -text 属性，避免 Git 换行转换破坏哈希；不仅核对工作区文件，也已核对暂存Git blob和Git实际导出文件。资源不依赖个人绝对路径；模型缺失提示经过实际验证。随附模型不包含原始图片。

## 实际验收命令与结果

详细环境、十项检查、完整命令和边界见 [acceptance.md](acceptance.md)；机器argv及原始日志见 [evidence](evidence/flow.json)。

- 整理前：230 passed、1 skipped；Ruff check通过，19个既有格式问题。首轮临时目录权限失败，仓库内TEMP重跑后通过，未改算法绕过。
- 独立干净源码目录：新虚拟环境安装锁定依赖，再普通wheel安装本项目；pip check通过；生产包从自身site-packages加载，43模块导入通过，全部11脚本 --help通过。
- 最终 `python -m pytest -q -rs --basetemp .tmp/pytest-installed`：205 passed、4 skipped，6.14s；跳过为两个VOC可选样本和两个V4权重测试。
- `python -m ruff check src scripts tests`、`python -m ruff format --check src scripts tests`、`python -m compileall -q src scripts`：全部通过，95个Python文件格式符合。
- `python scripts/check_submission.py --output .tmp/acceptance-final`：三种正式模式、自研视频适配、候选加载推理、合成demo、显式smoke训练、评价、缺失资源错误提示全部通过；四路各3帧输出可解码。
- 真实现有视频首3帧缩为320×180，以安装后的cv-detect.exe运行face/pedestrian/both均成功；不包含精度或实时性结论。
- 两张开发图构造640×480两帧幻灯片：face1框、person6框，联合均产生；目视渲染验证通过，仍有重复行人框和文字重叠，保持原配置。
- 合成数据准备测试在无Git目录实际运行prepare；模型特征与PLAN逐项相同；本地Markdown链接、删后导入、绝对路径字面量、依赖不变与资源哈希检查均通过。

最终还执行 git checkout-index 将已提交树导出至新的无Git目录 .tmp/submission-export，逐文件清单与123个跟踪文件完全一致，三个必要资源哈希一致；使用干净环境解释器运行导出目录的 scripts/check_submission.py --output .tmp/export-acceptance，全部流程再次通过。最终 git diff --check main 返回0。

## 尚未解决的问题

1. 摄像头与窗口交互、持续弱光和原分辨率长视频未验收；本次无硬件条件，不宣称已通过。此前复杂街景联合模式未稳定25FPS；本次未性能优化。
2. 组员标定原始Train执行链证据不完整，公开再分发许可尚需核实；自研模型关联数据的衍生模型分发范围也未完全确认。这里只在本地待审分支保留，不进行公开发布。
3. CBCL固定镜像和INRIA原站的当前可访问性未获确认；既有本地原数据保留，不影响正式检测或合成训练，但从零重建历史数据仍可能需负责人提供归档。MIT+CMU原站可访问、准备入口保留；既有部分校准用途偏离其纯测试建议，已披露。
4. 自研高误检、派生GT未审定、无新独立测试，现有结果只能作开发评价；不能由流程测试推导精度达标。当前渲染密集框可能文字重叠，未因此改冻结配置。
5. 课程设计正式报告、演示视频及答辩PPT不属于本次源码整理产物，需负责人按课程提交要求另行确认。项目自身许可证仍未定。

## 是否具备导出最终 ZIP 条件

**技术上已具备从submission导出可安装、可运行源码包的条件**：必要默认资源已进入Git，干净目录安装与可执行流程验收完成，真实训练需要额外数据的边界已写清。**当前不应直接视为已批准的正式最终交付**：需负责人审查本报告，确认资源分发范围、接受硬件/效果限制和其他课程材料完整性后再决定导出。

没有生成最终ZIP、推送submission或合并main。到此停止，等待负责人审查。
