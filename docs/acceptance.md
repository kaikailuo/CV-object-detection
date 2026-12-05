# 交付验收记录（2026-12-05）

## 原代码回归

基线 main@6c417adcb8be324b8e3e83b85ef12ae841131ec9；git fetch origin main 后 main 与 origin/main 一致。Haar 审查收尾包含特征数量说明、来源角色隔离、底层尺寸契约修复；已提交，无待提交源码。原工作区仅有未跟踪原始 MP4，保持不动。

原工作区实际执行（先设置 TEMP/TMP 为仓库内 .tmp/submission-baseline-temp）：

```powershell
.venv/Scripts/python.exe -m pytest -q --basetemp .tmp/submission-baseline-pytest
.venv/Scripts/python.exe -m ruff check src scripts tests
.venv/Scripts/python.exe -m ruff format --check src scripts tests
```

结果 230 passed、1 skipped（8.71s），Ruff check 通过；原格式检查有19个文件待格式化。第一次未指定仓库内临时目录的执行出现81个权限相关 setup errors（147 passed、1 skipped、2 deselected）；调整测试临时目录后完整重跑通过，没有用跳过来规避失败。原源码未修改。

## 独立干净目录和安装

将 submission 的交付文件复制到仓库内独立 .tmp/submission-clean，不复制 .git、旧数据、虚拟环境、缓存和历史产物。该目录自身无 Git；保留必要标定、候选、PLAN，并新建虚拟环境。所有源码测试均来自该目录，生产模块进一步验证从其 site-packages 导入，未借用 main 包或 PYTHONPATH。

环境：Windows 11（10.0.26200）、CPython 3.13.18、NumPy 2.2.6、OpenCV 4.12.0（wheel 4.12.0.88）、pytest 8.4.2、Ruff 0.14.6。使用原解释器建立新 venv；ensurepip 在此沙箱失败，改由已有 pip --python 引导。沙箱网络先失败，获自动审查允许的网络执行后安装锁定依赖成功，没有增加或升级依赖。

实际安装命令（bootstrap-python 表示已有、具备 pip 的解释器；临时目录均在干净目录内）：

```text
bootstrap-python -m venv .venv
bootstrap-python -m pip --python .venv/Scripts/python.exe install setuptools==80.9.0
bootstrap-python -m pip --python .venv/Scripts/python.exe install --no-build-isolation -r requirements-dev.lock
bootstrap-python -m pip --python .venv/Scripts/python.exe install --no-build-isolation --no-deps .
bootstrap-python -m pip --python .venv/Scripts/python.exe check
```

最后一轮为普通非 editable 安装，构建 wheel 并安装成功；pip check 无缺失依赖。轮子只用于验证包安装，不是课程最终 ZIP。完整源交付仍需保留根目录 data/ 资源；wheel 本身不包含这些模型资源。

## 1. Python 导入与静态检查

普通安装后逐一导入43个模块（不导入会启动CLI的 __main__），全部成功。执行：

```powershell
.venv/Scripts/python.exe -m pytest -q -rs --basetemp .tmp/pytest-installed
.venv/Scripts/python.exe -m ruff check src scripts tests
.venv/Scripts/python.exe -m ruff format --check src scripts tests
.venv/Scripts/python.exe -m compileall -q src scripts
```

最终205 passed、4 skipped；Ruff check、format check 和 compileall 通过。四项跳过：VOC可选样本两个、可选V4额外模型两个。它们不属于正式V1b运行必需资源。七个研究专属测试文件随研究脚本移出交付，相关原测试已在整理前完整执行；保留正式系统/核心自研测试，新增两个交付准备测试。日志见 evidence/pytest.log、ruff.log、format.log。

## 2. 正式人脸入口

干净目录执行 scripts/check_submission.py --output .tmp/acceptance-final，通过真实 CLI 使用 wheel 自带 Default XML，三帧合成视频处理完成；模型哈希与冻结值一致。额外使用已有真实视频前3帧（320×180）及两张开发图片幻灯片（640×480），face模式均完成。幻灯片合计1个人脸框，非精度评价。

## 3. 正式行人入口

同一自检默认选择 V1b，实际读取纳入分支的标定 NPZ；内置 People SVM 哈希与既有记录一致。合成与真实短片均输出3帧。两图幻灯片输出6个person框，其中有重复检出，不能当作6个人或成功率。

## 4. 联合入口

自检和额外真实输入均以 --mode both 执行完成。两图幻灯片同时输出1个face框和6个person框；已目视查看两张渲染帧，标签和框确实绘出，仍存在重复框及文字重叠，不修改算法冻结配置。

## 5. 读取、渲染与输出

自检输入160×128、3帧、MJPG 5fps，四种运行（含自研适配器）均生成3张JPEG、3行JSONL和可重新解码的3帧MP4。真实短片从原未跟踪MP4只读前3帧，缩至320×180；console入口 cv-detect.exe 三种模式均完成，MP4重新读取各3帧。播放率与处理速率分离，无精度或性能测量结论。主报告和命令见 evidence/flow.json、real_video.json、positive_slideshow.json；详细视频和逐次run日志保留在本地干净目录 .tmp/。

## 6. 自研模型加载和推理

随附候选JSON哈希、文件大小均符合 resources.json；-S独立CLI加载候选并检测合成PGM，系统Python后端实际处理并编码3帧；两者均成功。适配器、分数组、生命周期和坐标协议由保留回归测试核查。缺失JSON、XML与标定文件分别返回2并提示具体缺失文件，完整命令在 flow.json。

## 7. 合成轻量训练

自检执行 -S ...haar demo，实际生成已有合成图样、训练、保存、重载、检测、绘制、评价；另显式 --profile smoke train，再 evaluate 通过。回归测试继续覆盖验证校准、HNM、多进程和两级训练。不重训真实候选；合成指标不解释为人脸精度。

## 8. 数据准备、训练入口与配置一致性

新增合成准备测试使用临时CBCL PGM、MIT+CMU格式清单和36张合成背景，实际运行 prepare：30图校准、1图开发评价、24张挖掘背景，输出PLAN/SPLIT及PGM均存在；无.git时版本元数据为null，源码导出可用。新增候选测试从PLAN构造TrainConfig，生成的2056个特征与模型逐项相等，6级/384个弱分类器核对通过。所有11个保留脚本 --help 通过；不代表已执行需要真实数据/原生编译器的完整实验。

## 9. 引用、资源、路径与依赖

所有本地Markdown链接检查通过；资源哈希和.gitignore放行规则检查通过；生产依赖及锁文件相对main逐字节不变；运行源码未发现开发者机器绝对路径，候选JSON亦无绝对路径值。src与main AST一致，仅NMS模块说明文字变化，其他差异为格式；机器记录见 evidence/source_audit.json。两处离线脚本只调整可选Git元数据以支持无Git源码导出，没有改算法。运行记录会写实际绝对资源路径，仅作本次追溯，不是运行前置条件。

## 10. README 命令

正式三种模式、Python后端、demo、显式smoke train、候选detect、evaluate均通过自检实际运行，完整argv在 flow.json；普通安装及console入口另经实际验证。所有输出均使用新目录。README中的摄像头/--display命令因无硬件交互条件未执行；真实候选重训命令仅通过入口/配置/合成准备及核心测试核查，不执行真实训练；这些均明确列为边界，不宣称全量真实复现。

## Git实际导出复核

最终从submission索引执行 git checkout-index --all --prefix=<新目录>/，未生成压缩包。导出目录无.git、123个文件与file_inventory.json逐项一致，三个资源的实际字节哈希均与resources.json相同。使用独立干净环境解释器运行导出目录 scripts/check_submission.py --output .tmp/export-acceptance，再次通过全部自检。候选模型/PLAN保留原CRLF，以 -text whitespace=cr-at-eol 属性防止哈希变化；最终 git diff --check main 返回0。

## 未覆盖条件

摄像头、桌面窗口、持续弱光和原始高分辨率长视频未验收；不新增25FPS达标结论。MIT+CMU框未审定，旧数据不是新的独立测试；自研高误检保留。标定文件原训练执行证据及数据衍生资源公开分发许可未完全确认；CBCL镜像及INRIA原站当前可访问性未获验证。上述不阻断已完成的本地工程流程，不等于可直接公开发布或正式交付。
