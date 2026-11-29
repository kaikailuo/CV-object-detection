# 基础仓库交付验证记录

日期：2026-11-30（Asia/Shanghai）。不涉及模型训练或完整数据集实验。
环境：Windows 11 10.0.26200，x86_64；CPU 标识 Intel64 Family 6 Model 204 Stepping 2；
CPython 3.13.18、NumPy 2.2.6、OpenCV 4.12.0、pytest 8.4.2、Ruff 0.14.6。
未在其他 Python 小版本、OS、实体摄像头或交互窗口上实机验证。

## 安装与自动化检查

依赖在项目 `.venv` 中安装；环境的 ensurepip 首次失败后，使用全局 pip 的
`--python .venv/Scripts/python.exe` 入口安装，随后补齐了虚拟环境 pip。
受执行沙箱临时目录权限影响，安装/pytest 使用了项目内 `.tmp`，它被 Git 忽略。
普通本机使用 README 中的标准安装命令即可。

实际执行的最终检查（省略解释用的环境信息读取命令）：

```powershell
$env:TEMP = Join-Path (Get-Location) '.tmp'
$env:TMP = $env:TEMP
.venv/Scripts/python.exe -m pip install --no-index --no-build-isolation -r requirements-dev.lock
.venv/Scripts/python.exe -m pip check
.venv/Scripts/python.exe -m pytest --basetemp=.tmp/pytest
.venv/Scripts/python.exe -m pytest -m 'not sample' --basetemp=.tmp/pytest-no-data
.venv/Scripts/python.exe -m ruff check src scripts tests
.venv/Scripts/python.exe -m ruff format --check src scripts tests
```

- 固定依赖的离线可编辑重装成功，`pip check` 未发现依赖冲突。
- 全部测试：**34 passed**，含只读取抽样结果的真实数据集检查。
- 排除真实样本测试：**33 passed, 1 deselected**，不需要完整 VOC 或抽样图片。
- Ruff 检查和格式检查通过。
- 测试覆盖坐标/分数/图像约定、整数和小数 VOC 框、非目标类别/flags/parts 保留、
  注册/启停/多类/多检测器汇总、输入隔离与公共处理绕过、部分加载清理、
  真实短视频编解码与输出、各阶段异常清理、停止请求、重复运行和模拟摄像头。

基础架构交付时目录尚无 `.git`；随后根据负责人要求初始化为 `main` 分支，
并在首次提交前补做 Git 差异空白检查及数据、环境、缓存的忽略规则检查。

## 真实样本与最小流程

已执行：

```powershell
.venv/Scripts/python.exe scripts/prepare_voc2007_sample.py
.venv/Scripts/python.exe scripts/preview_voc2007_sample.py
.venv/Scripts/python.exe scripts/make_sample_video.py
.venv/Scripts/python.exe -m cv_object_detection.demo --video data/processed/sample_slideshow.avi --max-frames 6
.venv/Scripts/python.exe scripts/prepare_voc2007_sample.py --output .tmp/voc-repro
.venv/Scripts/python.exe -m cv_object_detection.demo --video data/processed/sample_slideshow.avi --max-frames 6 --blur-kernel 3 --output data/processed/dummy_demo_blur
```

本地 tar 大小 460032000 字节，SHA256：
`7d8cd951101b0957ddfd7a530bdc8a94f06121cfc1e511bb5937e973020c7508`。
仅提取 30 张 JPEG 与 30 份完整 XML，共 14 类、126 个顶层目标。
按类轮询配额为 person/car/bicycle/bus/dog/cat 各 4 张、chair/bottle 各 3 张；
实际一图多类的数量见 `data/README.md` 和生成的 manifest。
同一输入与种子在 `.tmp/voc-repro` 重复抽样，其 manifest 和全部 JPEG/XML
与第一次输出逐字节一致。

初次读取真实 XML 时发现人体部件框可包含小数，已改为保留浮点坐标并增加回归测试。
没有舍弃失败图片或删除原始标注以绕开解析问题。
已生成 6 张 GT 预览；人工查看了 GT 和 Dummy 输出，框及类别可见，两种输出用途明确区分。
拥挤图像上的文字可能重叠，当前仅提供基础绘制。

样本幻灯片输入：6 帧，MJPG AVI，640×480，5 FPS；原图在生成视频时直接缩放。
它仅验证输入/处理/输出，不用于与原图 Ground Truth 计算精度。
默认无公共预处理与显式 GaussianBlur(3) 两种 Demo 均完成六帧并关闭源。
CLI 输出各阶段平均毫秒和主循环吞吐；FrameResult 提供逐帧原始计时。

启用 blur 的一次短流程观测：采集 1.446 ms/帧、公共预处理 1.438 ms/帧、
检测调度 0.258 ms/帧、后处理 0.003 ms/帧、渲染与写盘 2.137 ms/帧，
总计 5.369 ms/帧，循环吞吐 185.78 FPS。Dummy 不执行真实检测，
六帧运行包含短期缓存和初始化效应；这些数字不是算法性能基准或实时达标结论。
计时范围和父子阶段关系见 `module_contracts.md`。

## 当前目录树

下方列出交付文件；省略 `.venv`、`.tmp`、缓存及构建元数据。
data 中的原包和生成产物只存在本地，均不应提交。

```text
CV-object-detection/
├── data/
│   ├── processed/
│   │   └── [local data and generated files; ignored]
│   ├── raw/
│   │   └── [local data and generated files; ignored]
│   ├── samples/
│   │   └── [local data and generated files; ignored]
│   └── README.md
├── docs/
│   ├── architecture.md
│   ├── dependencies.md
│   ├── module_contracts.md
│   ├── PROJECT_SPEC_V1.md
│   └── validation.md
├── scripts/
│   ├── make_sample_video.py
│   ├── prepare_voc2007_sample.py
│   └── preview_voc2007_sample.py
├── src/
│   └── cv_object_detection/
│       ├── core/
│       │   ├── __init__.py
│       │   └── models.py
│       ├── datasets/
│       │   ├── __init__.py
│       │   ├── sampling.py
│       │   └── voc.py
│       ├── detection/
│       │   ├── custom/
│       │   │   └── README.md
│       │   ├── __init__.py
│       │   ├── base.py
│       │   ├── dummy.py
│       │   └── manager.py
│       ├── pipeline/
│       │   ├── __init__.py
│       │   └── runner.py
│       ├── postprocessing/
│       │   ├── __init__.py
│       │   └── results.py
│       ├── preprocessing/
│       │   ├── custom/
│       │   │   └── README.md
│       │   ├── third_party/
│       │   │   ├── __init__.py
│       │   │   └── gaussian.py
│       │   ├── __init__.py
│       │   └── base.py
│       ├── sources/
│       │   ├── __init__.py
│       │   ├── base.py
│       │   ├── frame_capture.py
│       │   └── opencv_source.py
│       ├── visualization/
│       │   ├── __init__.py
│       │   ├── base.py
│       │   └── opencv_renderer.py
│       ├── __init__.py
│       └── demo.py
├── tests/
│   ├── fixtures/
│   │   └── synthetic_voc.xml
│   ├── integration/
│   │   ├── test_pipeline.py
│   │   └── test_sample.py
│   ├── unit/
│   │   ├── test_detection.py
│   │   ├── test_models_voc.py
│   │   ├── test_preprocessing_rendering.py
│   │   └── test_video_source.py
│   └── conftest.py
├── .gitattributes
├── .gitignore
├── AGENTS.md
├── CONTRIBUTING.md
├── pyproject.toml
├── README.md
└── requirements-dev.lock
```
