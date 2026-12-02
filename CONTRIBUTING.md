# 协作开发约定

先阅读 `AGENTS.md`、`docs/PROJECT_SPEC_V1.md` 与 `docs/module_contracts.md`。
现已扩展 OpenCV Haar 人脸基线及可选 IPOL 子进程适配器；禁止深度学习。
DummyDetector 继续用于测试；人脸数据、构建与评价步骤见 `docs/face_baseline.md`。

- Python 包、文件、函数和变量采用英文 `snake_case`，类采用 `PascalCase`。
  公共协议使用类型标注；文档优先解释坐标、评分、资源所有权和设计理由。
- 每个任务先确定模块边界和涉及文件。视频源不做检测，检测器不绘图，
  Renderer 只消费 FrameResult。第三方实现通过适配器接入；自研替换须明确授权。
- 改动 `core/models.py` 或各模块公共接口前，在共享任务记录/讨论中提出字段、
  语义、调用方影响和迁移方案，约定由一人修改接口并合入；其他成员先基于已冻结
  契约开发模块和测试，避免同时编辑核心接口。签名与坐标语义不能私下更改。
- 用小分支、小提交或小 PR 交付单一职责。开始前查看 Git 状态，保留他人未提交内容，
  不顺手格式化无关文件，不提交 `.venv`、缓存、图片、视频、模型或原始数据。
- 公共结构、坐标变换、调度、后处理和处理流程需有可重复测试。
  测试默认使用合成图片、手写 XML 和临时短视频，不依赖完整 VOC。
  `sample` 标记的测试只检查 30 张抽样结果，未准备样本时跳过。
- 新依赖先解释用途、来源和许可证，同步更新 `pyproject.toml`、
  `requirements-dev.lock` 和 `docs/dependencies.md`；不要无关升级。

提交前在项目根目录执行（使用当前虚拟环境的 Python）：

```powershell
python -m ruff check src scripts tests
python -m ruff format --check src scripts tests
python -m pytest
git diff --check
git status --short
```

只在本机检查实际通过后记录结果；涉及数据/流程时再运行对应抽样、预览或 Demo。
仓库使用 `main` 作为初始主分支，提交前确认上述 Git 检查没有包含数据或临时产物。
文档和提交说明区分第三方 API、自编工程封装、合成输出与真实算法实验。
