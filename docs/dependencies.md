# 第三方来源与使用范围

当前基线：CPython 3.11–3.13（实际验证 3.13.18/Windows），构建后端 setuptools 80.9.0。
`pyproject.toml` 固定直接依赖，`requirements-dev.lock` 同时固定当前开发环境的传递依赖。
升级时重新解析并测试，不要求成员安装深度学习、机器学习或 Web 框架。

Vue 本地展示应用增加了独立前端依赖和 Python 可选 `web`/`web-test` 依赖组，
见本文末尾；原 CLI 不要求安装 Web 依赖。前述核心基线依赖不变。

| 库 | 固定版本 | 来源 | 许可证 | 本项目使用 |
|---|---|---|---|---|
| NumPy | 2.2.6 | https://github.com/numpy/numpy | BSD-3-Clause；wheel 附带依赖条款见其 LICENSE | 图像数组、类型与测试数据 |
| opencv-python | 4.12.0.88（OpenCV 4.12.0） | https://github.com/opencv/opencv-python 、https://github.com/opencv/opencv | Python 打包层 MIT，OpenCV Apache-2.0，二进制第三方组件另有条款 | 视频/图像、Haar 检测、HOG 特征与内置 SVM 多尺度检测、预处理、编码和窗口 |
| pytest | 8.4.2 | https://github.com/pytest-dev/pytest | MIT | 单元及集成测试 |
| Ruff | 0.14.6 | https://github.com/astral-sh/ruff | MIT | 静态检查、格式化 |
| setuptools | 80.9.0 | https://github.com/pypa/setuptools | MIT | src 包发现、可编辑安装与构建 |

锁定的 pytest 传递依赖：colorama 0.4.6（Windows，BSD-3-Clause）、iniconfig 2.3.1
（MIT）、packaging 26.4（Apache-2.0 OR BSD-2-Clause）、pluggy 1.7.0（MIT）、
Pygments 2.21.0（BSD-2-Clause）。具体条款以安装包内的许可证文件为准。
不复制第三方源码，分发二进制时应保留其附带 notices/许可证。

本项目编写的是数据协议、适配封装、调度、坐标转换、数据准备、渲染组织和测试。
解码、滤波和绘制由上述第三方库完成，不称为自研底层算法。
DummyDetector 是自编测试替身，不是学习模型，也不代表任何检测论文的复现。
成员 A 新增以下第三方检测适配，无新增 Python 依赖，不进行模型训练：

| 来源 | 固定来源/版本 | 使用范围与许可 |
|---|---|---|
| OpenCV Haar XML | opencv-python 4.12.0.88 自带 `haarcascade_frontalface_default.xml` | 模型由 Rainer Lienhart 创建；文件头 Intel Open Source Computer Vision Library 许可需保留，不能只套用 OpenCV 主库许可证；运行时记录 SHA256 |
| Wang IPOL 2014/104 | 官方 `vj_20140328.tar.gz` | 原生检测及嵌入 `Detector.cpp` 模型；源码 GPL-3.0-or-later，io_png 等保留自身声明 |
| Eigen | 官方 3.2.1 归档 | IPOL 原生构建头文件；主要为 MPL-2.0，具体文件以自身头部为准；构建保留 COPYING 文件 |
| libpng | 本机 1.6.39 头文件及 Anaconda DLL | IPOL PNG I/O；libpng 许可证，依赖 zlib 等原生运行库；库文件哈希写入 build.json |
| GCC/G++ | 本机 MSYS2 UCRT64 15.2.0 | 仅原生构建工具，无 OpenMP；实际命令及警告保留 |

IPOL、Eigen、模型和二进制不纳入 Git，构建使用的官方归档与哈希见 `face_baseline.md`
和 `face_validation.md`。本机复用已安装的编译器与 libpng，没有安装系统服务或改动 PATH。
OpenCV 输出原始 levelWeights，不解释成概率。IPOL 适配器不伪造评分。
数据来源和引用另见 `data/README.md`。本仓库自身许可证沿用原状态：尚未确定。

## 行人分支与初步系统集成

HOG-SVM 推理由 OpenCV `HOGDescriptor`、内置 Default/Daimler SVM 或组员训练的
线性权重完成。统一入口使用 Default 基线，保留两种基线配置工厂和训练模型能力。
内置权重随固定 OpenCV wheel 提供，无额外模型下载；入口记录实际 SVM float32 向量哈希。
组员代码负责配置、专属预处理、坐标映射、NMS/加权聚合、传统特征精排以及离线训练/实验组织；
本次系统集成不重写算法、不训练模型、不验证组员文档中的实验数值。

`inria_hnm_linear_svm.npz`、`inria_stage2_multifeature_svm.npz`、
`train_box_calibration.npz` 的预期产出程序是 `scripts/train_inria_hog_svm.py`，
默认目录为 `data/processed/pedestrian_models/`。初步集成时三者缺失；2026-12-05 已从
负责人提供的本地检查点包复制恢复，核验哈希、结构与实际加载，未纳入 Git。
详见 [检查点接入记录](pedestrian_checkpoints_import_20261205.md)。训练版本与许可边界
继续依据原始证据确认，本次加载验证不替代训练过程与精度复核。
系统不会代训、下载不明权重或静默降级。

实时入口和全量测试沿用已锁定的 NumPy/OpenCV/pytest/Ruff，没有新增 Python 依赖。
保留的离线 `train_inria_hog_svm.py` 使用 `scikit-learn`，
`evaluate_pedestrian_experiments.py` 使用 `matplotlib`；两者在当前 `.venv` 均未安装，
且现有锁文件未声明它们。本次未执行训练/完整实验或安装这些包。
后续需由负责人确认原实验环境版本，再单独补充可复现的离线依赖，不能将 `pip check` 通过
解读为这些可选脚本已具备全部运行条件。INRIA 来源及实验主张保留在 `hycdocs/`。

## 本地 Vue 展示应用

完整依赖树分别由根目录 `requirements-web.lock` 和 `App/package-lock.json` 固定。
不复制依赖源码进入仓库；运行模型来源仍由检测模块记录，不由前端库改变。

| 直接依赖 | 固定版本 | 官方来源 | 许可证 | 使用范围 |
|---|---|---|---|---|
| Vue | 3.5.25 | https://github.com/vuejs/core | MIT | 前端组件、响应式状态 |
| Vue Router | 4.6.3 | https://github.com/vuejs/router | MIT | 前端哈希路由 |
| lucide-vue-next | 0.468.0 | https://github.com/lucide-icons/lucide | ISC | Vue 图标组件 |
| Vite | 7.2.2 | https://github.com/vitejs/vite | MIT | 前端开发和生产打包 |
| @vitejs/plugin-vue | 6.0.2 | https://github.com/vitejs/vite-plugin-vue | MIT | Vue SFC 编译接入 |
| TypeScript | 5.9.3 | https://github.com/microsoft/TypeScript | Apache-2.0 | 静态类型检查 |
| vue-tsc | 3.1.5 | https://github.com/vuejs/language-tools | MIT | Vue 组件类型检查 |
| FastAPI | 0.115.12 | https://github.com/fastapi/fastapi | MIT | 本地 HTTP 接口与请求校验 |
| Uvicorn | 0.34.2 | https://github.com/encode/uvicorn | BSD-3-Clause | 本地 ASGI 运行服务 |
| python-multipart | 0.0.20 | https://github.com/Kludex/python-multipart | Apache-2.0 | 上传请求解析 |
| HTTPX | 0.28.1 | https://github.com/encode/httpx | BSD-3-Clause | HTTP 集成测试，不参与检测 |

Python 传递依赖含 Starlette、Pydantic、AnyIO 等，精确版本见锁文件；具体分发条款以
各安装包内许可证及 notices 为准。应用使用系统字体，不依赖远程字体、CDN 或外部检测服务。
