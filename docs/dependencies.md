# 第三方来源与使用范围

当前基线：CPython 3.11–3.13（实际验证 3.13.18/Windows），构建后端 setuptools 80.9.0。
`pyproject.toml` 固定直接依赖，`requirements-dev.lock` 同时固定当前开发环境的传递依赖。
升级时重新解析并测试，不要求成员安装深度学习、机器学习或 Web 框架。

| 库 | 固定版本 | 来源 | 许可证 | 本项目使用 |
|---|---|---|---|---|
| NumPy | 2.2.6 | https://github.com/numpy/numpy | BSD-3-Clause；wheel 附带依赖条款见其 LICENSE | 图像数组、类型与测试数据 |
| opencv-python | 4.12.0.88（OpenCV 4.12.0） | https://github.com/opencv/opencv-python 、https://github.com/opencv/opencv | Python 打包层 MIT，OpenCV Apache-2.0，二进制第三方组件另有条款 | sources 解码、GaussianBlur、绘图、图片/视频编码和简单窗口 |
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
当前无模型文件、模型训练和真实检测第三方实现；未来接入时须补充模型来源及授权。
数据来源和引用另见 `data/README.md`。本仓库自身许可证沿用原状态：尚未确定。
