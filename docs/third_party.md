# 第三方、资源与许可

| 依赖 | 固定版本 | 许可及实际用途 |
|---|---|---|
| NumPy |2.2.6|BSD-3-Clause；图像数组与数值接口 |
| opencv-python |4.12.0.88（OpenCV 4.12.0）|打包层 MIT、OpenCV Apache-2.0；解码、Haar/HOG-SVM、预处理、绘制、视频编码和窗口；二进制组件各自条款随 wheel 保留 |
| setuptools |80.9.0|MIT；安装构建 |
| pytest / Ruff |8.4.2 / 0.14.6|MIT；开发测试和静态检查 |

[NumPy](https://github.com/numpy/numpy)、[opencv-python](https://github.com/opencv/opencv-python)、[OpenCV 4.12](https://github.com/opencv/opencv/tree/4.12.0)为上游来源。开发传递依赖版本见 requirements-dev.lock，实际许可证以对应 wheel 的 LICENSE/NOTICE 为准。项目自身许可未定，不将第三方内容重新许可。

## 正式运行资源

- 人脸 XML 从 cv2.data.haarcascades 加载。固定 wheel 的 Default XML SHA256 为 0f7d4527844eb514d4a4948e822da90fbb16a34a0bbbbc6adc6498747a5aafb0；[模型源码与文件头](https://github.com/opencv/opencv/blob/4.12.0/data/haarcascades/haarcascade_frontalface_default.xml)声明 Rainer Lienhart 创建及 Intel Open Source Computer Vision Library 许可。通过固定 wheel 获取，不另复制 XML；Alt 为可选第三方模型，不承接 Default 分数过滤。
- 行人 SVM 来自 cv2.HOGDescriptor_getDefaultPeopleDetector()，float32 向量 SHA256 为 cb2198952eaa5bc7e43d950b9f2aa1966528063c7295c7262133e7fa0d3d564c。不是本项目训练的 SVM。
- train_box_calibration.npz 从组员提供的原 processed.zip 恢复，SHA256 与冻结记录一致。四个既有边距分别为左右 0.2094999998807907、上 0.07970000058412552、下 0.12520000338554382，未修改。提供方记录为 INRIA Train 标定；原训练执行链证据尚不完整，不能将记录当作独立重放证明。它是组内标定产物，不是第三方预训练 SVM；仅在本地待审分支保留，公开再分发授权仍待负责人核实。
- 自研 candidate/model.json 为本项目训练，保留完整原字节和来源元数据；不包含原始图片。候选基于 CBCL、MIT+CMU、INRIA，数据条款及衍生模型可分发范围仍需负责人核实。PLAN.json 是原固定预算与环境记录。两个资源均未因此获准公开发布。

精确文件大小、SHA256 和本地归档来源见 resources.json。默认标定缺失会提示路径；其他行人研究预设需要额外 NPZ（inria_hnm_linear_svm.npz、V4 另需 inria_stage2_multifeature_svm.npz），不随交付提供，不自动回落。正式 V1b 不需要这些权重。

## 可选离线参考

IPOL Wang 2014/104 是后续独立学术实现，源码 GPL-3.0-or-later；Eigen 3.2.1 主要 MPL-2.0，libpng 及其组件各自条款。保留 build_ipol.py、IPOLFaceDetector 和固定人脸评价入口，供已有档案对照；未分发第三方源码、模型或二进制。它们不是正式运行或自研原型的依赖，本次未构建 IPOL。工具参数须显式提供上游归档、编译器及 libpng，不使用开发者硬编码路径。引用：[IPOL 2014/104](https://www.ipol.im/pub/art/2014/104/)。

DummyDetector 及 demo 为自编测试替身，输出合成框，不能作为真实预测展示。
