此处仅预留未来获准的自研预处理位置，当前没有算法实现。
公共预处理遵循 `preprocessing.base.Preprocessor`；检测器专属特征和坐标变换留在检测器内。
目前的高斯滤波是 `third_party/gaussian.py` 对 OpenCV API 的可选封装。
