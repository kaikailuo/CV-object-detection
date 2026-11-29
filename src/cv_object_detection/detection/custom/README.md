此处仅预留未来获准的自研检测器位置，当前没有算法实现。
获准后遵循 `detection.base.Detector`，不得让 Pipeline 或展示层依赖具体实现。
第三方适配器放在独立的 `detection/third_party/`（接入时再建立），
记录库版本、模型来源、许可证和坐标/分数语义。DummyDetector 仅为测试设施。
