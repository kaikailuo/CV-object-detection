# Vue 展示应用与 Python 服务适配

## 架构位置

本次新增根目录 `App/`，与 `src/`、`tests/`、`scripts/`、`docs/`、`data/` 并列。
`App/src/` 只属于 Vue；仓库原 `src/cv_object_detection/` 继续作为 Python 包。
前端根组件 `App.vue` 不放在 Python 的 `src/` 中。没有搬迁既有算法文件或实验目录。

```text
CV-object-detection/
  App/                         Vue 前端工程与独立 npm 锁文件
  src/cv_object_detection/
    web/                       HTTP 边界、任务生命周期、结果序列化
      app.py                   上传/任务/回看/下载接口和静态资源托管
      service.py               单任务工作线程、持久化、最新帧替换
      live.py                  检测线程到事件流的单帧缓冲与唤醒
      schemas.py               请求参数及数值约束
      __main__.py              本地服务入口
    system.py                  复用已有检测器与后处理装配
    pipeline/                  复用既有顺序处理流程
    detection/                 既有第三方和自研组件，未改动
  tests/unit/test_web_app.py    HTTP 与真实 OpenCV 链路测试
  scripts/start_app.ps1         Windows 本地安装/构建/启动入口
  data/processed/web_app/       本地运行数据，忽略提交
    uploads/<upload_id>/        源视频及 upload.json
    runs/<task_id>/             run.json、frames.jsonl、可选 MP4、最终截图
```

Vue 只消费服务输出，服务通过 `build_detection_system()` 装配后调用
`PipelineRunner.run(on_result=...)`，不复制检测算法，不修改核心数据协议。
现有 CLI 仍可在未安装 Web 可选依赖时使用。Web 依赖组由 FastAPI（HTTP）、
Uvicorn（本地 ASGI 服务）、python-multipart（上传解析）组成；httpx 仅供接口测试。
完整固定版本见 `requirements-web.lock`，各包使用范围与许可证以对应发行包为准。

## 请求与结果

| 接口 | 用途 |
|---|---|
| GET `/api/health` | 连接状态 |
| GET `/api/capabilities` | 校验行人预设资源、运行环境 |
| POST `/api/uploads` | multipart 视频上传，返回输入身份与基本信息 |
| GET/POST `/api/tasks` | 任务列表 / 新建检测 |
| GET `/api/tasks/{id}` | 任务状态及配置 |
| GET `/api/tasks/{id}/events` | SSE 实时推送状态和检测帧，结束后关闭 |
| GET `/api/tasks/{id}/live?after=N` | 保留的单次查询接口；工作台不再轮询 |
| POST `/api/tasks/{id}/stop` | 请求停止，当前帧后释放资源 |
| GET `/api/tasks/{id}/frames/{index}` | 结束后按原始帧号回看 |
| GET `/api/tasks/{id}/files/{name}` | 白名单结果文件下载 |

工作台用浏览器原生 EventSource 订阅服务端事件流（SSE）。检测完成一帧后唤醒订阅者，
由 HTTP 服务立即发送新结果，不再按 500 ms 轮询。每个包同时包含 task_id、frame_index、
原图宽高、原图 JPEG、检测结果和 timings_seconds，避免图像与结果错位。
检测工作线程不等待网络发送或浏览器绘制；每个订阅者的应用缓冲和待调度唤醒均最多一个，
慢客户端的新帧替换尚未发送的旧帧。浏览器同样最多解码一张图，另保留一张最新待解码帧，
使用 requestAnimationFrame 调度，并在图像绘制后更新当前帧统计和检测列表。

画面工具栏单独显示最近两秒 Canvas 新帧绘制频率，不等于算法 FPS 或物理显示设备刷新率。
断线后浏览器自动重连；重连立即获得最新结果。切换离开工作台时取消订阅，检测任务继续；
返回工作台时重新订阅。停止、正常结束和失败均推送最终状态；连接释放时清理订阅。
实现复用现有 FastAPI/Starlette StreamingResponse，无新增依赖。
JPEG 超过 1280 像素宽时仅缩小预览编码；Canvas 按原图尺寸映射，检测框仍是原图坐标。

检测结果继承核心的零基、左上角原点、像素单位、半开 `xyxy` 协议。
`score`、`score_type`、`detector_id` 原样保留。人脸和行人框分开统计，
不计算跨帧独立人数，也不将两类框数相加称为人数。

同一时刻只接受一个任务，检测器仍按既有流程顺序运行；单工作线程使 HTTP 控制可响应，
不引入检测器并发。停止通过 Renderer 返回 False 使用原 Runner 的资源清理机制。
服务关闭时请求停止；重新启动时将未完成记录标为 interrupted。运行中约每两秒保存
进度，最终状态仅在编码器关闭和结果文件保存后发布。任务结束后再允许下载 JSONL/视频。

逐帧回看顺序解码源视频到指定帧，避免压缩视频不精确 seek 造成框与图错位；
历史 JSONL 顺序查找，因此长视频高帧号回看有延迟。未建立额外帧缓存或并行解码系统。

## 配置与计时

默认人脸沿用 OpenCV Default 及项目现有门限。行人默认选择 V1b，缺资源明确禁用，
不静默降级；用户可以显式选择基线。Python Haar 模型和离线输入放大候选未在界面开放。
开启公共高斯滤波时作用于启用的检测器，默认关闭。参数只在任务创建时生效。

单帧 FPS = 1 / processing，仅反映采集后到后处理结束。主循环平均吞吐包含采集、
处理、渲染/编码、JPEG 预览和记录回调，不含初始化与关闭，也不含浏览器显示和传感器采样。
timings 中 detection 与 detector:* 是父子项，不重复相加。P95 使用本次全部已处理帧的
processing 耗时。源标称帧率及录像编码帧率独立于上述指标。

实验页要求输入 SHA-256 相同才联动帧号。仍应核对运行环境、模型、预处理、帧数、
输出选项和重复测量；两次运行不能自动解释为严格效率基准。未接入标注评价，
不生成准确率、Precision、Recall 或 F1。课程文献数字不填入运行指标。

## 当前限制

- 仅本机使用，默认监听 127.0.0.1，没有登录、多用户隔离或公网部署。
- 摄像头为后端电脑硬件，不是浏览器 getUserMedia；真实设备仍需实机验证。
- 本地视频用逐帧回看；带框 MP4 供下载，未承诺浏览器原生播放兼容性。
- 摄像头只保留最终预览、逐帧元数据及可选带框录像，未保存原始摄像头流供回看。
- 摄像头读取受设备驱动影响，停止在读取和当前帧返回后生效。
- 上传单文件上限 512 MB，没有自动清理历史视频；数据保存在本机，不进入 Git。
- 工作台按检测完成推送最新结果；慢客户端可能跳过中间帧，完整结果仍保存到 JSONL。
  JPEG 编码仍在结果回调中执行；没有实时音频、媒体时钟同步播放或浏览器端视频采集。

启动、开发和构建方式见 [`../App/README.md`](../App/README.md)。

## 本次验证记录（2026-12-05）

- `npm run build --prefix App`：Vue/TypeScript 类型检查和 Vite 生产构建通过。
- `.venv/Scripts/python.exe -m pytest tests/unit -q`：154 passed、4 skipped。
  其中新增 7 项 HTTP 测试覆盖真实 OpenCV 联合检测、上传校验、资源缺失、
  同时运行冲突、停止释放、失败上报、重启恢复和静态前端托管。
  测试环境另有 Starlette/AnyIO 的弃用提示，不影响通过结果。
- `.venv/Scripts/python.exe -m ruff check src/cv_object_detection/web tests/unit/test_web_app.py`：通过。
- `.venv/Scripts/python.exe -m pip check`、`git diff --check`：通过。
- PowerShell Parser 检查 `scripts/start_app.ps1`：无语法错误。
- 浏览器操作验证：上传、显式选择可用基线、联合/人脸两次检测、实际检测框与评分、
  性能详情、记录回看及下一帧、输入哈希校验及双画面同步下一帧。
- 响应式检查：390 px 工作台及 320 px 四个页面未产生页面级水平溢出；
  宽表格在自己的容器内横向滚动。最终构建浏览器错误日志为空。

浏览器联调输入由现有 MIT+CMU `images.tar` 中的 `test/aerosmith-double.gif`
重复组成 24 帧、392×272、12 FPS 的 MJPG 视频；这是工程流程检查，
不是连续自然视频性能基准、行人精度试验或独立人脸泛化测试。
初次联调时本机 V1b 标定资源缺失，已验证禁用提示及不自动降级行为；当时检测显式选 baseline。
随后已接入负责人提供的真实检查点，V1b、V3、V4、V5 均已通过资源及链路检查，
当前服务能力接口已全部返回可用，见 [检查点接入记录](pedestrian_checkpoints_import_20261205.md)。
摄像头仅有测试替身的生命周期验证，真实硬件未实测。

## 实时预览修正验证（2026-12-05）

移除了初版工作台固定 500 ms 轮询，改为上述结果完成通知。核心 Pipeline、检测器参数和
默认录像选项未改变。新增慢消费者合并、跨线程通知、连接关闭/取消等待、HTTP 实时到达、
断开预览后检测继续，以及终态和失败推送检查。

```powershell
.venv/Scripts/python.exe -m pytest tests/unit/test_web_app.py tests/unit/test_web_live.py tests/integration/test_web_stream.py tests/integration/test_system.py -q
npm run build --prefix App
```

执行结果为 **47 passed、1 skipped**，前端类型检查和生产构建通过。
真实本机 HTTP 测试在任务运行期间已收到多帧；断开连接后订阅清理，检测继续推进。

独立验证目录 `data/processed/web_stream_validation/20261205_push_01/` 保留运行产物，
`HTTP_DELIVERY.json` 记录一次 392×272、24 帧、Default Haar + V1b、开启录像的到达观察：
24 帧全部收到，相邻独立帧平均到达间隔约 38.58 ms（约 25.92 帧/秒）。
这是本机 HTTP 交付观察，不含浏览器绘制，也不是摄像头或端到端性能。

浏览器另用 640×444 的带输入帧号测试视频运行相同联合配置，观察到画面刷新约 9–10 FPS，
帧号随检测推进；切换页面后恢复最新帧，停止时停在第254帧，对应255个已处理帧，
控制台未观察到错误。测试视频均来自重复的 MIT+CMU 图片，不能据此推导自然视频精度，
不将两种不同分辨率的观察值直接比较。验证未改动或停止用户的 8000 端口服务。

协议参考：[MDN 的 SSE 说明](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events)。

后续历史命令行与当前网页帧率的核对、同输入配对和线程设置对照，
见[帧率诊断记录](web_cli_fps_diagnosis_20261205.md)；不将测试视频刷新率作为摄像头验收结论。
