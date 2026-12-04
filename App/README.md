# Vue 检测应用

`App/` 是仓库根目录下独立的 Vue 前端工程。`App/src/App.vue` 是界面根组件，
不是 Python 模块；检测和任务服务在 `../src/cv_object_detection/`。

## 启动

环境：Node.js ≥ 22.12、现有 Python 3.11–3.13 虚拟环境。在仓库根目录运行：

```powershell
# 首次安装；固定版本见两个 lock 文件
.venv/Scripts/python.exe -m pip install -r requirements-web.lock
npm ci --prefix App
npm run build --prefix App
.venv/Scripts/python.exe -m cv_object_detection.web
```

打开 <http://127.0.0.1:8000>。服务仅监听本机，直接托管 `App/dist/`，无需另开 Node 服务。
Windows 可在根目录运行 `./scripts/start_app.ps1 -Install`，后续使用
`./scripts/start_app.ps1`；`-SkipBuild` 复用已构建文件，`-Port 8001` 指定服务端口。

前端开发时分别启动以下两个终端：

```powershell
# 终端 1，仓库根目录
.venv/Scripts/python.exe -m cv_object_detection.web

# 终端 2，仓库根目录
npm run dev --prefix App
```

访问 <http://127.0.0.1:5173>；Vite 将 `/api` 代理到 `127.0.0.1:8000`。
如调整后端端口，应相应修改 `vite.config.ts` 的代理目标。

## 功能

- 工作台：视频上传（最大 512 MB）、后端摄像头、行人/人脸/联合检测，实时预览，
  框/标签/原始分数切换，当前帧目标列表、高亮、截图和全屏。
  画面随检测完成通过 SSE 推送，工具栏独立显示实际绘制频率；慢客户端只保留最新待显示帧。
- 参数抽屉：OpenCV Haar 参数、可用行人预设、可选公共高斯滤波和视频输出开关。
  运行中锁定参数；V1b 等预设缺资源时禁用，必须显式选择其他可用预设。
- 记录：筛选运行、视频逐帧回看、配置/JSONL/带框视频/最终截图下载。
- 对比：同一输入文件哈希下两次运行的同帧画面、耗时及配置；无标注评价指标。
- 项目说明：传统检测方法、实现来源、工程贡献及当前限制。

本机已接入负责人提供的行人检查点，V1b、V3、V4、V5 资源均通过加载与链路检查，
刷新页面或重新连接服务即可更新选项，见 [检查点接入记录](../docs/pedestrian_checkpoints_import_20261205.md)。
新克隆仓库不含这些本地模型；缺少资源时可显式选 `V0 · OpenCV 基线`，或选择仅人脸模式。
本页面未接入项目 Python Haar 实验模型选择，原 CLI 能力保留。

## 目录职责

```text
App/
  src/
    App.vue              应用外壳、导航与服务状态
    main.ts              Vue 挂载与哈希路由
    api.ts               HTTP 请求与错误转换
    types.ts             浏览器协议与显示口径
    state.ts             轻量共享连接状态与任务列表
    components/          画面、检测表格、参数抽屉
    views/               工作台、记录、对比、项目说明
    style.css            视觉样式与响应式布局
  package.json           仅前端依赖
  package-lock.json      固定完整前端依赖树
  vite.config.ts         开发服务器与 API 代理
  dist/                  生产构建产物，忽略提交
```

后端协议、运行数据布局与限制见 [`../docs/vue_app.md`](../docs/vue_app.md)。

## 验证

```powershell
npm run build --prefix App
.venv/Scripts/python.exe -m pytest tests/unit/test_web_app.py -q
.venv/Scripts/python.exe -m pytest tests/unit/test_web_live.py tests/integration/test_web_stream.py -q
```

Python 测试从仓库根目录执行，需安装可选的 Web 及 HTTP 测试依赖。
前端依赖版本与用途见 `package.json`：Vue/Router 为组件及导航，Lucide 为图标，
Vite 为开发与打包，TypeScript/vue-tsc 为协议及组件类型检查；各依赖许可证随 npm 包分发。
