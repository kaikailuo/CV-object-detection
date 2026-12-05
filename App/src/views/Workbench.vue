<script setup lang="ts">
import { computed, onActivated, onDeactivated, onMounted, onUnmounted, ref, watch } from 'vue'
import {
  UploadCloud,
  Video,
  Camera,
  Play,
  Square,
  SlidersHorizontal,
  ImageDown,
  Maximize2,
  Users,
  ScanFace,
  Activity,
  Timer,
  ChevronDown,
  Info,
  LoaderCircle,
  Check,
  CircleHelp,
  ExternalLink,
} from 'lucide-vue-next'
import { api } from '../api'
import { session, refreshTasks } from '../state'
import { activeStatuses, format, newConfig, statusText, modeText } from '../types'
import type { Config, Frame, Source, Task } from '../types'
import FrameViewer from '../components/FrameViewer.vue'
import ConfigDrawer from '../components/ConfigDrawer.vue'
import DetectionTable from '../components/DetectionTable.vue'

defineOptions({ name: 'Workbench' })
const config = ref(newConfig())
watch(() => session.capabilities, (value) => {
  if (value && !task.value) config.value = { ...newConfig(), ...value.default_config }
})
const source = ref<Source | null>(null)
const task = ref<Task | null>(null)
const frame = ref<Frame | null>(null)
const incomingFrame = ref<Frame | null>(null)
const previewFps = ref<number | null>(null)
const streamError = ref('')
const busy = ref(false)
const uploading = ref(false)
const error = ref('')
const drawer = ref(false)
const dragging = ref(false)
const showBoxes = ref(true)
const showLabels = ref(true)
const showScores = ref(false)
const selected = ref<number | null>(null)
const activeTab = ref('detections')
const fileInput = ref<HTMLInputElement | null>(null)
const viewer = ref<InstanceType<typeof FrameViewer> | null>(null)
const points = ref<number[]>([])
const running = computed(() => !!task.value && activeStatuses.includes(task.value.status))
const people = computed(() =>
  task.value?.config.mode === 'face'
    ? undefined
    : frame.value?.detections.filter((d) => d.class_name === 'person').length,
)
const faces = computed(() =>
  task.value?.config.mode === 'pedestrian'
    ? undefined
    : frame.value?.detections.filter((d) => d.class_name === 'face').length,
)
const processMs = computed(() =>
  frame.value ? frame.value.timings_seconds.processing! * 1000 : null,
)
const processFps = computed(() => (processMs.value ? 1000 / processMs.value : null))
const selectedPreset = computed(() =>
  session.capabilities?.pedestrian_presets.find((p) => p.id === config.value.pedestrian_preset),
)
const stageLabels: Record<string, string> = {
  capture: '采集',
  preprocessing: '公共预处理',
  detection: '检测总计',
  postprocessing: '后处理',
  rendering: '渲染 / 编码',
}
const unavailable = computed(
  () => config.value.mode !== 'face' && selectedPreset.value?.available === false,
)
const progress = computed(() =>
  task.value?.source.frames
    ? Math.min(100, (task.value.frames_processed / task.value.source.frames) * 100)
    : null,
)
const stageEntries = computed(() =>
  Object.entries(frame.value?.timings_seconds || {}).filter(
    ([key]) => !['processing', 'total'].includes(key),
  ),
)
const chartLine = computed(() => {
  const max = Math.max(50, ...points.value)
  return points.value
    .map(
      (value, i) =>
        `${20 + (i / Math.max(1, points.value.length - 1)) * 600},${105 - (value / max) * 80}`,
    )
    .join(' ')
})
let stream: EventSource | null = null
let lastReceivedIndex = -1
let paintTimes: number[] = []
let disposed = false

watch(
  () => session.tasks,
  (tasks) => {
    if (!task.value) {
      const active = tasks.find((t) => activeStatuses.includes(t.status))
      if (active) {
        task.value = active
        config.value = { ...active.config }
        source.value = active.source
        startStreaming()
      }
    }
  },
  { immediate: true },
)

async function upload(file?: File) {
  if (!file || running.value || uploading.value) return
  if (file.size > 512 * 1024 * 1024) {
    error.value = '视频大小不能超过 512 MB'
    return
  }
  uploading.value = true
  error.value = ''
  try {
    const uploaded = await api.upload(file)
    source.value = uploaded
    config.value.upload_id = uploaded.id!
    closeStream()
    incomingFrame.value = null
    frame.value = null
    task.value = null
    points.value = []
    previewFps.value = null
    paintTimes = []
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    uploading.value = false
    if (fileInput.value) fileInput.value.value = ''
  }
}
function drop(event: DragEvent) {
  dragging.value = false
  void upload(event.dataTransfer?.files[0])
}
async function start() {
  error.value = ''
  busy.value = true
  try {
    task.value = await api.create(config.value)
    localStorage.setItem('cv-last-task', task.value.id)
    incomingFrame.value = null
    frame.value = null
    points.value = []
    selected.value = null
    previewFps.value = null
    paintTimes = []
    startStreaming()
    await refreshTasks()
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    busy.value = false
  }
}
async function stop() {
  if (!task.value) return
  busy.value = true
  error.value = ''
  try {
    task.value = await api.stop(task.value.id)
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    busy.value = false
  }
}
function closeStream() {
  stream?.close()
  stream = null
}
function startStreaming() {
  if (!task.value || disposed) return
  closeStream()
  const id = task.value.id
  const connection = api.events(id)
  stream = connection
  lastReceivedIndex = frame.value?.task_id === id ? frame.value.frame_index : -1
  streamError.value = ''
  connection.onopen = () => {
    if (stream === connection) streamError.value = ''
  }
  connection.onerror = () => {
    if (stream === connection) {
      streamError.value =
        connection.readyState === EventSource.CLOSED
          ? '实时画面接口已关闭，请重启后端服务并刷新页面。'
          : '实时画面连接中断，正在重新连接…'
    }
  }
  connection.onmessage = async (event) => {
    if (stream !== connection || disposed) return
    try {
      const data = JSON.parse(event.data) as { task: Task; frame: Frame | null }
      if (data.task.id !== id) return
      task.value = data.task
      streamError.value = ''
      if (data.frame && data.frame.frame_index > lastReceivedIndex) {
        incomingFrame.value = data.frame
        lastReceivedIndex = data.frame.frame_index
      }
      if (data.task.status === 'failed') error.value = data.task.error || '检测失败'
      if (!activeStatuses.includes(data.task.status)) {
        closeStream()
        if (
          !incomingFrame.value &&
          data.task.frames_processed > 0 &&
          data.task.config.source_kind === 'video'
        ) {
          const restored = await api.frame(id, data.task.frames_processed - 1)
          if (task.value?.id === id && !disposed) incomingFrame.value = restored
        }
        await refreshTasks()
      }
    } catch (e) {
      error.value = (e as Error).message
    }
  }
}
function onRendered(result: Frame) {
  if (result.task_id !== task.value?.id) return
  frame.value = result
  selected.value = null
  const processing = result.timings_seconds.processing
  if (processing) points.value = [...points.value.slice(-44), 1 / processing]
  const paintedAt = performance.now()
  paintTimes = [...paintTimes.filter((time) => paintedAt - time < 2000), paintedAt]
  previewFps.value =
    paintTimes.length > 1
      ? ((paintTimes.length - 1) * 1000) / (paintTimes[paintTimes.length - 1]! - paintTimes[0]!)
      : null
}
function screenshot() {
  const data = viewer.value?.screenshot()
  if (!data) return
  const anchor = document.createElement('a')
  anchor.href = data
  anchor.download = `detection-${frame.value?.frame_index ?? 0}.png`
  anchor.click()
}
async function fullscreen() {
  try {
    await viewer.value?.fullscreen()
  } catch {
    error.value = '当前浏览器无法进入全屏'
  }
}
function applyConfig(value: Config) {
  config.value = value
}
onMounted(async () => {
  const id = localStorage.getItem('cv-last-task')
  if (id && !task.value) {
    try {
      task.value = await api.task(id)
      config.value = { ...task.value.config }
      source.value = task.value.source
      startStreaming()
    } catch {
      localStorage.removeItem('cv-last-task')
    }
  }
})
onActivated(() => {
  if (running.value) startStreaming()
})
onDeactivated(closeStream)
onUnmounted(() => {
  disposed = true
  closeStream()
})
</script>

<template>
  <div class="workbench">
    <div class="metric-grid">
      <div class="metric-card">
        <span class="metric-label">当前帧行人框数 <Users :size="17" /></span>
        <div class="metric-value">{{ people ?? '—' }}<small>个</small></div>
        <span class="metric-caption"><span class="class-dot person"></span>PEDESTRIAN</span>
      </div>
      <div class="metric-card">
        <span class="metric-label">当前帧人脸框数 <ScanFace :size="17" /></span>
        <div class="metric-value">{{ faces ?? '—' }}<small>个</small></div>
        <span class="metric-caption"><span class="class-dot face"></span>FACE</span>
      </div>
      <div class="metric-card">
        <span class="metric-label">单帧处理速度 <Activity :size="17" /></span>
        <div class="metric-value">{{ format(processFps) }}<small>FPS</small></div>
        <span class="metric-caption">不含采集、编码与浏览器显示</span>
      </div>
      <div class="metric-card">
        <span class="metric-label">单帧处理耗时 <Timer :size="17" /></span>
        <div class="metric-value">{{ format(processMs) }}<small>ms</small></div>
        <span class="metric-caption">预处理 + 检测 + 后处理及衔接</span>
      </div>
    </div>
    <div v-if="error" class="notice error" role="alert">
      {{ error }}<button class="icon-btn" aria-label="关闭提示" @click="error = ''">×</button>
    </div>
    <div v-if="streamError" class="notice warning" role="status">{{ streamError }}</div>
    <div class="workspace-grid">
      <div class="workspace-main">
        <section class="panel preview-panel">
          <header class="panel-heading">
            <h2><Video :size="18" /> 检测画面</h2>
            <span class="task-status" :class="{ 'is-active': running }">{{
              task ? statusText[task.status] : '等待输入'
            }}</span>
          </header>
          <FrameViewer
            ref="viewer"
            :frame="incomingFrame"
            :boxes="showBoxes"
            :labels="showLabels"
            :scores="showScores"
            :selected="selected"
            :running="running"
            :loading="busy || uploading"
            @rendered="onRendered"
            @error="error = $event"
          />
          <div class="viewer-toolbar">
            <div class="viewer-toggles">
              <label><input v-model="showBoxes" type="checkbox" />检测框</label
              ><label><input v-model="showLabels" type="checkbox" />类别标签</label
              ><label><input v-model="showScores" type="checkbox" />原始评分</label>
            </div>
            <div class="button-group">
              <span class="preview-rate">画面刷新 {{ format(previewFps) }} FPS</span>
              <button
                class="icon-btn"
                :disabled="!frame"
                @click="screenshot"
                aria-label="保存当前画面截图"
                title="保存截图"
              >
                <ImageDown :size="18" /></button
              ><button
                class="icon-btn"
                :disabled="!frame"
                @click="fullscreen"
                aria-label="全屏查看画面"
                title="全屏"
              >
                <Maximize2 :size="17" />
              </button>
            </div>
          </div>
          <div v-if="task" class="run-progress">
            <div>
              <span>{{ task.name }}</span
              ><span class="mono"
                >{{ task.frames_processed
                }}{{ task.source.frames ? ` / ${task.source.frames}` : '' }} 帧</span
              >
            </div>
            <progress
              v-if="progress !== null"
              :value="progress"
              max="100"
              aria-label="视频处理进度"
            ></progress>
          </div>
        </section>
        <section class="panel result-panel">
          <div class="result-tabs" role="tablist" aria-label="运行详情">
            <button
              id="detections-tab"
              :class="{ active: activeTab === 'detections' }"
              role="tab"
              :aria-selected="activeTab === 'detections'"
              aria-controls="detections-panel"
              @click="activeTab = 'detections'"
            >
              检测结果<span>{{ frame?.detections.length ?? 0 }}</span></button
            ><button
              id="performance-tab"
              :class="{ active: activeTab === 'performance' }"
              role="tab"
              :aria-selected="activeTab === 'performance'"
              aria-controls="performance-panel"
              @click="activeTab = 'performance'"
            >
              性能详情</button
            ><span class="result-frame">{{
              frame ? `当前帧 #${frame.frame_index}` : '逐帧结果'
            }}</span>
          </div>
          <div
            v-if="activeTab === 'detections'"
            id="detections-panel"
            role="tabpanel"
            aria-labelledby="detections-tab"
          >
            <DetectionTable :frame="frame" :selected="selected" @select="selected = $event" />
          </div>
          <div
            v-else
            id="performance-panel"
            class="performance-content"
            role="tabpanel"
            aria-labelledby="performance-tab"
          >
            <div class="performance-title">
              <span>处理速度 · 最近 {{ points.length }} 个预览采样</span
              ><span class="mono">{{ format(processFps) }} FPS</span>
            </div>
            <svg
              class="fps-chart"
              viewBox="0 0 640 130"
              role="img"
              aria-label="最近预览采样帧的单帧处理 FPS；横轴为采样顺序"
            >
              <line x1="20" y1="105" x2="620" y2="105" stroke="currentColor" opacity="0.15" />
              <polyline
                v-if="points.length"
                :points="chartLine"
                fill="none"
                stroke="#138e78"
                stroke-width="2.5"
              />
              <text v-else x="320" y="65" text-anchor="middle">检测后显示真实采样数据</text>
              <text x="20" y="125">较早采样</text>
              <text x="620" y="125" text-anchor="end">最近采样</text>
            </svg>
            <div class="stage-grid">
              <div v-for="[key, value] in stageEntries" :key="key">
                <span>{{ stageLabels[key] || key }}</span
                ><strong>{{ (value * 1000).toFixed(2) }} ms</strong>
              </div>
            </div>
            <p class="field-hint">
              检测器耗时是检测总计的子项，不重复相加。图表按预览采样，未代表全部处理帧。
            </p>
          </div>
        </section>
      </div>
      <aside class="control-column">
        <section class="panel source-panel">
          <header class="panel-heading">
            <h2>输入源</h2>
            <span class="step-label">SOURCE</span>
          </header>
          <div class="control-body">
            <div class="segmented source-segment">
              <button
                :class="{ active: config.source_kind === 'video' }"
                :disabled="running"
                @click="config.source_kind = 'video'"
              >
                <Video :size="16" />本地视频</button
              ><button
                :class="{ active: config.source_kind === 'camera' }"
                :disabled="running"
                @click="config.source_kind = 'camera'"
              >
                <Camera :size="16" />摄像头
              </button>
            </div>
            <template v-if="config.source_kind === 'video'"
              ><input
                ref="fileInput"
                class="sr-only"
                type="file"
                accept=".mp4,.avi,.mov,.mkv,.webm,.m4v"
                :disabled="running || uploading || !session.connected"
                @change="upload(($event.target as HTMLInputElement).files?.[0])"
              /><button
                class="upload-zone"
                :class="{ dragging, uploaded: !!source }"
                :disabled="running || uploading || !session.connected"
                @click="fileInput?.click()"
                @dragover.prevent="dragging = true"
                @dragleave.prevent="dragging = false"
                @drop.prevent="drop"
              >
                <LoaderCircle v-if="uploading" class="spin" :size="28" /><Check
                  v-else-if="source"
                  :size="26"
                /><UploadCloud v-else :size="28" :stroke-width="1.5" /><strong>{{
                  uploading ? '正在上传与解析…' : source?.name || '点击或拖拽视频到这里'
                }}</strong
                ><span>{{
                  source
                    ? `${source.width ?? '—'} × ${source.height ?? '—'} · ${source.frames} 帧`
                    : '支持常见视频格式，最大 512 MB'
                }}</span
                ><span v-if="source" class="upload-replace">重新选择视频</span>
              </button></template
            >
            <div v-else class="camera-input">
              <label class="field-label" for="camera">后端电脑摄像头编号</label
              ><select id="camera" v-model.number="config.camera_index" :disabled="running">
                <option v-for="n in 4" :key="n" :value="n - 1">摄像头 {{ n - 1 }}</option>
              </select>
              <p class="field-hint">读取运行 Python 服务的电脑上的摄像头。</p>
            </div>
          </div>
        </section>
        <section class="panel">
          <header class="panel-heading">
            <h2>检测配置</h2>
            <span class="step-label">DETECTOR</span>
          </header>
          <div class="control-body">
            <label class="field-label">检测模式</label>
            <div class="mode-options">
              <button
                v-for="mode in ['both', 'pedestrian', 'face'] as const"
                :key="mode"
                :class="{ selected: config.mode === mode }"
                :disabled="running"
                @click="config.mode = mode"
              >
                <component :is="mode === 'face' ? ScanFace : Users" :size="17" /><span>{{
                  modeText[mode]
                }}</span
                ><span class="radio-mark"></span>
              </button>
            </div>
            <div class="config-summary">
              <div>
                <span>人脸模型</span
                ><strong>{{
                  config.face_cascade === 'default' ? 'Haar · Default' : 'Haar · Alt'
                }}</strong>
              </div>
              <div>
                <span>行人预设</span
                ><strong>{{
                  config.pedestrian_preset === 'enhanced'
                    ? 'Enhanced · 双阶段增强'
                    : (selectedPreset?.name ?? config.pedestrian_preset)
                }}</strong>
              </div>
              <div>
                <span>公共预处理</span
                ><strong>{{
                  config.blur_kernel ? `高斯 ${config.blur_kernel} × ${config.blur_kernel}` : '关闭'
                }}</strong>
              </div>
            </div>
            <div v-if="unavailable" class="resource-warning">
              <CircleHelp :size="16" /><span
                >当前行人预设资源缺失，请在参数配置中选择可用预设。</span
              >
            </div>
            <button class="btn btn-block" @click="drawer = true">
              <SlidersHorizontal :size="16" />参数配置<ChevronDown :size="15" /></button
            ><button
              v-if="!running"
              class="btn btn-primary btn-block start-btn"
              :disabled="
                !session.connected ||
                busy ||
                uploading ||
                unavailable ||
                (config.source_kind === 'video' && !config.upload_id)
              "
              @click="start"
            >
              <LoaderCircle v-if="busy" :size="17" class="spin" /><Play
                v-else
                :size="17"
                fill="currentColor"
              />{{ busy ? '正在启动' : '开始检测' }}</button
            ><button
              v-else
              class="btn btn-stop btn-block start-btn"
              :disabled="busy || task?.status === 'stopping'"
              @click="stop"
            >
              <Square :size="16" fill="currentColor" />{{
                task?.status === 'stopping' ? '正在停止…' : '停止检测'
              }}
            </button>
            <p class="start-hint">
              {{ running ? '停止后将保存已处理的结果' : '参数在运行期间锁定' }}
            </p>
          </div>
        </section>
        <div class="workspace-note">
          <Info :size="16" />
          <p>行人与人脸分别统计检测框，不能相加作为人数。原始评分保留算法语义，不作为概率。</p>
        </div>
        <RouterLink v-if="task && !running" :to="`/records?id=${task.id}`" class="record-link"
          >查看本次运行记录<ExternalLink :size="15"
        /></RouterLink>
      </aside>
    </div>
    <ConfigDrawer
      :open="drawer"
      :config="config"
      :locked="running"
      @close="drawer = false"
      @update="applyConfig"
    />
  </div>
</template>
