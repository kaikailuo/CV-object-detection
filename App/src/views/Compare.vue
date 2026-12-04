<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import {
  GitCompareArrows,
  Info,
  RefreshCw,
  Check,
  TriangleAlert,
  ChevronLeft,
  ChevronRight,
} from 'lucide-vue-next'
import { session, refreshTasks } from '../state'
import { api } from '../api'
import { activeStatuses, format, modeText } from '../types'
import type { Frame } from '../types'
import FrameViewer from '../components/FrameViewer.vue'

const a = ref(''),
  b = ref('')
const error = ref(''),
  index = ref(0),
  loading = ref(false)
const frameA = ref<Frame | null>(null),
  frameB = ref<Frame | null>(null)
const available = computed(() =>
  session.tasks.filter(
    (t) =>
      !activeStatuses.includes(t.status) &&
      t.frames_processed > 0 &&
      t.config.source_kind === 'video',
  ),
)
const taskA = computed(() => available.value.find((t) => t.id === a.value))
const taskB = computed(() => available.value.find((t) => t.id === b.value))
const sameInput = computed(
  () => !!taskA.value?.source.sha256 && taskA.value.source.sha256 === taskB.value?.source.sha256,
)
const limit = computed(() =>
  Math.max(0, Math.min(taskA.value?.frames_processed ?? 0, taskB.value?.frames_processed ?? 0) - 1),
)
const metrics = computed(() => [
  {
    name: '主循环平均吞吐',
    unit: 'FPS',
    a: taskA.value?.throughput_fps,
    b: taskB.value?.throughput_fps,
  },
  {
    name: '平均处理耗时',
    unit: 'ms',
    a: taskA.value?.mean_stage_ms.processing,
    b: taskB.value?.mean_stage_ms.processing,
  },
  {
    name: 'P95 处理耗时',
    unit: 'ms',
    a: taskA.value?.p95_processing_ms,
    b: taskB.value?.p95_processing_ms,
  },
  {
    name: '平均检测总耗时',
    unit: 'ms',
    a: taskA.value?.mean_stage_ms.detection,
    b: taskB.value?.mean_stage_ms.detection,
  },
])
async function refresh() {
  try {
    await refreshTasks()
  } catch (e) {
    error.value = (e as Error).message
  }
}
async function load(value: number) {
  frameA.value = null
  frameB.value = null
  error.value = ''
  if (!sameInput.value || !a.value || !b.value) return
  loading.value = true
  try {
    const frames = await Promise.all([api.frame(a.value, value), api.frame(b.value, value)])
    frameA.value = frames[0]
    frameB.value = frames[1]
    index.value = value
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    loading.value = false
  }
}
function selectionChanged() {
  index.value = 0
  frameA.value = null
  frameB.value = null
  void load(0)
}
onMounted(refresh)
</script>

<template>
  <div class="compare-view">
    <div v-if="error" class="notice error" role="alert">{{ error }}</div>
    <div class="comparison-intro">
      <div>
        <GitCompareArrows :size="24" />
        <div>
          <h2>用同一段输入，比较两次运行</h2>
          <p>从检测记录中选择任务，同步查看相同帧号。</p>
        </div>
      </div>
      <button class="btn" :disabled="loading || !session.connected" @click="refresh">
        <RefreshCw :size="15" />刷新记录
      </button>
    </div>
    <div class="comparison-grid">
      <section v-for="(side, i) in ['A', 'B']" :key="side" class="panel comparison-panel">
        <header class="panel-heading">
          <h2>
            <span class="compare-letter">{{ side }}</span
            >{{ i === 0 ? '参考运行' : '对照运行' }}
          </h2>
        </header>
        <div class="compare-selector">
          <label :for="`task-${side}`">选择检测记录</label
          ><select
            :id="`task-${side}`"
            :value="i === 0 ? a : b"
            :disabled="loading"
            @change="
              (event) => {
                const value = (event.target as HTMLSelectElement).value
                if (i === 0) a = value
                else b = value
                selectionChanged()
              }
            "
          >
            <option value="">请选择一次已结束的视频检测</option>
            <option
              v-for="task in available"
              :key="task.id"
              :value="task.id"
              :disabled="(i === 0 ? b : a) === task.id"
            >
              {{ task.name }} · {{ modeText[task.config.mode] }} · {{ task.id.slice(0, 6) }}
            </option>
          </select>
        </div>
        <FrameViewer
          :frame="i === 0 ? frameA : frameB"
          :loading="loading"
          empty-title="选择运行记录后查看对应画面"
        />
        <div v-if="i === 0 ? taskA : taskB" class="compare-config">
          <span>{{ modeText[(i === 0 ? taskA : taskB)!.config.mode] }}</span
          ><span
            >{{ (i === 0 ? taskA : taskB)!.config.pedestrian_preset }} / Haar
            {{ (i === 0 ? taskA : taskB)!.config.face_cascade }}</span
          >
        </div>
      </section>
    </div>
    <div v-if="taskA && taskB" class="notice" :class="sameInput ? 'success' : 'warning'">
      <component :is="sameInput ? Check : TriangleAlert" :size="17" /><span>{{
        sameInput
          ? '输入文件 SHA-256 一致，可以按相同帧号观察检测差异。'
          : '输入文件不同，无法进行同帧对照。请用同一上传视频分别运行两套配置。'
      }}</span>
    </div>
    <div v-if="sameInput" class="panel replay-control compare-replay">
      <button
        class="icon-btn"
        :disabled="loading || index <= 0"
        @click="load(index - 1)"
        aria-label="对比上一帧"
      >
        <ChevronLeft :size="18" /></button
      ><label for="compare-frame">同步帧号</label
      ><input
        id="compare-frame"
        type="range"
        min="0"
        :max="limit"
        :value="index"
        :disabled="loading"
        @change="load(Number(($event.target as HTMLInputElement).value))"
      /><span class="mono">{{ index }} / {{ limit }}</span
      ><button
        class="icon-btn"
        :disabled="loading || index >= limit"
        @click="load(index + 1)"
        aria-label="对比下一帧"
      >
        <ChevronRight :size="18" />
      </button>
    </div>
    <section v-if="sameInput && taskA && taskB" class="panel comparison-metrics">
      <header class="panel-heading">
        <h2>运行指标与配置</h2>
        <span class="muted">本项目实际运行记录</span>
      </header>
      <div class="table-scroll">
        <table>
          <thead>
            <tr>
              <th>对比项</th>
              <th>A · 参考运行</th>
              <th>B · 对照运行</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="metric in metrics" :key="metric.name">
              <td>{{ metric.name }}</td>
              <td class="mono">{{ format(metric.a) }} {{ metric.unit }}</td>
              <td class="mono">{{ format(metric.b) }} {{ metric.unit }}</td>
            </tr>
            <tr>
              <td>已处理帧数</td>
              <td>{{ taskA.frames_processed }}</td>
              <td>{{ taskB.frames_processed }}</td>
            </tr>
            <tr>
              <td>公共高斯滤波</td>
              <td>{{ taskA.config.blur_kernel || '关闭' }}</td>
              <td>{{ taskB.config.blur_kernel || '关闭' }}</td>
            </tr>
            <tr>
              <td>保存视频</td>
              <td>{{ taskA.config.save_video ? '开启' : '关闭' }}</td>
              <td>{{ taskB.config.save_video ? '开启' : '关闭' }}</td>
            </tr>
            <tr>
              <td>人脸尺度 / 邻居 / 最小尺寸</td>
              <td>
                {{ taskA.config.face_scale_factor }} / {{ taskA.config.face_min_neighbors }} /
                {{ taskA.config.face_min_size }}
              </td>
              <td>
                {{ taskB.config.face_scale_factor }} / {{ taskB.config.face_min_neighbors }} /
                {{ taskB.config.face_min_size }}
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>
    <div v-if="available.length < 2" class="comparison-empty">
      <GitCompareArrows :size="28" :stroke-width="1.4" />
      <div>
        <strong>准备两次运行，就能开始对比</strong>
        <p>在工作台选择同一视频，修改一项参数后再次运行。</p>
      </div>
      <RouterLink to="/" class="btn">前往工作台</RouterLink>
    </div>
    <div class="workspace-note">
      <Info :size="17" />
      <p>
        当前页面对比检测现象与运行耗时。未接入标注评价，不展示 Precision、Recall 或
        F1。输入相同仍需核对环境、处理帧数和编码配置；单次记录不构成严格性能基准。
      </p>
    </div>
  </div>
</template>
