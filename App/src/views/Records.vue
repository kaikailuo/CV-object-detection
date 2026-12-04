<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import {
  FolderClock,
  RefreshCw,
  Download,
  FileJson,
  FileVideo,
  ImageDown,
  ChevronLeft,
  ChevronRight,
  Search,
  Info,
  LoaderCircle,
} from 'lucide-vue-next'
import { session, refreshTasks } from '../state'
import { api } from '../api'
import { activeStatuses, dateText, format, modeText, statusText } from '../types'
import type { Frame, Task } from '../types'
import FrameViewer from '../components/FrameViewer.vue'
import DetectionTable from '../components/DetectionTable.vue'

const route = useRoute()
const router = useRouter()
const search = ref('')
const status = ref('all')
const task = ref<Task | null>(null)
const frame = ref<Frame | null>(null)
const index = ref(0)
const selected = ref<number | null>(null)
const loading = ref(false)
const error = ref('')
const refreshing = ref(false)
let loadVersion = 0
const filtered = computed(() =>
  session.tasks.filter(
    (t) =>
      t.name.toLowerCase().includes(search.value.toLowerCase()) &&
      (status.value === 'all' || t.status === status.value),
  ),
)
const replayable = computed(
  () =>
    task.value &&
    !activeStatuses.includes(task.value.status) &&
    task.value.frames_processed > 0 &&
    task.value.config.source_kind === 'video',
)
async function refresh() {
  refreshing.value = true
  error.value = ''
  try {
    await refreshTasks()
    if (task.value) task.value = await api.task(task.value.id)
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    refreshing.value = false
  }
}
async function selectTask(id: string) {
  const version = ++loadVersion
  frame.value = null
  selected.value = null
  error.value = ''
  index.value = 0
  try {
    const result = await api.task(id)
    if (version !== loadVersion) return
    task.value = result
    if (replayable.value) await loadFrame(0)
  } catch (e) {
    if (version === loadVersion) error.value = (e as Error).message
  }
}
async function loadFrame(value: number) {
  if (!task.value || !replayable.value) return
  const version = ++loadVersion
  loading.value = true
  selected.value = null
  error.value = ''
  try {
    const result = await api.frame(task.value.id, value)
    if (version === loadVersion) {
      frame.value = result
      index.value = value
    }
  } catch (e) {
    if (version === loadVersion) error.value = (e as Error).message
  } finally {
    if (version === loadVersion) loading.value = false
  }
}
watch(
  () => route.query.id,
  (id) => {
    if (typeof id === 'string') void selectTask(id)
    else {
      loadVersion++
      task.value = null
      frame.value = null
    }
  },
)
onMounted(async () => {
  await refresh()
  if (typeof route.query.id === 'string') await selectTask(route.query.id)
})
</script>

<template>
  <div class="records-view">
    <div v-if="error" class="notice error" role="alert">{{ error }}</div>
    <template v-if="task">
      <div class="section-toolbar">
        <button class="btn" @click="router.push('/records')">
          <ChevronLeft :size="16" />返回记录</button
        ><button class="btn" @click="refresh" :disabled="refreshing">
          <RefreshCw :size="15" :class="{ spin: refreshing }" />刷新状态
        </button>
      </div>
      <section class="panel task-detail-heading">
        <div>
          <span class="eyebrow">RUN {{ task.id.slice(0, 8) }}</span>
          <h2>{{ task.name }}</h2>
          <p>{{ dateText(task.created_at) }} · {{ modeText[task.config.mode] }}</p>
        </div>
        <span class="task-status" :class="{ 'is-active': activeStatuses.includes(task.status) }">{{
          statusText[task.status]
        }}</span>
      </section>
      <div class="detail-metrics">
        <div>
          <span>已处理帧数</span><strong>{{ task.frames_processed }}</strong>
        </div>
        <div>
          <span>主循环平均吞吐</span
          ><strong>{{ format(task.throughput_fps) }} <small>FPS</small></strong>
        </div>
        <div>
          <span>平均处理耗时</span
          ><strong>{{ format(task.mean_stage_ms.processing) }} <small>ms</small></strong>
        </div>
        <div>
          <span>P95 处理耗时</span
          ><strong>{{ format(task.p95_processing_ms) }} <small>ms</small></strong>
        </div>
      </div>
      <div v-if="task.error" class="notice error">{{ task.error }}</div>
      <div class="record-detail-grid">
        <section class="panel">
          <header class="panel-heading">
            <h2>逐帧回看</h2>
            <span class="muted">原始输入 + 对应帧检测结果</span>
          </header>
          <FrameViewer
            :frame="frame"
            :selected="selected"
            :loading="loading"
            empty-title="本任务暂无可回看的视频帧"
          />
          <div v-if="replayable" class="replay-control">
            <button
              class="icon-btn"
              :disabled="loading || index <= 0"
              @click="loadFrame(index - 1)"
              aria-label="上一帧"
            >
              <ChevronLeft :size="19" /></button
            ><input
              type="range"
              min="0"
              :max="task.frames_processed - 1"
              :value="index"
              @change="loadFrame(Number(($event.target as HTMLInputElement).value))"
              :disabled="loading"
              aria-label="回看帧号"
            /><button
              class="icon-btn"
              :disabled="loading || index >= task.frames_processed - 1"
              @click="loadFrame(index + 1)"
              aria-label="下一帧"
            >
              <ChevronRight :size="19" /></button
            ><span class="mono">{{ index }} / {{ task.frames_processed - 1 }}</span
            ><LoaderCircle v-if="loading" :size="16" class="spin" />
          </div>
          <p v-else class="empty-caption">
            {{
              activeStatuses.includes(task.status)
                ? '任务结束后可回看，请回工作台观察实时画面。'
                : '摄像头输入可下载带框录像；未保留原始摄像头流。'
            }}
          </p>
          <DetectionTable :frame="frame" :selected="selected" @select="selected = $event" />
        </section>
        <aside class="detail-side">
          <section class="panel">
            <header class="panel-heading">
              <h2><Download :size="17" />结果下载</h2>
            </header>
            <div class="download-list">
              <a :href="api.file(task.id, 'run.json')" class="download-item" download
                ><FileJson :size="18" /><span>运行配置与汇总<small>run.json</small></span
                ><Download :size="15" /></a
              ><a
                v-if="task.frames_processed && !activeStatuses.includes(task.status)"
                :href="api.file(task.id, 'frames.jsonl')"
                class="download-item"
                download
                ><FileJson :size="18" /><span>全部逐帧检测结果<small>frames.jsonl</small></span
                ><Download :size="15" /></a
              ><a
                v-if="
                  task.config.save_video &&
                  task.frames_processed &&
                  !activeStatuses.includes(task.status)
                "
                :href="api.file(task.id, 'detections.mp4')"
                class="download-item"
                download
                ><FileVideo :size="18" /><span
                  >带框检测视频<small>MP4 · 建议使用本地播放器</small></span
                ><Download :size="15" /></a
              ><a
                v-if="task.frames_processed && !activeStatuses.includes(task.status)"
                :href="api.file(task.id, 'snapshot.jpg')"
                class="download-item"
                download
                ><ImageDown :size="18" /><span>最终帧截图<small>snapshot.jpg</small></span
                ><Download :size="15"
              /></a>
            </div>
          </section>
          <section class="panel config-info">
            <header class="panel-heading"><h2>本次运行配置</h2></header>
            <dl>
              <dt>行人预设</dt>
              <dd>{{ task.config.pedestrian_preset }}</dd>
              <dt>人脸模型</dt>
              <dd>Haar / {{ task.config.face_cascade }}</dd>
              <dt>公共滤波</dt>
              <dd>
                {{
                  task.config.blur_kernel
                    ? `高斯 ${task.config.blur_kernel} × ${task.config.blur_kernel}`
                    : '关闭'
                }}
              </dd>
              <dt>输入分辨率</dt>
              <dd>{{ task.source.width ?? '—' }} × {{ task.source.height ?? '—' }}</dd>
              <dt>源标称帧率</dt>
              <dd>{{ format(task.source.fps) }} FPS</dd>
            </dl>
            <details>
              <summary>模型身份与完整参数</summary>
              <pre>{{
                JSON.stringify(
                  { config: task.config, models: task.models, environment: task.environment },
                  null,
                  2,
                )
              }}</pre>
            </details>
          </section>
        </aside>
      </div>
      <div class="workspace-note">
        <Info :size="16" />
        <p>
          主循环吞吐包含采集、处理、编码和预览回调，不包含浏览器显示。视频播放帧率独立于处理速度。
        </p>
      </div>
    </template>
    <template v-else>
      <div class="records-summary">
        <div>
          <span class="eyebrow">RUN ARCHIVE</span>
          <p>每一次检测，都有迹可循。</p>
        </div>
        <strong>{{ session.tasks.length }}<span>次运行</span></strong>
      </div>
      <section class="panel">
        <div class="section-toolbar records-filters">
          <div class="search-input">
            <Search :size="17" /><input
              v-model="search"
              placeholder="搜索视频或摄像头名称"
              aria-label="搜索检测记录"
            />
          </div>
          <div class="button-group">
            <select v-model="status" aria-label="按任务状态筛选">
              <option value="all">全部状态</option>
              <option value="complete">已完成</option>
              <option value="stopped">已停止</option>
              <option value="running">检测中</option>
              <option value="failed">运行失败</option>
              <option value="interrupted">已中断</option></select
            ><button class="btn" @click="refresh" :disabled="refreshing || !session.connected">
              <RefreshCw :size="16" :class="{ spin: refreshing }" />刷新
            </button>
          </div>
        </div>
        <div v-if="filtered.length" class="table-scroll">
          <table class="records-table">
            <thead>
              <tr>
                <th>输入 / 创建时间</th>
                <th>检测模式</th>
                <th>处理帧数</th>
                <th>平均吞吐</th>
                <th>状态</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="item in filtered" :key="item.id">
                <td>
                  <strong>{{ item.name }}</strong
                  ><small>{{ dateText(item.created_at) }}</small>
                </td>
                <td>{{ modeText[item.config.mode] }}</td>
                <td class="mono">{{ item.frames_processed }}</td>
                <td class="mono">{{ format(item.throughput_fps) }} FPS</td>
                <td>
                  <span
                    class="task-status"
                    :class="{
                      'is-active': activeStatuses.includes(item.status),
                      'is-error': item.status === 'failed',
                    }"
                    >{{ statusText[item.status] }}</span
                  >
                </td>
                <td>
                  <RouterLink :to="`/records?id=${item.id}`" class="text-link">查看详情</RouterLink>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
        <div v-else class="page-empty">
          <span class="empty-icon"><FolderClock :size="30" :stroke-width="1.4" /></span>
          <h2>{{ search || status !== 'all' ? '没有符合条件的记录' : '还没有检测记录' }}</h2>
          <p>在工作台完成一次检测，配置和结果会自动保存在这里。</p>
          <RouterLink to="/" class="btn btn-primary">前往检测工作台</RouterLink>
        </div>
      </section>
    </template>
  </div>
</template>
