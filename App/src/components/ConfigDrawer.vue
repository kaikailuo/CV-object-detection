<script setup lang="ts">
import { ref, watch } from 'vue'
import { X, RotateCcw, SlidersHorizontal, Info } from 'lucide-vue-next'
import { session } from '../state'
import { newConfig } from '../types'
import type { Config } from '../types'

const props = defineProps<{ open: boolean; config: Config; locked: boolean }>()
const emit = defineEmits<{ close: []; update: [value: Config] }>()
const dialog = ref<HTMLDialogElement | null>(null)
const draft = ref<Config>(newConfig())
watch(
  () => props.open,
  (open) => {
    if (open) {
      draft.value = { ...props.config }
      dialog.value?.showModal()
    } else dialog.value?.close()
  },
)
function reset() {
  draft.value = {
    ...newConfig(),
    source_kind: draft.value.source_kind,
    upload_id: draft.value.upload_id,
    camera_index: draft.value.camera_index,
    mode: draft.value.mode,
  }
}
function save() {
  emit('update', { ...draft.value })
  emit('close')
}
</script>

<template>
  <dialog
    ref="dialog"
    class="config-dialog"
    @close="emit('close')"
    @click="
      (e) => {
        if (e.target === dialog) emit('close')
      }
    "
  >
    <form @submit.prevent="save">
      <header class="drawer-header">
        <div>
          <span class="eyebrow">DETECTION SETTINGS</span>
          <h2><SlidersHorizontal :size="20" /> 检测参数</h2>
        </div>
        <button type="button" class="icon-btn" aria-label="关闭参数配置" @click="emit('close')">
          <X :size="21" />
        </button>
      </header>
      <div class="drawer-body">
        <div v-if="locked" class="notice warning">任务运行期间参数已锁定，停止后可修改。</div>
        <fieldset :disabled="locked">
          <section class="config-section">
            <h3>行人检测</h3>
            <label class="field-label" for="preset">检测器预设</label
            ><select id="preset" v-model="draft.pedestrian_preset">
              <option
                v-for="preset in session.capabilities?.pedestrian_presets || [
                  { id: 'v1b', name: 'V1b · 交付配置', available: true },
                ]"
                :key="preset.id"
                :value="preset.id"
                :disabled="!preset.available"
              >
                {{ preset.name }}{{ !preset.available ? '（资源缺失）' : '' }}
              </option>
            </select>
            <p class="field-hint">采用预设对应的评分与后处理策略，不跨算法统一分数。</p>
          </section>
          <section class="config-section">
            <h3>人脸检测 · OpenCV Haar</h3>
            <label class="field-label" for="cascade">级联模型</label
            ><select id="cascade" v-model="draft.face_cascade">
              <option value="default">Default · 正式默认</option>
              <option value="alt">Alt · 备选模型</option>
            </select>
            <div class="field-grid">
              <label
                >尺度步进<input
                  v-model.number="draft.face_scale_factor"
                  type="number"
                  min="1.01"
                  max="2"
                  step="0.01"
                  required /></label
              ><label
                >最小邻居数<input
                  v-model.number="draft.face_min_neighbors"
                  type="number"
                  min="0"
                  max="30"
                  required /></label
              ><label
                >最小尺寸 / px<input
                  v-model.number="draft.face_min_size"
                  type="number"
                  min="12"
                  max="512"
                  required
              /></label>
            </div>
            <label class="toggle-row"
              ><span>灰度直方图均衡<span>仅用于人脸检测器内部处理</span></span
              ><input v-model="draft.face_equalize_hist" type="checkbox" role="switch"
            /></label>
            <div class="subtle-note">
              <Info :size="15" /><span
                >Default 保留正式评分门限 ≥ 1.0；Alt 无此过滤。评分是 level weight，不是概率。</span
              >
            </div>
          </section>
          <section class="config-section">
            <h3>公共预处理</h3>
            <label class="field-label" for="blur">高斯滤波</label
            ><select id="blur" v-model.number="draft.blur_kernel">
              <option :value="0">关闭（默认）</option>
              <option :value="3">3 × 3</option>
              <option :value="5">5 × 5</option>
              <option :value="7">7 × 7</option>
            </select>
            <p class="field-hint">开启时作用于本次启用的两个检测器；效果需对照验证。</p>
          </section>
          <section class="config-section">
            <h3>运行与输出</h3>
            <label class="field-label" for="max-frames">最多处理帧数（留空处理到视频结束）</label
            ><input
              id="max-frames"
              :value="draft.max_frames ?? ''"
              @input="
                draft.max_frames =
                  ($event.target as HTMLInputElement).value === ''
                    ? null
                    : Number(($event.target as HTMLInputElement).value)
              "
              type="number"
              min="1"
              max="1000000"
              placeholder="不限制"
            /><label class="toggle-row"
              ><span>保存带框视频<span>播放帧率使用输入视频的标称帧率</span></span
              ><input v-model="draft.save_video" type="checkbox" role="switch"
            /></label>
            <p class="field-hint">
              运行配置和逐帧 JSONL 始终保存。摄像头录像按 25 FPS 编码，独立于实际处理速度。
            </p>
          </section>
        </fieldset>
      </div>
      <footer class="drawer-footer">
        <button type="button" class="btn" :disabled="locked" @click="reset">
          <RotateCcw :size="15" />恢复默认</button
        ><button class="btn btn-primary" type="submit" :disabled="locked">应用参数</button>
      </footer>
    </form>
  </dialog>
</template>
