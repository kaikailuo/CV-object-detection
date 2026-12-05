<script setup lang="ts">
import { computed, ref, watch, onUnmounted } from 'vue'
import { ScanLine, Video, Maximize2 } from 'lucide-vue-next'
import type { Frame } from '../types'

const props = withDefaults(
  defineProps<{
    frame: Frame | null
    boxes?: boolean
    labels?: boolean
    scores?: boolean
    selected?: number | null
    loading?: boolean
    running?: boolean
    emptyTitle?: string
  }>(),
  {
    boxes: true,
    labels: true,
    scores: false,
    selected: null,
    emptyTitle: '画面就绪，等待你的第一个输入',
  },
)
const canvas = ref<HTMLCanvasElement | null>(null)
const stage = ref<HTMLElement | null>(null)
const emit = defineEmits<{ rendered: [frame: Frame]; error: [message: string] }>()
const displayedFrame = ref<Frame | null>(null)
let image: HTMLImageElement | null = null
let decodingImage: HTMLImageElement | null = null
let pendingFrame: Frame | null = null
let drawRequest: number | null = null
let disposed = false
const aspect = computed(() => {
  const current = displayedFrame.value || props.frame
  return current ? `${current.width} / ${current.height}` : '16 / 9'
})
function draw() {
  const frame = displayedFrame.value
  const surface = canvas.value
  if (!frame || !surface || !image?.complete || !image.naturalWidth) return
  surface.width = frame.width
  surface.height = frame.height
  const ctx = surface.getContext('2d')!
  ctx.drawImage(image, 0, 0, frame.width, frame.height)
  if (!props.boxes) return
  const scale = Math.max(1, frame.width / 900)
  frame.detections.forEach((d, index) => {
    const { x1, y1, x2, y2 } = d.bbox
    const color = d.class_name === 'face' ? '#eab96a' : '#45d0b0'
    ctx.strokeStyle = color
    ctx.lineWidth = (props.selected === index ? 4 : 2) * scale
    ctx.setLineDash(
      props.selected != null && props.selected !== index ? [5 * scale, 4 * scale] : [],
    )
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1)
    if (props.labels) {
      const text = `${d.class_name === 'face' ? '人脸' : d.class_name === 'person' ? '行人' : d.class_name}${props.scores && d.score != null ? ` · ${d.score.toFixed(2)}` : ''}`
      ctx.font = `${14 * scale}px system-ui, sans-serif`
      const tw = ctx.measureText(text).width + 12 * scale
      const tx = Math.min(x1, Math.max(0, frame.width - tw))
      const ty = Math.max(0, y1 - 25 * scale)
      ctx.fillStyle = color
      ctx.fillRect(tx, ty, tw, 24 * scale)
      ctx.fillStyle = '#10201e'
      ctx.fillText(text, tx + 6 * scale, ty + 17 * scale)
    }
  })
}
function scheduleDecode() {
  if (drawRequest !== null || decodingImage || !pendingFrame || disposed) return
  drawRequest = requestAnimationFrame(() => {
    drawRequest = null
    const next = pendingFrame
    if (!next || disposed) return
    pendingFrame = null
    const decoded = new Image()
    decodingImage = decoded
    decoded.onload = () => {
      if (disposed || decodingImage !== decoded) return
      image = decoded
      displayedFrame.value = next
      decodingImage = null
      draw()
      emit('rendered', next)
      scheduleDecode()
    }
    decoded.onerror = () => {
      if (disposed || decodingImage !== decoded) return
      decodingImage = null
      emit('error', '预览帧解码失败')
      scheduleDecode()
    }
    decoded.src = next.image
  })
}
function reset() {
  if (drawRequest !== null) cancelAnimationFrame(drawRequest)
  drawRequest = null
  if (decodingImage) {
    decodingImage.onload = null
    decodingImage.onerror = null
  }
  decodingImage = null
  pendingFrame = null
  displayedFrame.value = null
  image = null
}
watch(
  () => props.frame,
  (frame) => {
    if (!frame) {
      reset()
      return
    }
    // Decode at most one image, retaining only the newest waiting frame.
    pendingFrame = frame
    scheduleDecode()
  },
  { immediate: true, flush: 'post' },
)
watch(() => [props.boxes, props.labels, props.scores, props.selected], draw, { flush: 'post' })
onUnmounted(() => {
  disposed = true
  reset()
})
defineExpose({
  screenshot: () => canvas.value?.toDataURL('image/png'),
  fullscreen: () => stage.value?.requestFullscreen(),
})
</script>

<template>
  <div ref="stage" class="frame-stage" :style="{ aspectRatio: aspect }" :aria-busy="loading">
    <canvas v-show="displayedFrame" ref="canvas" aria-label="当前视频帧及检测框"></canvas>
    <div v-if="!displayedFrame" class="stage-empty">
      <div class="scan-illustration" aria-hidden="true">
        <span class="scan-corner tl"></span><span class="scan-corner tr"></span
        ><span class="scan-corner bl"></span><span class="scan-corner br"></span
        ><ScanLine :size="40" :stroke-width="1" />
      </div>
      <strong>{{ loading ? '正在读取画面…' : emptyTitle }}</strong>
      <p>选择本地视频或摄像头，开始观察每一帧</p>
      <span class="stage-formats"><Video :size="13" /> MP4 / AVI / MOV / MKV / WEBM</span>
    </div>
    <div class="stage-top">
      <span class="stage-live" :class="{ running }">
        <span></span>
        {{ running ? 'LIVE DETECTION' : displayedFrame ? 'FRAME PREVIEW' : 'INPUT PREVIEW' }}
      </span>
      <span v-if="displayedFrame" class="stage-resolution">
        {{ displayedFrame.width }} × {{ displayedFrame.height }}
      </span>
    </div>
    <div v-if="displayedFrame" class="stage-bottom">
      <span>FRAME {{ String(displayedFrame.frame_index).padStart(5, '0') }}</span>
      <span>{{ displayedFrame.timestamp.toFixed(2) }} s</span>
    </div>
    <span v-if="loading && frame" class="stage-loading">读取中…</span>
    <span v-if="!frame" class="stage-expand" aria-hidden="true"><Maximize2 :size="17" /></span>
  </div>
</template>
