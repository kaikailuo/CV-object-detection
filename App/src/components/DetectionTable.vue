<script setup lang="ts">
import { ScanSearch } from 'lucide-vue-next'
import type { Frame } from '../types'
defineProps<{ frame: Frame | null; selected: number | null }>()
defineEmits<{ select: [value: number | null] }>()
</script>
<template>
  <div class="table-scroll" v-if="frame?.detections.length">
    <table>
      <thead>
        <tr>
          <th>目标类别</th>
          <th>边界框 · xyxy</th>
          <th>原始评分</th>
          <th>评分类型</th>
          <th>检测器</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="(d, i) in frame.detections" :key="i" :class="{ 'selected-row': selected === i }">
          <td>
            <button class="class-select" @click="$emit('select', selected === i ? null : i)">
              <span class="class-dot" :class="d.class_name"></span
              >{{
                d.class_name === 'person'
                  ? '行人'
                  : d.class_name === 'face'
                    ? '人脸'
                    : d.class_name
              }}<span class="muted">{{ String(i + 1).padStart(2, '0') }}</span>
            </button>
          </td>
          <td class="mono">
            {{
              Object.values(d.bbox)
                .map((v) => v.toFixed(0))
                .join(', ')
            }}
          </td>
          <td class="mono">{{ d.score?.toFixed(3) ?? '无评分' }}</td>
          <td>
            <code>{{ d.score_type }}</code>
          </td>
          <td class="muted">{{ d.detector_id }}</td>
        </tr>
      </tbody>
    </table>
  </div>
  <div v-else class="table-empty">
    <ScanSearch :size="23" :stroke-width="1.5" /><span>{{
      frame ? '当前帧未检出目标' : '检测开始后，这里将显示当前帧的目标详情'
    }}</span
    ><small>原图像素坐标 · 左上角原点 · 半开区间 xyxy</small>
  </div>
</template>
