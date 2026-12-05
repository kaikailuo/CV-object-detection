export type Mode = 'both' | 'pedestrian' | 'face'
export type TaskStatus =
  | 'queued'
  | 'running'
  | 'stopping'
  | 'complete'
  | 'stopped'
  | 'failed'
  | 'interrupted'
export interface Config {
  source_kind: 'video' | 'camera'
  upload_id: string | null
  camera_index: number
  mode: Mode
  pedestrian_preset: string
  face_cascade: string
  face_scale_factor: number
  face_min_neighbors: number
  face_min_size: number
  face_equalize_hist: boolean
  blur_kernel: number
  max_frames: number | null
  save_video: boolean
}
export interface Source {
  id?: string
  name: string
  frames: number
  fps: number
  width?: number
  height?: number
  bytes?: number
  sha256?: string
}
export interface Detection {
  class_name: string
  bbox: { x1: number; y1: number; x2: number; y2: number }
  score: number | null
  score_type: string
  detector_id: string
}
export interface Frame {
  task_id: string
  frame_index: number
  timestamp: number
  width: number
  height: number
  timings_seconds: Record<string, number>
  detections: Detection[]
  image: string
}
export interface Task {
  id: string
  name: string
  created_at: string
  finished_at?: string
  status: TaskStatus
  config: Config
  source: Source
  frames_processed: number
  models: Record<string, unknown>[]
  mean_stage_ms: Record<string, number>
  throughput_fps: number | null
  p95_processing_ms?: number
  environment?: Record<string, unknown>
  error: string | null
}
export interface Capabilities {
  default_config: Config
  face_score_threshold: number
  pedestrian_presets: {
    id: string
    name: string
    available: boolean
    reason: string
    status: string
  }[]
  face_cascades: string[]
  environment: Record<string, unknown>
  max_upload_mb: number
}
export const activeStatuses = ['queued', 'running', 'stopping']
export const statusText: Record<TaskStatus, string> = {
  queued: '准备中',
  running: '检测中',
  stopping: '正在停止',
  complete: '已完成',
  stopped: '已停止',
  failed: '运行失败',
  interrupted: '已中断',
}
export const modeText: Record<Mode, string> = {
  both: '联合检测',
  pedestrian: '行人检测',
  face: '人脸检测',
}
let backendDefaults: Partial<Config> = {}
export const setDefaults = (config: Config) => { backendDefaults = config }
export const newConfig = (): Config => ({
  source_kind: 'video',
  upload_id: null,
  camera_index: 0,
  mode: 'both',
  pedestrian_preset: '',
  face_cascade: 'default',
  face_scale_factor: 1.1,
  face_min_neighbors: 3,
  face_min_size: 24,
  face_equalize_hist: false,
  blur_kernel: 0,
  max_frames: null,
  save_video: true,
  ...backendDefaults,
})
export const format = (value: number | null | undefined, digits = 1) =>
  value == null || !Number.isFinite(value) ? '—' : value.toFixed(digits)
export const dateText = (value: string) =>
  new Date(value).toLocaleString('zh-CN', { hour12: false })
