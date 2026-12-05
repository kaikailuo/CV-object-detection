import type { Capabilities, Config, Frame, Source, Task } from './types'

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch('/api' + path, {
    ...options,
    signal: options?.signal ?? AbortSignal.timeout(20000),
  })
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    const detail = body?.detail
    throw new Error(
      typeof detail === 'string'
        ? detail
        : Array.isArray(detail)
          ? detail.map((d: { msg: string }) => d.msg).join('；')
          : `请求失败（${response.status}）`,
    )
  }
  return response.json() as Promise<T>
}
export const api = {
  health: () => request<{ status: string }>('/health'),
  capabilities: () => request<Capabilities>('/capabilities'),
  tasks: () => request<Task[]>('/tasks'),
  task: (id: string) => request<Task>(`/tasks/${id}`),
  create: (config: Config) =>
    request<Task>('/tasks', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(config),
    }),
  stop: (id: string) => request<Task>(`/tasks/${id}/stop`, { method: 'POST' }),
  events: (id: string) => new EventSource(`/api/tasks/${id}/events`),
  frame: (id: string, index: number) => request<Frame>(`/tasks/${id}/frames/${index}`),
  upload: (file: File) => {
    const form = new FormData()
    form.append('file', file)
    return request<Source>('/uploads', {
      method: 'POST',
      body: form,
      signal: AbortSignal.timeout(300000),
    })
  },
  file: (id: string, name: string) => `/api/tasks/${id}/files/${name}`,
}
