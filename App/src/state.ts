import { reactive } from 'vue'
import { api } from './api'
import { setDefaults } from './types'
import type { Capabilities, Task } from './types'

export const session = reactive({
  connected: false,
  checking: true,
  capabilities: null as Capabilities | null,
  tasks: [] as Task[],
})
export async function connect() {
  session.checking = true
  try {
    await api.health()
    const [capabilities, tasks] = await Promise.all([api.capabilities(), api.tasks()])
    setDefaults(capabilities.default_config)
    session.capabilities = capabilities
    session.tasks = tasks
    session.connected = true
  } catch {
    session.connected = false
  } finally {
    session.checking = false
  }
}
export async function refreshTasks() {
  session.tasks = await api.tasks()
}
