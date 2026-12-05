<script setup lang="ts">
import { computed, onMounted, onUnmounted } from 'vue'
import { useRoute } from 'vue-router'
import {
  ScanLine,
  LayoutDashboard,
  FolderClock,
  GitCompareArrows,
  Layers3,
  ArrowUpRight,
  RefreshCw,
  PanelLeftClose,
  Cpu,
} from 'lucide-vue-next'
import { ref } from 'vue'
import { connect, session } from './state'

const route = useRoute()
const collapsed = ref(false)
const links = [
  { to: '/', label: '检测工作台', icon: LayoutDashboard },
  { to: '/records', label: '检测记录', icon: FolderClock },
  { to: '/compare', label: '实验对比', icon: GitCompareArrows },
  { to: '/about', label: '算法与项目', icon: Layers3 },
]
const serviceLabel = computed(() =>
  session.checking ? '正在连接' : session.connected ? '本地服务已连接' : '本地服务未连接',
)
let timer: ReturnType<typeof setInterval>
onMounted(() => {
  void connect()
  timer = setInterval(() => {
    if (!session.connected) void connect()
  }, 15000)
})
onUnmounted(() => clearInterval(timer))
</script>

<template>
  <div class="app-shell" :class="{ 'nav-collapsed': collapsed }">
    <aside class="sidebar">
      <RouterLink to="/" class="brand" aria-label="视界首页"
        ><span class="brand-symbol"><ScanLine :size="25" /></span
        ><span class="brand-word">视界<span>VISION LAB</span></span></RouterLink
      >
      <div class="nav-section-label">工作空间</div>
      <nav aria-label="主导航">
        <RouterLink
          v-for="link in links"
          :key="link.to"
          :to="link.to"
          :aria-label="link.label"
          :class="{ active: route.path === link.to }"
          :title="collapsed ? link.label : undefined"
          ><component :is="link.icon" :size="19" /><span>{{ link.label }}</span
          ><span v-if="link.to === '/'" class="nav-current"></span
        ></RouterLink>
      </nav>
      <div class="sidebar-project">
        <span class="eyebrow">COMPUTER VISION / 2026</span>
        <p>让视觉感知<br />发生在每一帧。</p>
        <RouterLink to="/about">课程项目说明 <ArrowUpRight :size="15" /></RouterLink>
        <div class="project-grid" aria-hidden="true">
          <span></span><span></span><span></span><span></span>
        </div>
      </div>
      <div class="sidebar-bottom">
        <span><Cpu :size="16" /> 本地运行 · 传统视觉</span
        ><button
          class="icon-btn"
          @click="collapsed = !collapsed"
          :aria-label="collapsed ? '展开导航' : '收起导航'"
        >
          <PanelLeftClose :size="17" />
        </button>
      </div>
    </aside>
    <div class="main-shell">
      <header class="topbar">
        <div class="breadcrumb">
          工作空间 <span>/</span> <strong>{{ route.meta.title }}</strong>
        </div>
        <div class="topbar-right">
          <button
            class="service-badge"
            :class="{ offline: !session.connected }"
            @click="connect"
            :disabled="session.checking"
            :aria-label="serviceLabel + '，点击重新连接'"
          >
            <span class="status-dot"></span>{{ serviceLabel
            }}<RefreshCw
              v-if="!session.connected"
              :size="13"
              :class="{ spin: session.checking }"
            /></button
          ><span class="version-tag">v0.1</span>
        </div>
      </header>
      <main>
        <div class="page-heading">
          <div>
            <div class="eyebrow">PEDESTRIAN & FACE DETECTION</div>
            <h1>{{ route.meta.title }}</h1>
            <p>{{ route.meta.subtitle }}</p>
          </div>
          <span class="course-label">BUPT <span>计算机视觉课程设计</span></span>
        </div>
        <div v-if="!session.connected && !session.checking" class="notice warning" role="status">
          检测服务尚未连接。请在项目根目录启动 Python Web
          服务，然后点击右上角重新连接。界面可继续浏览。
        </div>
        <RouterView v-slot="{ Component }"
          ><KeepAlive include="Workbench"><component :is="Component" /></KeepAlive
        ></RouterView>
        <footer class="page-footer">
          <span>视界 · 实时目标检测系统</span
          ><span
            >Haar Cascade / HOG–SVM <span class="footer-separator">·</span> Powered by OpenCV</span
          >
        </footer>
      </main>
    </div>
  </div>
</template>
