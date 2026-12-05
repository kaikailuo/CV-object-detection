import { createApp } from 'vue'
import { createRouter, createWebHashHistory } from 'vue-router'
import App from './App.vue'
import Workbench from './views/Workbench.vue'
import Records from './views/Records.vue'
import Compare from './views/Compare.vue'
import About from './views/About.vue'
import './style.css'

const router = createRouter({
  history: createWebHashHistory(),
  scrollBehavior: () => ({ top: 0 }),
  routes: [
    {
      path: '/',
      component: Workbench,
      meta: { title: '检测工作台', subtitle: '连接画面与算法，让每一帧清晰可见。' },
    },
    {
      path: '/records',
      component: Records,
      meta: { title: '检测记录', subtitle: '保留每一次运行，让结果可回看、配置可追溯。' },
    },
    {
      path: '/compare',
      component: Compare,
      meta: { title: '实验对比', subtitle: '在相同输入上，观察不同配置的表现。' },
    },
    {
      path: '/about',
      component: About,
      meta: { title: '算法与项目', subtitle: '从传统视觉方法，到完整的检测系统。' },
    },
    { path: '/:pathMatch(.*)*', redirect: '/' },
  ],
})
createApp(App).use(router).mount('#app')
