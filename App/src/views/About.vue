<script setup lang="ts">
import {
  ScanFace,
  Users,
  Video,
  Layers3,
  SlidersHorizontal,
  ScanSearch,
  ListFilter,
  Monitor,
  ExternalLink,
  Check,
  Code2,
} from 'lucide-vue-next'
const stages = [
  { icon: Video, name: '视频输入', desc: '本地视频 / 后端摄像头' },
  { icon: Layers3, name: '帧采集', desc: '解码、帧号与时间信息' },
  { icon: SlidersHorizontal, name: '预处理', desc: '可选公共处理 / 专属处理' },
  { icon: ScanSearch, name: '目标检测', desc: '统一管理、顺序调度' },
  { icon: ListFilter, name: '结果整理', desc: '原图坐标与对应后处理' },
  { icon: Monitor, name: '可视化', desc: '画面、检测框与运行信息' },
]
</script>

<template>
  <div class="about-view">
    <section class="about-hero">
      <div>
        <span class="eyebrow">CLASSICAL VISION, COMPLETE SYSTEM.</span>
        <h2>理解算法，<br />也让算法运行起来。</h2>
        <p>北京邮电大学 2026 年计算机视觉课程设计<br />实时目标检测系统 · 行人与人脸</p>
        <span class="about-chip"><Code2 :size="15" />Python + OpenCV + Vue</span>
      </div>
      <div class="about-graphic" aria-hidden="true">
        <div class="graphic-person"><Users :size="90" :stroke-width="0.8" /></div>
        <div class="graphic-face"><ScanFace :size="46" :stroke-width="1" /></div>
        <span class="graphic-label">DETECT. UNDERSTAND. VISUALIZE.</span>
      </div>
    </section>
    <section class="panel pipeline-panel">
      <header class="panel-heading">
        <h2>从输入到展示的完整链路</h2>
        <span class="muted">模块分工明确，检测能力可扩展</span>
      </header>
      <div class="pipeline-grid">
        <div v-for="stage in stages" :key="stage.name">
          <span><component :is="stage.icon" :size="23" :stroke-width="1.4" /></span>
          <h3>{{ stage.name }}</h3>
          <p>{{ stage.desc }}</p>
        </div>
      </div>
    </section>
    <div class="algorithm-grid">
      <section class="panel algorithm-card">
        <div class="algorithm-icon person"><Users :size="25" /></div>
        <span class="eyebrow">PEDESTRIAN DETECTION</span>
        <h2>HOG–SVM 行人检测</h2>
        <p>
          通过梯度方向直方图描述局部形状，结合线性
          SVM、多尺度窗口搜索和预设对应的后处理，输出行人候选框。
        </p>
        <ul>
          <li><Check :size="16" />基线使用 OpenCV 内置 People Detector</li>
          <li><Check :size="16" />Enhanced 使用 HNM、框标定及 HOG/LBP/LAB 二阶段分类</li>
          <li><Check :size="16" />增强方案需自行训练生成兼容资源</li>
        </ul>
        <a
          href="https://docs.opencv.org/4.x/d5/d33/structcv_1_1HOGDescriptor.html"
          target="_blank"
          rel="noreferrer"
          >OpenCV HOG 文档<ExternalLink :size="14"
        /></a>
      </section>
      <section class="panel algorithm-card">
        <div class="algorithm-icon face"><ScanFace :size="25" /></div>
        <span class="eyebrow">FACE DETECTION</span>
        <h2>Haar Cascade 人脸检测</h2>
        <p>
          指定理论依据为 Viola–Jones 方法。当前工作台调用 OpenCV Haar
          级联工程实现，使用模型自身的特征、级联判断与多尺度搜索。
        </p>
        <ul>
          <li><Check :size="16" />Default 与 Alt 模型分别保留实际配置</li>
          <li><Check :size="16" />level weight 为原始评分，非概率</li>
          <li><Check :size="16" />项目自研候选尚未在此工作台开放选择</li>
        </ul>
        <a
          href="https://docs.opencv.org/4.x/db/d28/tutorial_cascade_classifier.html"
          target="_blank"
          rel="noreferrer"
          >OpenCV Cascade 文档<ExternalLink :size="14"
        /></a>
      </section>
    </div>
    <div class="about-bottom-grid">
      <section class="panel prose-panel">
        <h2>实现来源与项目工作</h2>
        <p>
          OpenCV
          提供视频解码、基础图像处理、工程检测接口和内置基线模型。项目负责统一数据协议、检测器适配与调度、后处理、训练与实验代码，以及运行记录和前端展示。
        </p>
        <p>
          论文方法、第三方实现与项目代码分别归属。IPOL 2014 是 Yi-Qing Wang
          的后续学术分析及独立实现，保留为离线参考。
        </p>
        <p>每次运行记录实际模型、参数与环境信息；可从检测记录下载配置，核对本次使用范围。</p>
      </section>
      <section class="panel prose-panel">
        <h2>当前能力与边界</h2>
        <p>支持视频与后端摄像头检测、当前帧结果、分阶段计时、任务记录和相同输入的同帧对比。</p>
        <p>
          小目标、侧脸、遮挡与复杂背景可能产生漏检或误检。当前工作台未提供身份识别、目标跟踪和跨帧人数去重。
        </p>
        <p>实时性能依赖输入分辨率、场景及配置；是否达到实时要求应依据记录条件下的实际测量。</p>
      </section>
    </div>
  </div>
</template>
