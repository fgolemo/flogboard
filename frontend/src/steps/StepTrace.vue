<script setup>
import { computed } from 'vue'
import { api } from '../api.js'

const props = defineProps({ project: { type: Object, required: true } })

const trace = computed(() => props.project.trace)
const sheet = computed(() => props.project.paper?.sheet_mm || trace.value?.polygon?.sheet_mm || [215.9, 279.4])
const path = computed(() => {
  const poly = trace.value?.polygon
  if (!poly) return ''
  const ring = (pts) => 'M' + pts.map((p) => p.join(',')).join('L') + 'Z'
  return [poly.exterior, ...(poly.holes || [])].map(ring).join(' ')
})
const points = computed(() => {
  const poly = trace.value?.polygon
  return poly ? poly.exterior.length + (poly.holes || []).reduce((n, h) => n + h.length, 0) : 0
})
</script>

<template>
  <section class="trace-step">
    <div class="viewer card">
      <svg
        v-if="trace"
        :viewBox="`0 0 ${sheet[0]} ${sheet[1]}`"
        class="stage"
        role="img"
        aria-label="Straightened sheet with the traced outline"
      >
        <image :href="api.fileUrl(project.id, 'rectified.jpg', project.updated_at)" :width="sheet[0]" :height="sheet[1]" />
        <path :d="path" class="outline" fill-rule="evenodd" />
      </svg>
      <div v-else class="muted">Not traced yet.</div>
    </div>
    <aside class="side">
      <p>
        <strong>{{ points }}</strong> anchor points, offset {{ trace?.offset_mm ?? 0 }} mm, detail
        {{ trace?.tolerance_mm }} mm.
      </p>
      <p class="muted small">Outline editing (drag points, grow/shrink, detail slider) comes next.</p>
      <div class="row">
        <a class="button" :href="api.exportUrl(project.id, 'svg')" download>SVG</a>
        <a class="button" :href="api.exportUrl(project.id, 'png')" download>PNG</a>
      </div>
    </aside>
  </section>
</template>

<style scoped>
.trace-step {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 300px;
  gap: 16px;
}
@media (max-width: 800px) {
  .trace-step {
    grid-template-columns: 1fr;
  }
}
.viewer {
  padding: 8px;
  display: grid;
  place-items: center;
}
.stage {
  width: 100%;
  max-height: 72vh;
}
.outline {
  fill: rgb(217 105 43 / 25%);
  stroke: var(--accent);
  stroke-width: 0.6;
  stroke-linejoin: round;
}
.side {
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.side p {
  margin: 0;
}
.small {
  font-size: 13px;
}
</style>
