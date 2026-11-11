<script setup>
// An SVG viewport with zoom (wheel, pinch, buttons) and pan (drag the background).
// Content is drawn in the slot in its own units (photo px or sheet mm); the slot gets
//   px     - content units per screen pixel, to keep handles and strokes a constant on-screen size
//   toSvg  - (pointerEvent) => [x, y] in content units
// Children that handle a pointerdown themselves (e.g. drag handles) call stopPropagation so it does not pan.
import { computed, onBeforeUnmount, onMounted, reactive, ref, watch } from 'vue'

const props = defineProps({
  width: { type: Number, required: true },
  height: { type: Number, required: true },
  margin: { type: Number, default: 0.03 }, // fraction of the content size shown around it when fitted
  label: { type: String, default: '' },
})
const emit = defineEmits(['tap'])

const svg = ref(null)
const view = reactive({ x: 0, y: 0, w: 1, h: 1 })
const client = reactive({ w: 1, h: 1 })
const px = computed(() => Math.max(view.w / client.w, view.h / client.h))
const zoom = computed(() => Math.round((props.width / view.w) * 100))

function fit() {
  const m = props.margin * Math.max(props.width, props.height)
  Object.assign(view, { x: -m, y: -m, w: props.width + 2 * m, h: props.height + 2 * m })
}
watch(() => [props.width, props.height], fit, { immediate: true })

function toSvg(e) {
  const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.value.getScreenCTM().inverse())
  return [p.x, p.y]
}

function zoomAt([x, y], factor) {
  const full = Math.max(props.width, props.height) * (1 + 2 * props.margin)
  const w = Math.min(Math.max(view.w / factor, full / 60), full * 1.5)
  const f = view.w / w
  Object.assign(view, { x: x - (x - view.x) / f, y: y - (y - view.y) / f, w, h: view.h / f })
}

function zoomBy(factor) {
  zoomAt([view.x + view.w / 2, view.y + view.h / 2], factor)
}

function wheel(e) {
  // Mouse wheel and trackpad pinch (ctrlKey) both zoom about the cursor.
  zoomAt(toSvg(e), Math.exp(-e.deltaY * (e.ctrlKey ? 0.01 : 0.0015)))
}

// Pointer tracking: one pointer pans, two pinch-zoom.
const pointers = new Map()
let pan = null
let pinch = null
let moved = 0

function down(e) {
  if (e.button !== 0) return
  svg.value.setPointerCapture(e.pointerId)
  pointers.set(e.pointerId, [e.clientX, e.clientY])
  moved = pointers.size > 1 ? Infinity : 0
  startGesture()
}

function startGesture() {
  const pts = [...pointers.values()]
  pan = pts.length === 1 ? { c: pts[0], x: view.x, y: view.y, px: px.value } : null
  pinch = pts.length === 2 ? { d: Math.hypot(pts[0][0] - pts[1][0], pts[0][1] - pts[1][1]) } : null
}

function move(e) {
  if (!pointers.has(e.pointerId)) return
  pointers.set(e.pointerId, [e.clientX, e.clientY])
  const pts = [...pointers.values()]
  if (pan) {
    const dx = e.clientX - pan.c[0]
    const dy = e.clientY - pan.c[1]
    moved = Math.max(moved, Math.hypot(dx, dy))
    view.x = pan.x - dx * pan.px
    view.y = pan.y - dy * pan.px
  } else if (pinch && pts.length === 2) {
    const d = Math.hypot(pts[0][0] - pts[1][0], pts[0][1] - pts[1][1])
    const mid = { clientX: (pts[0][0] + pts[1][0]) / 2, clientY: (pts[0][1] + pts[1][1]) / 2 }
    zoomAt(toSvg(mid), d / pinch.d)
    pinch.d = d
  }
}

function up(e) {
  if (!pointers.delete(e.pointerId)) return
  if (pointers.size === 0 && moved < 4 && e.type === 'pointerup') emit('tap', e)
  startGesture()
}

let observer
onMounted(() => {
  observer = new ResizeObserver(([entry]) => {
    client.w = entry.contentRect.width || 1
    client.h = entry.contentRect.height || 1
  })
  observer.observe(svg.value)
})
onBeforeUnmount(() => observer?.disconnect())

defineExpose({ fit, toSvg })
</script>

<template>
  <div class="zoom-stage">
    <svg
      ref="svg"
      :viewBox="`${view.x} ${view.y} ${view.w} ${view.h}`"
      preserveAspectRatio="xMidYMid meet"
      role="img"
      :aria-label="label"
      @wheel.prevent="wheel"
      @pointerdown="down"
      @pointermove="move"
      @pointerup="up"
      @pointercancel="up"
    >
      <slot :px="px" :to-svg="toSvg" />
    </svg>
    <div class="zoom-controls">
      <button type="button" title="Zoom out" aria-label="Zoom out" @click="zoomBy(1 / 1.5)">−</button>
      <button type="button" class="pct" title="Fit to view" @click="fit">{{ zoom }} %</button>
      <button type="button" title="Zoom in" aria-label="Zoom in" @click="zoomBy(1.5)">+</button>
    </div>
  </div>
</template>

<style scoped>
.zoom-stage {
  position: relative;
}
svg {
  display: block;
  width: 100%;
  height: min(72vh, 820px);
  touch-action: none;
  cursor: grab;
  user-select: none;
  -webkit-user-select: none;
}
svg:active {
  cursor: grabbing;
}
.zoom-controls {
  position: absolute;
  right: 8px;
  bottom: 8px;
  display: flex;
  gap: 4px;
}
.zoom-controls button {
  padding: 4px 10px;
  box-shadow: var(--shadow);
}
.pct {
  min-width: 64px;
  justify-content: center;
  font-variant-numeric: tabular-nums;
}
</style>
