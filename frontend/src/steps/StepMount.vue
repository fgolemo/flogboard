<script setup>
// Mount designer: pick what the holder grips (pocket: one rectangle/circle over the outline; shapes: pegs drawn on
// the photo), which way is up on the pegboard, and the print settings. A 2D layout from the server (holder outline,
// rails, pegboard holes) is drawn live; settings are saved as you go, and Generate builds the 3D model.
import { computed, onBeforeUnmount, onMounted, reactive, ref, watch } from 'vue'
import { api } from '../api.js'
import { isBusy } from '../status.js'
import { toast } from '../toasts.js'
import ZoomStage from '../components/ZoomStage.vue'

const props = defineProps({ project: { type: Object, required: true } })
const emit = defineEmits(['changed'])

const PEGBOARD = { hole_d: 6.35, board_t: 4.76, pitch: 25.4 }
const LIMITS = { sel: [5.5, 250], selR: [3.5, 125], shape: [1, 200], shapeR: [1, 100] }

const stage = ref(null)
const sheet = computed(() => props.project.paper?.sheet_mm || props.project.trace?.polygon?.sheet_mm || [215.9, 279.4])
const busy = computed(() => isBusy(props.project))
const silhouette = computed(() => props.project.trace?.polygon)

// ------------------------------------------------------------------ state

function defaultSelection() {
  const pts = silhouette.value?.exterior || [[60, 60], [150, 200]]
  const xs = pts.map((p) => p[0])
  const ys = pts.map((p) => p[1])
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)]
  const h = Math.min(70, y1 - y0 + 16)
  return {
    kind: 'rect',
    cx: (x0 + x1) / 2,
    cy: y0 - 8 + h / 2,
    w: Math.min(Math.max(x1 - x0 + 16, 30), 120),
    h,
    rotation_deg: 0,
    corner_radius: 3,
  }
}

const saved = props.project.mount
const m = reactive({
  mode: 'pocket',
  shapes: [],
  rotation_deg: 0,
  depth: 15,
  floor: 2,
  clearance: 0.5,
  recess: false,
  recess_drop: 3,
  include_hooks: true,
  max_hooks: 2,
  hook_offset: [0, 0],
  ...JSON.parse(JSON.stringify(saved || {})),
  selection: saved?.selection || defaultSelection(),
  pegboard: { ...PEGBOARD, ...(saved?.pegboard || {}) },
})

const pocket = computed(() => m.mode === 'pocket')
const rotation = computed({
  get: () => (pocket.value ? m.selection.rotation_deg : m.rotation_deg),
  set: (v) => {
    const d = ((((Math.round(v * 10) / 10 + 180) % 360) + 360) % 360) - 180
    if (pocket.value) m.selection.rotation_deg = d
    else m.rotation_deg = d
  },
})
const valid = computed(() => (pocket.value ? !!m.selection : m.shapes.length > 0))
const selectedShape = ref(null)
const tool = ref(null) // 'circle' | 'rect' while drawing a new shape
const showOutline = ref(true)

// ------------------------------------------------------------------ geometry helpers

const rad = (d) => (d * Math.PI) / 180
function rot([x, y], deg) {
  const a = rad(deg)
  return [x * Math.cos(a) - y * Math.sin(a), x * Math.sin(a) + y * Math.cos(a)]
}
const toLocal = (p, c, deg) => rot([p[0] - c[0], p[1] - c[1]], -deg)
function fromLocal(l, c, deg) {
  const [x, y] = rot(l, deg)
  return [c[0] + x, c[1] + y]
}
const clamp = (v, [lo, hi]) => Math.min(Math.max(v, lo), hi)
const round = (v) => Math.round(v * 100) / 100
const polyPath = (polys) =>
  (polys || [])
    .flatMap((p) => [p.exterior, ...p.holes])
    .map((r) => 'M' + r.map((q) => q.join(',')).join('L') + 'Z')
    .join(' ')
const silhouettePath = computed(() => (silhouette.value ? polyPath([silhouette.value]) : ''))

// Centre of the mount (rotation pivot and "up" arrow).
const origin = computed(() => {
  if (pocket.value) return [m.selection.cx, m.selection.cy]
  if (layout.value?.origin && !layout.value.stale) return layout.value.origin
  if (!m.shapes.length) return [sheet.value[0] / 2, sheet.value[1] / 2]
  const xs = m.shapes.map((s) => s.cx)
  const ys = m.shapes.map((s) => s.cy)
  return [(Math.min(...xs) + Math.max(...xs)) / 2, (Math.min(...ys) + Math.max(...ys)) / 2]
})
const reach = computed(() => {
  if (pocket.value) return m.selection.kind === 'circle' ? m.selection.r : m.selection.h / 2
  return (layout.value?.size_mm?.[1] ?? 40) / 2
})

// ------------------------------------------------------------------ layout preview + saving

const layout = ref(null)
const layoutError = ref('')
let layoutTimer = null
let saveTimer = null
let layoutSeq = 0
let savedJson = JSON.stringify(saved ? payload() : null)

function payload() {
  return JSON.parse(JSON.stringify({ ...m, shapes: m.shapes, selection: m.selection }))
}

async function refreshLayout() {
  if (!valid.value) {
    layout.value = null
    return
  }
  const seq = ++layoutSeq
  try {
    const res = await api.mountLayout(props.project.id, payload())
    if (seq === layoutSeq) {
      layout.value = res
      layoutError.value = ''
    }
  } catch (e) {
    if (seq === layoutSeq) layoutError.value = e.message
  }
}

async function saveNow() {
  clearTimeout(saveTimer)
  saveTimer = null
  const json = JSON.stringify(payload())
  if (!valid.value || json === savedJson) return
  savedJson = json
  try {
    emit('changed', await api.putMount(props.project.id, payload()))
  } catch (e) {
    savedJson = null
    toast(`Could not save the mount settings: ${e.message}`, 'error')
    throw e
  }
}

watch(
  () => JSON.stringify(m),
  () => {
    if (layout.value) layout.value.stale = true
    clearTimeout(layoutTimer)
    layoutTimer = setTimeout(refreshLayout, 120)
    clearTimeout(saveTimer)
    saveTimer = setTimeout(() => saveNow().catch(() => {}), 700)
  },
)
refreshLayout()

async function generate() {
  try {
    await saveNow()
    emit('changed', await api.generate(props.project.id))
  } catch (e) {
    toast(e.message, 'error')
  }
}

// ------------------------------------------------------------------ pointer interactions

let drag = null

function begin(e, info) {
  if (e.button !== 0 || busy.value) return
  e.stopPropagation()
  e.preventDefault()
  drag = { ...info, start: stage.value.toSvg(e), orig: JSON.parse(JSON.stringify(info.obj ?? null)) }
  window.addEventListener('pointermove', move)
  window.addEventListener('pointerup', end, { once: true })
  window.addEventListener('pointercancel', end, { once: true })
}

function end() {
  window.removeEventListener('pointermove', move)
  if (drag?.kind === 'draw') finishDraw()
  drag = null
}

function move(e) {
  if (!drag) return
  const p = stage.value.toSvg(e)
  const { kind, obj, orig, start } = drag
  if (kind === 'grid') {
    // Move the hook grid: the drag vector in the mount frame (x right, y up), 0.5 mm steps.
    const [lx, ly] = toLocal(p, start, rotation.value)
    const half = (v) => Math.round(v * 2) / 2
    m.hook_offset = [half(orig[0] + lx), half(orig[1] - ly)]
  } else if (kind === 'move') {
    obj.cx = round(orig.cx + p[0] - start[0])
    obj.cy = round(orig.cy + p[1] - start[1])
  } else if (kind === 'resize') {
    const isSel = obj === m.selection
    const angle = isSel ? obj.rotation_deg : obj.angle_deg || 0
    const [lx, ly] = toLocal(p, [obj.cx, obj.cy], angle)
    if (obj.kind === 'circle') obj.r = round(clamp(Math.hypot(lx, ly), isSel ? LIMITS.selR : LIMITS.shapeR))
    else {
      obj.w = round(clamp(2 * Math.abs(lx), isSel ? LIMITS.sel : LIMITS.shape))
      obj.h = round(clamp(2 * Math.abs(ly), isSel ? LIMITS.sel : LIMITS.shape))
    }
  } else if (kind === 'rotate') {
    const c = drag.centre
    let a = (Math.atan2(p[0] - c[0], -(p[1] - c[1])) * 180) / Math.PI
    a = Math.round(a)
    const snap = Math.round(a / 15) * 15
    if (Math.abs(a - snap) <= 3) a = snap
    if (drag.target === 'shape') obj.angle_deg = ((a % 180) + 180) % 180
    else rotation.value = a
  } else if (kind === 'draw') {
    drag.end = p
    drawPreview.value = shapeFromDrag(start, p)
  }
}

// Drawing a new peg: drag out a circle (centre + radius) or a rectangle aligned with the mount's rotation.
const drawPreview = ref(null)
function shapeFromDrag(a, b) {
  if (tool.value === 'circle') return { kind: 'circle', cx: round(a[0]), cy: round(a[1]), r: round(Math.hypot(b[0] - a[0], b[1] - a[1])) }
  const r = rotation.value
  const [dx, dy] = toLocal(b, a, r)
  const c = fromLocal([dx / 2, dy / 2], a, r)
  return { kind: 'rect', cx: round(c[0]), cy: round(c[1]), w: round(Math.abs(dx)), h: round(Math.abs(dy)), angle_deg: ((r % 180) + 180) % 180 }
}

function startDraw(e) {
  begin(e, { kind: 'draw', obj: null })
}

function finishDraw() {
  let s = drawPreview.value
  drawPreview.value = null
  const at = drag.start
  if (!s || (s.kind === 'circle' ? s.r < 1 : Math.min(s.w, s.h) < 1)) {
    s = tool.value === 'circle' ? { kind: 'circle', cx: round(at[0]), cy: round(at[1]), r: 5 } : shapeFromDrag(at, fromLocal([5, 10], at, rotation.value))
  }
  if (s.kind === 'circle') s.r = clamp(s.r, LIMITS.shapeR)
  else Object.assign(s, { w: clamp(s.w, LIMITS.shape), h: clamp(s.h, LIMITS.shape) })
  m.shapes.push(s)
  selectedShape.value = m.shapes.length - 1
  tool.value = null
}

function removeShape() {
  if (selectedShape.value === null) return
  m.shapes.splice(selectedShape.value, 1)
  selectedShape.value = null
}

function setKind(kind) {
  const s = m.selection
  if (s.kind === kind) return
  if (kind === 'circle') Object.assign(s, { kind, r: clamp(Math.min(s.w, s.h) / 2, LIMITS.selR) })
  else Object.assign(s, { kind, w: clamp(2 * s.r, LIMITS.sel), h: clamp(2 * s.r, LIMITS.sel) })
}

function setMode(mode) {
  m.mode = mode
  selectedShape.value = null
  tool.value = null
}

function key(e) {
  if (e.target.closest?.('input, textarea, select')) return
  if ((e.key === 'Delete' || e.key === 'Backspace') && !pocket.value && selectedShape.value !== null) {
    e.preventDefault()
    removeShape()
  } else if (e.key === 'Escape') {
    tool.value = null
    selectedShape.value = null
  }
}
onMounted(() => window.addEventListener('keydown', key))
onBeforeUnmount(() => {
  window.removeEventListener('keydown', key)
  window.removeEventListener('pointermove', move)
  clearTimeout(layoutTimer)
  if (saveTimer) saveNow().catch(() => {})
})

// While the server layout catches up with a moved hook grid, shift its rails and holes locally.
const gridShift = computed(() => {
  if (!layout.value?.hook_offset) return [0, 0]
  const [dx, dy] = [m.hook_offset[0] - layout.value.hook_offset[0], m.hook_offset[1] - layout.value.hook_offset[1]]
  return rot([dx, -dy], rotation.value)
})

function setHookY(where) {
  if (layout.value) m.hook_offset = [m.hook_offset[0], layout.value.hook_presets[where]]
}
const hookPreset = computed(() => {
  const p = layout.value?.hook_presets
  if (!p) return null
  return Object.keys(p).find((k) => Math.abs(p[k] - m.hook_offset[1]) < 0.01) || null
})

// Handle positions (photo frame), keeping a constant on-screen offset via px.
const upTip = (px) => fromLocal([0, -(reach.value + 28 * px)], origin.value, rotation.value)
const selCorner = (s, sx, sy) =>
  s.kind === 'circle'
    ? fromLocal([s.r, 0], [s.cx, s.cy], s.rotation_deg ?? s.angle_deg ?? 0)
    : fromLocal([(sx * s.w) / 2, (sy * s.h) / 2], [s.cx, s.cy], s.rotation_deg ?? s.angle_deg ?? 0)
const CORNERS = [
  [1, 1],
  [-1, 1],
  [1, -1],
  [-1, -1],
]
</script>

<template>
  <section class="mount-step">
    <div class="viewer card">
      <ZoomStage
        ref="stage"
        :width="sheet[0]"
        :height="sheet[1]"
        label="Straightened sheet with the holder layout"
        @tap="selectedShape = null"
      >
        <template #default="{ px }">
          <image
            :href="api.fileUrl(project.id, 'rectified.jpg', project.paper?.corners?.flat().join('_'))"
            :width="sheet[0]"
            :height="sheet[1]"
          />
          <path
            v-if="silhouettePath && (pocket || showOutline)"
            :d="silhouettePath"
            class="silhouette"
            :class="{ dim: !pocket }"
            fill-rule="evenodd"
            :stroke-width="1.2 * px"
          />

          <!-- Server layout: holder outline and pocket (the hook grid is drawn on top, further down) -->
          <g v-if="layout" class="layout" :class="{ stale: layout.stale }">
            <path :d="polyPath(layout.footprint)" class="holder" fill-rule="evenodd" :stroke-width="1.5 * px" />
            <path v-if="pocket" :d="polyPath(layout.pocket)" class="pocket" fill-rule="evenodd" :stroke-width="px" />
          </g>

          <!-- Pocket selection -->
          <g v-if="pocket" class="sel">
            <g :transform="`translate(${m.selection.cx} ${m.selection.cy}) rotate(${m.selection.rotation_deg})`">
              <rect
                v-if="m.selection.kind === 'rect'"
                :x="-m.selection.w / 2"
                :y="-m.selection.h / 2"
                :width="m.selection.w"
                :height="m.selection.h"
                :rx="Math.min(m.selection.corner_radius, m.selection.w / 2, m.selection.h / 2)"
                class="body"
                :stroke-width="2 * px"
                @pointerdown="begin($event, { kind: 'move', obj: m.selection })"
              />
              <circle
                v-else
                :r="m.selection.r"
                class="body"
                :stroke-width="2 * px"
                @pointerdown="begin($event, { kind: 'move', obj: m.selection })"
              />
            </g>
            <template v-if="m.selection.kind === 'rect'">
              <rect
                v-for="(c, i) in CORNERS"
                :key="i"
                v-bind="(([x, y]) => ({ x: x - 5 * px, y: y - 5 * px }))(selCorner(m.selection, ...c))"
                :width="10 * px"
                :height="10 * px"
                class="handle resize"
                :stroke-width="1.5 * px"
                @pointerdown="begin($event, { kind: 'resize', obj: m.selection })"
              />
            </template>
            <circle
              v-else
              :cx="selCorner(m.selection)[0]"
              :cy="selCorner(m.selection)[1]"
              :r="6 * px"
              class="handle resize"
              :stroke-width="1.5 * px"
              @pointerdown="begin($event, { kind: 'resize', obj: m.selection })"
            />
          </g>

          <!-- Shapes -->
          <g v-else class="shapes">
            <g
              v-for="(s, i) in m.shapes"
              :key="i"
              :class="{ selected: selectedShape === i }"
              :transform="`translate(${s.cx} ${s.cy}) rotate(${s.angle_deg || 0})`"
            >
              <rect
                v-if="s.kind === 'rect'"
                :x="-s.w / 2"
                :y="-s.h / 2"
                :width="s.w"
                :height="s.h"
                class="body"
                :stroke-width="1.5 * px"
                @pointerdown="selectedShape = i; begin($event, { kind: 'move', obj: s })"
              />
              <circle
                v-else
                :r="s.r"
                class="body"
                :stroke-width="1.5 * px"
                @pointerdown="selectedShape = i; begin($event, { kind: 'move', obj: s })"
              />
            </g>
            <template v-if="selectedShape !== null && m.shapes[selectedShape]">
              <template v-if="m.shapes[selectedShape].kind === 'rect'">
                <rect
                  v-for="(c, i) in CORNERS"
                  :key="i"
                  v-bind="(([x, y]) => ({ x: x - 5 * px, y: y - 5 * px }))(selCorner(m.shapes[selectedShape], ...c))"
                  :width="10 * px"
                  :height="10 * px"
                  class="handle resize"
                  :stroke-width="1.5 * px"
                  @pointerdown="begin($event, { kind: 'resize', obj: m.shapes[selectedShape] })"
                />
                <circle
                  v-bind="(([cx, cy]) => ({ cx, cy }))(fromLocal([0, -(m.shapes[selectedShape].h / 2 + 18 * px)], [m.shapes[selectedShape].cx, m.shapes[selectedShape].cy], m.shapes[selectedShape].angle_deg || 0))"
                  :r="6 * px"
                  class="handle turn"
                  :stroke-width="1.5 * px"
                  @pointerdown="
                    begin($event, {
                      kind: 'rotate',
                      target: 'shape',
                      obj: m.shapes[selectedShape],
                      centre: [m.shapes[selectedShape].cx, m.shapes[selectedShape].cy],
                    })
                  "
                ><title>Turn this rectangle</title></circle>
              </template>
              <circle
                v-else
                :cx="selCorner(m.shapes[selectedShape])[0]"
                :cy="selCorner(m.shapes[selectedShape])[1]"
                :r="6 * px"
                class="handle resize"
                :stroke-width="1.5 * px"
                @pointerdown="begin($event, { kind: 'resize', obj: m.shapes[selectedShape] })"
              />
            </template>
            <rect
              v-if="tool"
              x="0"
              y="0"
              :width="sheet[0]"
              :height="sheet[1]"
              class="draw-area"
              @pointerdown="startDraw"
            />
            <g v-if="drawPreview" :transform="`translate(${drawPreview.cx} ${drawPreview.cy}) rotate(${drawPreview.angle_deg || 0})`">
              <circle v-if="drawPreview.kind === 'circle'" :r="drawPreview.r" class="body preview" :stroke-width="1.5 * px" />
              <rect
                v-else
                :x="-drawPreview.w / 2"
                :y="-drawPreview.h / 2"
                :width="drawPreview.w"
                :height="drawPreview.h"
                class="body preview"
                :stroke-width="1.5 * px"
              />
            </g>
          </g>

          <!-- Hook grid: rails and pegboard holes, draggable as a whole -->
          <g
            v-if="layout"
            class="grid"
            :class="{ stale: layout.stale }"
            :transform="`translate(${gridShift[0]} ${gridShift[1]})`"
          >
            <circle
              v-for="(h, i) in layout.holes.filter((h) => !h[2])"
              :key="'o' + i"
              :cx="h[0]"
              :cy="h[1]"
              :r="layout.hole_r"
              class="hole"
              :stroke-width="1.2 * px"
            />
            <g class="grab" @pointerdown="begin($event, { kind: 'grid', obj: m.hook_offset })">
              <title>Drag to move the hooks</title>
              <path :d="polyPath(layout.rails)" class="rail" :stroke-width="1.2 * px" />
              <circle
                v-for="(h, i) in layout.holes.filter((h) => h[2])"
                :key="'u' + i"
                :cx="h[0]"
                :cy="h[1]"
                :r="layout.hole_r"
                class="hole used"
                :stroke-width="1.2 * px"
              />
            </g>
          </g>

          <!-- Up on the pegboard: arrow + rotation handle -->
          <g v-if="valid" class="up">
            <line
              :x1="origin[0]"
              :y1="origin[1]"
              :x2="upTip(px)[0]"
              :y2="upTip(px)[1]"
              :stroke-width="2 * px"
              :stroke-dasharray="`${5 * px} ${4 * px}`"
            />
            <circle
              :cx="upTip(px)[0]"
              :cy="upTip(px)[1]"
              :r="9 * px"
              class="handle turn"
              :stroke-width="2 * px"
              @pointerdown="begin($event, { kind: 'rotate', target: 'mount', obj: null, centre: origin })"
            ><title>Drag to turn: this direction is up on the pegboard</title></circle>
            <text
              :x="upTip(px)[0]"
              :y="upTip(px)[1]"
              :font-size="11 * px"
              text-anchor="middle"
              dominant-baseline="central"
            >↑</text>
          </g>
        </template>
      </ZoomStage>
      <ul class="legend" aria-label="Legend">
        <li><span class="sw sw-tool" /> Tool outline</li>
        <li v-if="pocket"><span class="sw sw-sel" /> Your selection</li>
        <li v-else><span class="sw sw-sel" /> Your pegs</li>
        <li><span class="sw sw-holder" /> Holder</li>
        <li v-if="pocket"><span class="sw sw-pocket" /> Pocket</li>
        <li><span class="sw sw-rail" /> Hook slots</li>
        <li><span class="sw sw-hole used" /> Holes the hooks use</li>
        <li><span class="sw sw-hole" /> Other pegboard holes</li>
        <li><span class="sw sw-up">↑</span> Up on the pegboard</li>
      </ul>
    </div>

    <aside class="side">
      <fieldset :disabled="busy">
        <div class="seg" role="radiogroup" aria-label="Mode">
          <button :class="{ on: pocket }" role="radio" :aria-checked="pocket" @click="setMode('pocket')">Pocket</button>
          <button :class="{ on: !pocket }" role="radio" :aria-checked="!pocket" @click="setMode('shapes')">Pegs</button>
        </div>
        <p class="muted small">
          <template v-if="pocket">
            A block with a tool-shaped pocket. Place the rectangle or circle over the part of the tool to hold.
          </template>
          <template v-else>Pegs the tool hangs on. Pick a shape, then drag on the photo to draw it.</template>
        </p>

        <div v-if="pocket" class="row">
          <div class="seg small-seg">
            <button :class="{ on: m.selection.kind === 'rect' }" @click="setKind('rect')">Rectangle</button>
            <button :class="{ on: m.selection.kind === 'circle' }" @click="setKind('circle')">Circle</button>
          </div>
          <label v-if="m.selection.kind === 'rect'" class="inline small">
            Corners <input v-model.number="m.selection.corner_radius" type="number" min="0" max="50" step="1" /> mm
          </label>
        </div>
        <div v-else class="row">
          <button :class="{ on: tool === 'circle' }" @click="tool = tool === 'circle' ? null : 'circle'">+ Circle</button>
          <button :class="{ on: tool === 'rect' }" @click="tool = tool === 'rect' ? null : 'rect'">+ Rectangle</button>
          <button v-if="selectedShape !== null" class="danger" @click="removeShape">Delete</button>
          <label class="check small"><input v-model="showOutline" type="checkbox" /> Outline</label>
        </div>
        <p v-if="!pocket && !m.shapes.length" class="note small">Draw at least one peg.</p>

        <div class="field">
          <label>Up on the pegboard <strong class="value">{{ rotation.toFixed(0) }}°</strong></label>
          <div class="row">
            <button title="Turn 90° left" @click="rotation -= 90">↺ 90°</button>
            <input v-model.number="rotation" type="range" min="-180" max="180" step="1" aria-label="Rotation" />
            <button title="Turn 90° right" @click="rotation += 90">↻ 90°</button>
          </div>
        </div>

        <div class="field">
          <label for="depth">
            {{ pocket ? 'Pocket depth' : 'Peg length' }} <strong class="value">{{ m.depth }} mm</strong>
          </label>
          <input id="depth" v-model.number="m.depth" type="range" min="1" max="50" step="0.5" />
          <span v-if="pocket" class="muted small">About the tool's thickness.</span>
        </div>
        <div class="grid2">
          <label class="small">
            {{ pocket ? 'Floor' : 'Back plate' }}
            <span class="unit"><input v-model.number="m.floor" type="number" min="0.6" max="10" step="0.2" /> mm</span>
          </label>
          <label v-if="pocket" class="small">
            Clearance
            <span class="unit"><input v-model.number="m.clearance" type="number" min="0" max="5" step="0.1" /> mm</span>
          </label>
        </div>
        <div v-if="pocket" class="field">
          <label class="check"><input v-model="m.recess" type="checkbox" /> Recess (tool drops behind a lip)</label>
          <label v-if="m.recess" class="small">
            Drop
            <span class="unit"><input v-model.number="m.recess_drop" type="number" min="0.5" max="15" step="0.5" /> mm</span>
          </label>
        </div>

        <div class="field">
          <label>Hooks</label>
          <div class="row">
            <div class="seg small-seg">
              <button
                v-for="w in ['top', 'middle', 'bottom']"
                :key="w"
                :class="{ on: hookPreset === w }"
                :disabled="!layout"
                @click="setHookY(w)"
              >
                {{ w[0].toUpperCase() + w.slice(1) }}
              </button>
            </div>
            <button :disabled="m.hook_offset[0] === 0" title="Centre the hooks sideways" @click="m.hook_offset = [0, m.hook_offset[1]]">
              ↔ Centre
            </button>
          </div>
          <span class="muted small">
            Drag the purple slots or green holes on the photo to move the hooks.
            <template v-if="m.hook_offset[0] || (m.hook_offset[1] && !hookPreset)">
              Moved {{ m.hook_offset[0] }} mm sideways, {{ m.hook_offset[1] }} mm up.
            </template>
          </span>
        </div>
        <div class="grid2">
          <label class="check small"><input v-model="m.include_hooks" type="checkbox" /> Hooks in download</label>
          <label class="small">
            Max hooks <input v-model.number="m.max_hooks" type="number" min="1" max="8" step="1" class="short" />
          </label>
        </div>
        <details class="small">
          <summary>Pegboard</summary>
          <div class="grid2 pad">
            <label>Hole Ø <span class="unit"><input v-model.number="m.pegboard.hole_d" type="number" min="4" max="10" step="0.05" /> mm</span></label>
            <label>Thickness <span class="unit"><input v-model.number="m.pegboard.board_t" type="number" min="2" max="8" step="0.05" /> mm</span></label>
            <label>Hole spacing <span class="unit"><input v-model.number="m.pegboard.pitch" type="number" min="15" max="50" step="0.1" /> mm</span></label>
          </div>
        </details>
      </fieldset>

      <div v-if="layout" class="summary small">
        <p>
          Holder {{ layout.size_mm[0] }} × {{ layout.size_mm[1] }} × {{ layout.size_mm[2] }} mm,
          {{ layout.hook_count }} hook{{ layout.hook_count > 1 ? 's' : '' }}
          <span class="muted">(filled holes)</span>.
        </p>
        <p v-for="w in layout.warnings" :key="w" class="warn">{{ w }}</p>
      </div>
      <p v-if="layoutError" class="error-text small">{{ layoutError }}</p>
      <p v-if="project.status === 'error' && project.error" class="error-text small" role="alert">{{ project.error }}</p>

      <button class="primary big" :disabled="!valid || busy || !!layout?.warnings?.length" @click="generate">
        <template v-if="project.status === 'generating'"><span class="spinner" /> Generating… (up to a minute)</template>
        <template v-else>Generate 3D model</template>
      </button>
    </aside>
  </section>
</template>

<style scoped>
.mount-step {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 320px;
  gap: 16px;
}
@media (max-width: 800px) {
  .mount-step {
    grid-template-columns: 1fr;
  }
}
.viewer {
  padding: 8px;
  overflow: hidden;
}
.viewer {
  --c-tool: #d63384;
  --c-holder: #2a7fd4;
  --c-rail: #9b59b6;
  --c-hole: #1fa463;
}
.silhouette {
  fill: rgb(214 51 132 / 14%);
  stroke: var(--c-tool);
  pointer-events: none;
}
.silhouette.dim {
  fill: rgb(214 51 132 / 6%);
  stroke-dasharray: 2 1;
  opacity: 0.7;
}
.layout,
.grid {
  transition: opacity 0.15s;
}
.layout {
  pointer-events: none;
}
.layout.stale {
  opacity: 0.55;
}
.holder {
  fill: rgb(42 127 212 / 16%);
  stroke: var(--c-holder);
}
.pocket {
  fill: rgb(20 20 20 / 38%);
  stroke: rgb(20 20 20 / 70%);
}
.rail {
  fill: rgb(155 89 182 / 35%);
  stroke: var(--c-rail);
}
.hole {
  fill: rgb(0 0 0 / 18%);
  stroke: rgb(120 120 120 / 80%);
  pointer-events: none;
}
.hole.used {
  fill: var(--c-hole);
  stroke: #fff;
  pointer-events: auto;
}
.grab {
  cursor: move;
}
.legend {
  list-style: none;
  margin: 8px 4px 2px;
  padding: 0;
  display: flex;
  flex-wrap: wrap;
  gap: 4px 14px;
  font-size: 12px;
  color: var(--muted);
}
.legend li {
  display: flex;
  align-items: center;
  gap: 5px;
}
.sw {
  display: inline-block;
  width: 14px;
  height: 10px;
  border-radius: 2px;
  border: 1.5px solid;
}
.sw-tool {
  border-color: var(--c-tool);
  background: rgb(214 51 132 / 14%);
}
.sw-sel {
  border-color: var(--accent);
}
.sw-holder {
  border-color: var(--c-holder);
  background: rgb(42 127 212 / 16%);
}
.sw-pocket {
  border-color: var(--muted);
  background: rgb(20 20 20 / 38%);
}
.sw-rail {
  border-color: var(--c-rail);
  background: rgb(155 89 182 / 35%);
}
.sw-hole {
  width: 10px;
  border-radius: 50%;
  border-color: rgb(120 120 120 / 80%);
  background: rgb(0 0 0 / 18%);
}
.sw-hole.used {
  border-color: #fff;
  background: var(--c-hole);
}
.sw-up {
  border: 0;
  width: auto;
  height: auto;
  color: var(--accent);
  font-weight: 700;
}
.sel .body,
.shapes .body {
  fill: rgb(255 255 255 / 4%);
  stroke: var(--accent);
  cursor: move;
}
.shapes .selected .body {
  fill: rgb(217 105 43 / 25%);
}
.body.preview {
  pointer-events: none;
  stroke-dasharray: 3 2;
}
.handle {
  fill: #fff;
  stroke: var(--accent);
}
.handle.resize {
  cursor: nwse-resize;
}
.handle.turn {
  cursor: grab;
}
.draw-area {
  fill: transparent;
  cursor: crosshair;
}
.up line {
  stroke: var(--accent);
  pointer-events: none;
}
.up text {
  fill: var(--accent);
  font-weight: 700;
  pointer-events: none;
}
.side {
  display: flex;
  flex-direction: column;
  gap: 14px;
}
fieldset {
  border: 0;
  padding: 0;
  margin: 0;
  display: flex;
  flex-direction: column;
  gap: 14px;
  min-width: 0;
}
.side p {
  margin: 0;
}
.seg {
  display: flex;
  border: 1px solid var(--border);
  border-radius: 8px;
  overflow: hidden;
}
.seg button {
  flex: 1;
  justify-content: center;
  border: 0;
  border-radius: 0;
}
.small-seg {
  flex: 0 0 auto;
}
button.on {
  background: var(--accent-soft);
  color: var(--text);
  border-color: var(--accent);
}
.seg button.on {
  background: var(--accent);
  color: var(--accent-text);
}
.field {
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.field > label:first-child:not(.check) {
  display: flex;
  justify-content: space-between;
}
.field .row {
  flex-wrap: nowrap;
}
input[type='range'] {
  flex: 1;
  width: 100%;
  min-width: 0;
  accent-color: var(--accent);
}
input[type='number'] {
  font: inherit;
  color: var(--text);
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 3px 6px;
  width: 64px;
}
input.short {
  width: 48px;
}
.inline {
  display: flex;
  align-items: center;
  gap: 4px;
}
.inline input {
  width: 52px;
}
.grid2 {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 10px;
}
.grid2 label {
  display: flex;
  flex-direction: column;
  gap: 2px;
}
.grid2 label.check {
  flex-direction: row;
  align-items: center;
}
.unit {
  display: flex;
  align-items: center;
  gap: 4px;
}
.pad {
  padding-top: 8px;
}
.check {
  display: flex;
  gap: 6px;
  align-items: center;
}
.value {
  font-variant-numeric: tabular-nums;
}
.note,
.summary {
  background: var(--surface-2);
  border-radius: 8px;
  padding: 8px 10px;
}
.summary {
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.warn {
  color: var(--warn);
}
.big {
  justify-content: center;
  padding: 10px 14px;
}
details summary {
  cursor: pointer;
}
.small {
  font-size: 13px;
}
</style>
