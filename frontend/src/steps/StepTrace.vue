<script setup>
// Outline editor: drag / add / delete points, grow-shrink and detail sliders, undo, reset, export.
// Every change is saved to the server right away (PUT /trace), so it survives a reload.
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { api } from '../api.js'
import { toast } from '../toasts.js'
import ZoomStage from '../components/ZoomStage.vue'

const props = defineProps({ project: { type: Object, required: true } })
const emit = defineEmits(['changed'])

const stage = ref(null)
const trace = computed(() => props.project.trace)
const sheet = computed(() => props.project.paper?.sheet_mm || trace.value?.polygon?.sheet_mm || [215.9, 279.4])

// Local, editable copy of the saved state.
const poly = ref(null) // { exterior: [[x, y]...], holes: [[[x, y]...]...] }
const offset = ref(0)
const tolerance = ref(0.5)
const edited = ref(false)
const selected = ref(null) // { r, i }: ring (0 = outside, 1.. = holes) and point index
const original = ref(null)
const showOriginal = ref(true)
const pending = ref(0)
const history = []
const canUndo = ref(false)
let drag = null
let sliderTimer = null

const clone = (x) => JSON.parse(JSON.stringify(x))
const rings = computed(() => (poly.value ? [poly.value.exterior, ...poly.value.holes] : []))
const nPoints = computed(() => rings.value.reduce((n, r) => n + r.length, 0))
const ringPath = (pts) => 'M' + pts.map((p) => `${p[0]},${p[1]}`).join('L') + 'Z'
const outlinePath = computed(() => rings.value.map(ringPath).join(' '))
const originalPath = computed(() =>
  original.value ? [original.value.exterior, ...original.value.holes].map(ringPath).join(' ') : '',
)
const signed = (v) => (v > 0 ? '+' : v < 0 ? '−' : '±') + Math.abs(v).toFixed(1)

function load(t) {
  if (!t) return
  const same = poly.value && t.polygon.exterior.length === poly.value.exterior.length
  poly.value = { exterior: clone(t.polygon.exterior), holes: clone(t.polygon.holes || []) }
  offset.value = t.offset_mm
  tolerance.value = t.tolerance_mm
  edited.value = !!t.edited
  if (!same) selected.value = null
}

// Follow the server unless the user is in the middle of something.
watch(trace, (t) => {
  if (!drag && !pending.value && !sliderTimer) load(t)
}, { immediate: true })

async function fetchOriginal() {
  try {
    original.value = (await api.getTrace(props.project.id, true)).original
  } catch {
    original.value = null
  }
}
watch(() => JSON.stringify(props.project.paper?.corners), fetchOriginal, { immediate: true })

// ------------------------------------------------------------------ saving

const snapshot = () => ({
  offset_mm: offset.value,
  tolerance_mm: tolerance.value,
  edited: edited.value,
  polygon: clone(poly.value),
})

function remember(state = snapshot()) {
  history.push(state)
  if (history.length > 100) history.shift()
  canUndo.value = true
}

let chain = Promise.resolve()
function save(body, request = (b) => api.putTrace(props.project.id, b)) {
  pending.value++
  chain = chain
    .then(() => request(body))
    .then((res) => {
      if (pending.value === 1 && !drag) load(res.trace)
      emit('changed', res)
    })
    .catch((e) => {
      toast(`Could not save the outline: ${e.message}`, 'error')
      load(trace.value)
    })
    .finally(() => pending.value--)
  return chain
}

const savePolygon = () =>
  save({ offset_mm: offset.value, tolerance_mm: tolerance.value, polygon: { ...poly.value, sheet_mm: sheet.value } })

function restore(s) {
  offset.value = s.offset_mm
  tolerance.value = s.tolerance_mm
  edited.value = s.edited
  poly.value = clone(s.polygon)
  selected.value = null
  if (s.edited) savePolygon()
  else save({ offset_mm: s.offset_mm, tolerance_mm: s.tolerance_mm })
}

function undo() {
  const s = history.pop()
  canUndo.value = history.length > 0
  if (s) restore(s)
}

function reset() {
  remember()
  selected.value = null
  save(null, () => api.resetTrace(props.project.id))
}

// Sliders re-derive the outline from the traced original on the server (debounced while dragging).
function slide() {
  if (!sliderTimer) remember({ ...snapshot(), offset_mm: trace.value.offset_mm, tolerance_mm: trace.value.tolerance_mm })
  clearTimeout(sliderTimer)
  sliderTimer = setTimeout(() => {
    sliderTimer = null
    selected.value = null
    save({ offset_mm: offset.value, tolerance_mm: tolerance.value })
  }, 250)
}

// ------------------------------------------------------------------ point edits

const clamp = ([x, y]) => [
  Math.min(Math.max(x, 0), sheet.value[0]),
  Math.min(Math.max(y, 0), sheet.value[1]),
]
const ring = (r) => (r === 0 ? poly.value.exterior : poly.value.holes[r - 1])

function grab(e, r, i) {
  if (e.button !== 0) return
  e.stopPropagation()
  e.target.setPointerCapture(e.pointerId)
  selected.value = { r, i }
  drag = { r, i, before: snapshot(), moved: false }
}

function dragMove(e) {
  if (!drag) return
  ring(drag.r)[drag.i] = clamp(stage.value.toSvg(e))
  drag.moved = true
}

function drop() {
  if (!drag) return
  const d = drag
  drag = null
  if (!d.moved) return
  remember(d.before)
  edited.value = true
  savePolygon()
}

function nearestSegment([x, y]) {
  let best = { d: Infinity }
  rings.value.forEach((pts, r) => {
    pts.forEach((a, i) => {
      const b = pts[(i + 1) % pts.length]
      const [dx, dy] = [b[0] - a[0], b[1] - a[1]]
      const t = Math.min(1, Math.max(0, ((x - a[0]) * dx + (y - a[1]) * dy) / (dx * dx + dy * dy || 1)))
      const p = [a[0] + t * dx, a[1] + t * dy]
      const d = Math.hypot(p[0] - x, p[1] - y)
      if (d < best.d) best = { d, r, i: i + 1, p }
    })
  })
  return best
}

function insert(e) {
  const s = nearestSegment(stage.value.toSvg(e))
  if (!s.p) return
  remember()
  ring(s.r).splice(s.i, 0, s.p)
  selected.value = { r: s.r, i: s.i }
  edited.value = true
  savePolygon()
}

function removePoint() {
  const s = selected.value
  if (!s) return
  if (s.r === 0 && poly.value.exterior.length <= 3) {
    toast('The outline needs at least 3 points.')
    return
  }
  remember()
  if (s.r > 0 && ring(s.r).length <= 3) {
    poly.value.holes.splice(s.r - 1, 1)
    toast('Hole removed.')
    selected.value = null
  } else {
    ring(s.r).splice(s.i, 1)
    selected.value = { r: s.r, i: s.i % ring(s.r).length }
  }
  edited.value = true
  savePolygon()
}

function removeHole() {
  const s = selected.value
  if (!s || s.r === 0) return
  remember()
  poly.value.holes.splice(s.r - 1, 1)
  selected.value = null
  edited.value = true
  savePolygon()
}

function key(e) {
  if (e.target.closest?.('input, textarea, select')) return
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') {
    e.preventDefault()
    undo()
  } else if (e.key === 'Delete' || e.key === 'Backspace') {
    if (selected.value) {
      e.preventDefault()
      removePoint()
    }
  } else if (e.key === 'Escape') {
    selected.value = null
  }
}
onMounted(() => window.addEventListener('keydown', key))
onBeforeUnmount(() => {
  window.removeEventListener('keydown', key)
  clearTimeout(sliderTimer)
})
</script>

<template>
  <section class="trace-step">
    <div class="viewer card">
      <ZoomStage
        v-if="poly"
        ref="stage"
        :width="sheet[0]"
        :height="sheet[1]"
        label="Straightened sheet with the traced outline"
        @tap="selected = null"
      >
        <template #default="{ px }">
          <image
            :href="api.fileUrl(project.id, 'rectified.jpg', project.paper?.corners?.flat().join('_'))"
            :width="sheet[0]"
            :height="sheet[1]"
          />
          <path
            v-if="showOriginal && originalPath"
            :d="originalPath"
            class="original"
            fill="none"
            :stroke-width="1.2 * px"
            :stroke-dasharray="`${4 * px} ${3 * px}`"
          />
          <path :d="outlinePath" class="outline" fill-rule="evenodd" :stroke-width="2 * px" />
          <path
            :d="outlinePath"
            class="hit"
            :stroke-width="12 * px"
            @pointerdown.stop
            @dblclick="insert"
          >
            <title>Double-click to add a point</title>
          </path>
          <g class="handles">
            <template v-for="(pts, r) in rings" :key="r">
              <circle
                v-for="(p, i) in pts"
                :key="i"
                :cx="p[0]"
                :cy="p[1]"
                :r="(selected?.r === r && selected?.i === i ? 6 : 4) * px"
                :stroke-width="1.5 * px"
                :class="{ sel: selected?.r === r && selected?.i === i }"
                @pointerdown="grab($event, r, i)"
                @pointermove="dragMove"
                @pointerup="drop"
                @pointercancel="drop"
              />
            </template>
          </g>
        </template>
      </ZoomStage>
      <div v-else class="muted empty">Not traced yet.</div>
    </div>

    <aside v-if="poly" class="side">
      <div class="field">
        <label for="offset">
          Grow / shrink <strong class="value">{{ signed(offset) }} mm</strong>
        </label>
        <input id="offset" v-model.number="offset" type="range" min="-5" max="5" step="0.1" @input="slide" />
        <div class="scale muted"><span>smaller</span><span>bigger</span></div>
      </div>
      <div class="field">
        <label for="detail">
          Simplify <strong class="value">{{ tolerance.toFixed(1) }} mm</strong>
        </label>
        <input id="detail" v-model.number="tolerance" type="range" min="0" max="3" step="0.1" @input="slide" />
        <div class="scale muted"><span>more points</span><span>fewer points</span></div>
      </div>
      <p v-if="edited" class="note small">
        You edited points by hand. Moving a slider re-traces from the original outline and replaces those edits (Undo
        brings them back).
      </p>

      <p class="small">
        <strong>{{ nPoints }}</strong> points<template v-if="poly.holes.length">, {{ poly.holes.length }}
          hole{{ poly.holes.length > 1 ? 's' : '' }}</template>.
        <span v-if="pending" class="muted"><span class="spinner" /> Saving…</span>
      </p>

      <div class="row">
        <button :disabled="!canUndo" title="Undo (⌘Z / Ctrl+Z)" @click="undo">Undo</button>
        <button title="Back to the outline as traced" @click="reset">Reset</button>
        <button v-if="selected" class="danger" title="Delete or Backspace" @click="removePoint">Delete point</button>
        <button v-if="selected?.r > 0" class="danger" @click="removeHole">Remove hole</button>
      </div>

      <label class="check small">
        <input v-model="showOriginal" type="checkbox" /> Show the traced original (dashed)
      </label>

      <details class="help small">
        <summary>How to edit</summary>
        <ul>
          <li>Drag a point to move it.</li>
          <li>Double-click the outline to add a point.</li>
          <li>Click a point, then press Delete to remove it.</li>
          <li>Scroll or pinch to zoom, drag the photo to pan, click the % button to fit.</li>
        </ul>
      </details>

      <div>
        <p class="small muted">Download the outline</p>
        <div class="row">
          <a class="button" :href="api.exportUrl(project.id, 'svg', { v: project.updated_at })" download>SVG</a>
          <a class="button" :href="api.exportUrl(project.id, 'png', { v: project.updated_at })" download>PNG</a>
        </div>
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
  overflow: hidden;
}
.empty {
  padding: 40px;
  text-align: center;
}
.outline {
  fill: rgb(217 105 43 / 22%);
  stroke: var(--accent);
  stroke-linejoin: round;
  pointer-events: none;
}
.original {
  stroke: #2a7fd4;
  opacity: 0.8;
  pointer-events: none;
}
.hit {
  fill: none;
  stroke: transparent;
  pointer-events: stroke;
  cursor: copy;
}
.handles circle {
  fill: #fff;
  stroke: var(--accent);
  cursor: move;
}
.handles circle.sel {
  fill: var(--accent);
  stroke: #fff;
}
.side {
  display: flex;
  flex-direction: column;
  gap: 14px;
}
.side p {
  margin: 0;
}
.field label {
  display: flex;
  justify-content: space-between;
}
.field input[type='range'] {
  width: 100%;
  accent-color: var(--accent);
}
.value {
  font-variant-numeric: tabular-nums;
}
.scale {
  display: flex;
  justify-content: space-between;
  font-size: 12px;
}
.note {
  background: var(--accent-soft);
  border-radius: 8px;
  padding: 8px 10px;
}
.check {
  display: flex;
  gap: 6px;
  align-items: center;
}
.help ul {
  margin: 6px 0 0;
  padding-left: 18px;
}
.help summary {
  cursor: pointer;
}
.small {
  font-size: 13px;
}
</style>
