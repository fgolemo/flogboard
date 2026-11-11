<script setup>
import { computed, ref, watch } from 'vue'
import { api } from '../api.js'
import { isBusy } from '../status.js'
import { toast } from '../toasts.js'
import ZoomStage from '../components/ZoomStage.vue'

const props = defineProps({ project: { type: Object, required: true } })
const emit = defineEmits(['changed'])
const input = ref(null)
const uploading = ref(false)

const photo = computed(() => props.project.photo)
const paper = computed(() => props.project.paper)
const stage = ref(null)
const editing = ref(false)
const corners = ref([]) // working copy while fixing the corners, photo px
const submitted = ref(null) // corners sent for re-analysis, shown until the result is in
const shown = computed(
  () =>
    (editing.value ? corners.value : isBusy(props.project) && submitted.value ? submitted.value : paper.value?.corners) ||
    [],
)
const quad = computed(() => shown.value.map((c) => c.join(',')).join(' '))
const LABELS = ['top left', 'top right', 'bottom right', 'bottom left']
let drag = null

// The paper was not found: open the corner editor straight away on the guessed corners.
watch(
  () => props.project.status === 'error' && paper.value && !paper.value.found,
  (lost) => lost && startCorners(),
  { immediate: true },
)

function startCorners() {
  corners.value = (paper.value?.corners || defaultCorners()).map((c) => [...c])
  editing.value = true
}

function defaultCorners() {
  const { width: w, height: h } = photo.value
  return [[0.2 * w, 0.2 * h], [0.8 * w, 0.2 * h], [0.8 * w, 0.8 * h], [0.2 * w, 0.8 * h]]
}

function grab(e, i) {
  if (e.button !== 0) return
  e.stopPropagation()
  e.target.setPointerCapture(e.pointerId)
  drag = i
}

function dragMove(e) {
  if (drag === null) return
  const [x, y] = stage.value.toSvg(e)
  corners.value[drag] = [
    Math.min(Math.max(x, 0), photo.value.width),
    Math.min(Math.max(y, 0), photo.value.height),
  ]
}

async function applyCorners() {
  try {
    const result = await api.analyze(props.project.id, corners.value.map(([x, y]) => [x, y]))
    submitted.value = corners.value
    editing.value = false
    emit('changed', result)
  } catch (e) {
    toast(e.message, 'error')
  }
}

async function replace(file) {
  if (!file) return
  uploading.value = true
  try {
    emit('changed', await api.uploadPhoto(props.project.id, file))
  } catch (e) {
    toast(`Upload failed: ${e.message}`, 'error')
  } finally {
    uploading.value = false
  }
}

async function retry() {
  try {
    emit('changed', await api.analyze(props.project.id))
  } catch (e) {
    toast(e.message, 'error')
  }
}
</script>

<template>
  <section class="photo-step">
    <div class="viewer card">
      <ZoomStage
        v-if="photo"
        ref="stage"
        :width="photo.width"
        :height="photo.height"
        label="Photo with the detected paper"
      >
        <template #default="{ px }">
          <image
            :href="api.fileUrl(project.id, 'photo.jpg', `${photo.bytes}-${photo.width}`)"
            :width="photo.width"
            :height="photo.height"
          />
          <polygon
            v-if="quad"
            :points="quad"
            class="quad"
            :class="{ guess: paper && !paper.found && !editing }"
            :stroke-width="2 * px"
            :stroke-dasharray="paper && !paper.found && !editing ? `${8 * px} ${6 * px}` : null"
          />
          <g v-if="editing" class="corners">
            <g v-for="(c, i) in corners" :key="i">
              <circle :cx="c[0]" :cy="c[1]" :r="22 * px" class="ring" :stroke-width="1.5 * px" />
              <circle
                :cx="c[0]"
                :cy="c[1]"
                :r="22 * px"
                class="grip"
                @pointerdown="grab($event, i)"
                @pointermove="dragMove"
                @pointerup="drag = null"
                @pointercancel="drag = null"
              >
                <title>Drag to the {{ LABELS[i] }} corner of the paper</title>
              </circle>
              <path
                :d="`M${c[0] - 8 * px},${c[1]}H${c[0] + 8 * px}M${c[0]},${c[1] - 8 * px}V${c[1] + 8 * px}`"
                class="cross"
                :stroke-width="1.5 * px"
              />
            </g>
          </g>
        </template>
      </ZoomStage>
      <div v-else class="empty muted">No photo yet</div>
    </div>

    <aside class="side">
      <div v-if="project.status === 'analyzing'" class="row">
        <span class="spinner" /> Finding the paper and tracing the tool… This takes 10–20 s (longer on the first run).
      </div>
      <div v-else-if="project.status === 'error'" class="error-text" role="alert">{{ project.error }}</div>
      <div v-else-if="paper?.found">
        <p>
          Paper found ({{ paper.orientation }}, confidence {{ Math.round((paper.confidence ?? 1) * 100) }} %) and the
          tool traced.
        </p>
      </div>
      <div v-if="editing" class="corner-help">
        <p><strong>Fix the paper corners</strong></p>
        <p class="muted small">
          Drag each circle onto a corner of the sheet. Zoom in (scroll or pinch) to place them precisely. The tool is
          traced again afterwards, which replaces outline edits.
        </p>
        <div class="row">
          <button class="primary" :disabled="isBusy(project)" @click="applyCorners">Apply and re-trace</button>
          <button v-if="paper?.found" @click="editing = false">Cancel</button>
        </div>
      </div>
      <div class="row">
        <button :disabled="uploading || isBusy(project)" @click="input.click()">
          <span v-if="uploading" class="spinner" /> {{ photo ? 'Replace photo' : 'Upload photo' }}
        </button>
        <button v-if="photo && project.status === 'error'" :disabled="isBusy(project)" @click="retry">Retry</button>
        <button v-if="photo && !editing && paper" :disabled="isBusy(project)" @click="startCorners">
          Fix paper corners
        </button>
      </div>
      <input
        ref="input"
        class="file"
        type="file"
        accept="image/jpeg,image/png,image/webp,image/heic,image/heif,.heic,.heif"
        @change="replace($event.target.files[0])"
      />
      <p v-if="photo" class="muted small">{{ photo.width }} × {{ photo.height }} px, {{ photo.format }}</p>
    </aside>
  </section>
</template>

<style scoped>
.photo-step {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 300px;
  gap: 16px;
}
@media (max-width: 800px) {
  .photo-step {
    grid-template-columns: 1fr;
  }
}
.viewer {
  padding: 8px;
  min-height: 300px;
  display: grid;
  place-items: center;
}
.viewer > :deep(.zoom-stage) {
  width: 100%;
}
.quad {
  fill: rgb(217 105 43 / 12%);
  stroke: var(--accent);
  stroke-linejoin: round;
  pointer-events: none;
}
.corners .ring {
  fill: rgb(255 255 255 / 15%);
  stroke: var(--accent);
  pointer-events: none;
}
.corners .grip {
  fill: transparent;
  cursor: move;
}
.corners .cross {
  stroke: #fff;
  mix-blend-mode: difference;
  pointer-events: none;
}
.corner-help {
  display: flex;
  flex-direction: column;
  gap: 8px;
  background: var(--accent-soft);
  border-radius: 8px;
  padding: 10px 12px;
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
.file {
  display: none;
}
</style>
