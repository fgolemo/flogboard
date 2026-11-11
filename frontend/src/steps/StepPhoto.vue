<script setup>
import { computed, ref } from 'vue'
import { api } from '../api.js'
import { isBusy } from '../status.js'
import { toast } from '../toasts.js'

const props = defineProps({ project: { type: Object, required: true } })
const emit = defineEmits(['changed'])
const input = ref(null)
const uploading = ref(false)

const photo = computed(() => props.project.photo)
const paper = computed(() => props.project.paper)
const quad = computed(() => paper.value?.corners?.map((c) => c.join(',')).join(' '))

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
      <svg
        v-if="photo"
        :viewBox="`0 0 ${photo.width} ${photo.height}`"
        preserveAspectRatio="xMidYMid meet"
        class="stage"
        role="img"
        aria-label="Photo with the detected paper"
      >
        <image :href="api.fileUrl(project.id, 'photo.jpg', project.updated_at)" :width="photo.width" :height="photo.height" />
        <polygon v-if="quad" :points="quad" class="quad" :class="{ guess: paper && !paper.found }" />
      </svg>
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
        <p class="muted small">Fixing the paper corners by hand comes with the outline editor.</p>
      </div>
      <div class="row">
        <button :disabled="uploading || isBusy(project)" @click="input.click()">
          <span v-if="uploading" class="spinner" /> {{ photo ? 'Replace photo' : 'Upload photo' }}
        </button>
        <button v-if="photo && project.status === 'error'" :disabled="isBusy(project)" @click="retry">Retry</button>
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
.stage {
  width: 100%;
  max-height: 72vh;
}
.quad {
  fill: rgb(217 105 43 / 12%);
  stroke: var(--accent);
  stroke-width: 12;
  stroke-linejoin: round;
}
.quad.guess {
  stroke-dasharray: 40 30;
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
