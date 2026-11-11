<script setup>
import { computed, defineAsyncComponent } from 'vue'
import { api } from '../api.js'

// three.js is big: load it only when a model is shown.
const ModelPreview = defineAsyncComponent(() => import('../components/ModelPreview.vue'))

const props = defineProps({ project: { type: Object, required: true } })
const model = computed(() => props.project.model)
</script>

<template>
  <section v-if="model" class="download-step">
    <div class="card viewer">
      <ModelPreview
        :url="api.previewUrl(project.id, project.updated_at)"
        :hook-positions="model.hook_positions"
        :pegboard="project.mount?.pegboard"
      />
    </div>
    <aside class="side">
      <p>
        Holder <strong>{{ model.size_mm.join(' × ') }} mm</strong>, {{ model.volume_cm3 }} cm³.
        <br />
        {{ model.hooks }} hook{{ model.hooks > 1 ? 's' : '' }}
        {{ model.include_hooks ? 'included in the download' : '(not in the download: you have them already)' }}.
      </p>
      <div class="row">
        <a class="button primary" :href="api.downloadUrl(project.id, '3mf')">3MF (Bambu Studio)</a>
        <a class="button" :href="api.downloadUrl(project.id, 'zip')">STL files (zip)</a>
      </div>
      <p class="muted small">
        Parts are already laid out flat: the holder on its back, hooks on their side. No supports needed.
      </p>
      <details class="small">
        <summary>How to hang it</summary>
        <ol>
          <li>Tilt a hook, put its upper arc through a pegboard hole and swing it down until the lower arc goes into the hole below.</li>
          <li>Hang the other hooks the same way, one hole apart (filled holes in the Mount step).</li>
          <li>Slide the holder down onto the hooks from above.</li>
        </ol>
      </details>
      <p class="muted small">Drag to orbit, scroll to zoom. Changing anything in an earlier step discards this model.</p>
    </aside>
  </section>
  <section v-else class="card empty">
    <p class="muted">No model yet. Generate it in the Mount step.</p>
  </section>
</template>

<style scoped>
.download-step {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 320px;
  gap: 16px;
}
@media (max-width: 800px) {
  .download-step {
    grid-template-columns: 1fr;
  }
}
.viewer {
  overflow: hidden;
}
.side {
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.side p {
  margin: 0;
}
ol {
  margin: 6px 0 0;
  padding-left: 18px;
}
summary {
  cursor: pointer;
}
.empty {
  padding: 24px;
}
.small {
  font-size: 13px;
}
</style>
