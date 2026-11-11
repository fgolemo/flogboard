<script setup>
import { computed } from 'vue'
import { api } from '../api.js'

const props = defineProps({ project: { type: Object, required: true } })
const model = computed(() => props.project.model)
</script>

<template>
  <section class="card download">
    <h2>Download</h2>
    <template v-if="model">
      <p>
        Holder {{ model.size_mm.join(' × ') }} mm, {{ model.volume_cm3 }} cm³,
        {{ model.include_hooks ? `${model.hooks} hook(s) included` : 'holder only' }}.
      </p>
      <div class="row">
        <a class="button primary" :href="api.downloadUrl(project.id, '3mf')">3MF (Bambu Studio)</a>
        <a class="button" :href="api.downloadUrl(project.id, 'zip')">STL files (zip)</a>
      </div>
      <p class="muted small">Print the holder on its back and the hooks lying on their side, as placed. No supports.</p>
    </template>
    <p v-else class="muted">No model yet. Generate it in the Mount step.</p>
  </section>
</template>

<style scoped>
.download {
  padding: 24px;
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.download p {
  margin: 0;
}
.small {
  font-size: 13px;
}
</style>
