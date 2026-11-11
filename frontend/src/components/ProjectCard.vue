<script setup>
import { computed } from 'vue'
import { ago, statusLabel, STEPS } from '../status.js'

const props = defineProps({ project: { type: Object, required: true } })
const emit = defineEmits(['delete'])
const status = computed(() => statusLabel(props.project.status))
const step = computed(() => STEPS.find((s) => s.key === props.project.step)?.label)
</script>

<template>
  <article class="project card">
    <router-link :to="{ name: 'project', params: { id: project.id } }" class="open">
      <div class="thumb">
        <img v-if="project.thumbnail" :src="`${project.thumbnail}?v=${project.updated_at}`" alt="" loading="lazy" />
        <span v-else class="muted">No photo</span>
      </div>
      <div class="meta">
        <h3 :title="project.name">{{ project.name }}</h3>
        <div class="row">
          <span class="badge" :class="status[1]">{{ status[0] }}</span>
          <span class="muted small">{{ step }} · {{ ago(project.updated_at) }}</span>
        </div>
      </div>
    </router-link>
    <button class="ghost danger del" title="Delete project" aria-label="Delete project" @click="emit('delete', project)">
      ✕
    </button>
  </article>
</template>

<style scoped>
.project {
  position: relative;
  overflow: hidden;
}
.open {
  display: block;
  color: inherit;
  text-decoration: none;
}
.thumb {
  aspect-ratio: 4 / 3;
  background: var(--surface-2);
  display: grid;
  place-items: center;
  overflow: hidden;
}
.thumb img {
  width: 100%;
  height: 100%;
  object-fit: cover;
}
.meta {
  padding: 10px 12px 12px;
  display: flex;
  flex-direction: column;
  gap: 4px;
}
h3 {
  font-size: 15px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.small {
  font-size: 12px;
}
.del {
  position: absolute;
  top: 6px;
  right: 6px;
  background: var(--surface);
  padding: 2px 8px;
  opacity: 0.85;
}
</style>
