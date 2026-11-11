<script setup>
import { STEPS } from '../status.js'

defineProps({
  current: { type: String, required: true },
  available: { type: Array, required: true },
})
const emit = defineEmits(['go'])
</script>

<template>
  <nav class="steps" aria-label="Steps">
    <button
      v-for="(s, i) in STEPS"
      :key="s.key"
      class="step"
      :class="{ current: s.key === current, done: available.includes(s.key) && s.key !== current }"
      :disabled="!available.includes(s.key)"
      :aria-current="s.key === current ? 'step' : undefined"
      @click="emit('go', s.key)"
    >
      <span class="n">{{ i + 1 }}</span> {{ s.label }}
    </button>
  </nav>
</template>

<style scoped>
.steps {
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
}
.step {
  border-radius: 999px;
  padding: 5px 14px 5px 6px;
}
.n {
  display: inline-grid;
  place-items: center;
  width: 22px;
  height: 22px;
  border-radius: 50%;
  background: var(--surface-2);
  font-size: 12px;
  font-weight: 600;
}
.current {
  border-color: var(--accent);
  background: var(--accent-soft);
}
.current .n {
  background: var(--accent);
  color: var(--accent-text);
}
.done .n {
  color: var(--ok);
}
</style>
