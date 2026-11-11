<script setup>
import { toasts } from '../toasts.js'
</script>

<template>
  <div class="toasts" aria-live="polite">
    <div v-for="t in toasts" :key="t.id" class="toast card" :class="t.kind">{{ t.message }}</div>
  </div>
</template>

<style scoped>
.toasts {
  position: fixed;
  bottom: 16px;
  right: 16px;
  left: 16px;
  display: flex;
  flex-direction: column;
  align-items: flex-end;
  gap: 8px;
  pointer-events: none;
  z-index: 50;
}
.toast {
  padding: 10px 14px;
  max-width: 420px;
  pointer-events: auto;
}
.toast.error {
  border-color: var(--danger);
  color: var(--danger);
}
</style>
