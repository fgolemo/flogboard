<script setup>
defineProps({ project: { type: Object, required: true } })
</script>

<template>
  <section class="card placeholder">
    <h2>Mount</h2>
    <p class="muted">
      Here you will pick the part of the tool to hold (rectangle or circle, or pegs in shapes mode), its orientation and
      depth, then generate the model. Not built yet.
    </p>
  </section>
</template>

<style scoped>
.placeholder {
  padding: 24px;
}
</style>
