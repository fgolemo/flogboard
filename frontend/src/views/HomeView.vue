<script setup>
import { onMounted, ref } from 'vue'
import { api } from '../api.js'
import { toast } from '../toasts.js'
import NewProject from '../components/NewProject.vue'
import ProjectCard from '../components/ProjectCard.vue'

const projects = ref([])
const loading = ref(true)

async function load() {
  try {
    projects.value = await api.listProjects()
  } catch (e) {
    toast(e.message, 'error')
  } finally {
    loading.value = false
  }
}

async function remove(project) {
  if (!confirm(`Delete "${project.name}"? Its photo and generated files are removed too.`)) return
  try {
    await api.deleteProject(project.id)
    projects.value = projects.value.filter((p) => p.id !== project.id)
  } catch (e) {
    toast(e.message, 'error')
  }
}

onMounted(load)
</script>

<template>
  <main class="page">
    <h1>Projects</h1>
    <div class="grid">
      <NewProject />
      <ProjectCard v-for="p in projects" :key="p.id" :project="p" @delete="remove" />
    </div>
    <p v-if="!loading && !projects.length" class="muted">No projects yet. Start with a photo of a tool.</p>
  </main>
</template>

<style scoped>
h1 {
  margin-bottom: 16px;
}
.grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
  gap: 16px;
}
</style>
