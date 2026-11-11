<script setup>
import { ref } from 'vue'
import { useRouter } from 'vue-router'
import { api } from '../api.js'
import { toast } from '../toasts.js'

const router = useRouter()
const name = ref('')
const busy = ref(false)
const dragging = ref(false)
const input = ref(null)

async function start(file) {
  if (!file || busy.value) return
  busy.value = true
  try {
    const title = name.value.trim() || file.name.replace(/\.[^.]+$/, '') || 'Untitled'
    const project = await api.createProject(title)
    try {
      await api.uploadPhoto(project.id, file)
    } catch (e) {
      toast(`Upload failed: ${e.message}`, 'error')
    }
    router.push({ name: 'project', params: { id: project.id } })
  } catch (e) {
    toast(e.message, 'error')
  } finally {
    busy.value = false
  }
}

function onDrop(e) {
  dragging.value = false
  start(e.dataTransfer?.files?.[0])
}
</script>

<template>
  <div
    class="new card"
    :class="{ dragging }"
    @dragover.prevent="dragging = true"
    @dragleave="dragging = false"
    @drop.prevent="onDrop"
  >
    <h3>New project</h3>
    <input v-model="name" type="text" placeholder="Name (optional)" aria-label="Project name" />
    <button class="primary" :disabled="busy" @click="input.click()">
      <span v-if="busy" class="spinner" />
      {{ busy ? 'Uploading…' : 'Choose photo' }}
    </button>
    <p class="muted hint">or drop a photo here. Tool on a sheet of letter paper, all four corners visible, shot from straight above.</p>
    <input
      ref="input"
      class="file"
      type="file"
      accept="image/jpeg,image/png,image/webp,image/heic,image/heif,.heic,.heif"
      data-testid="photo-input"
      @change="start($event.target.files[0])"
    />
  </div>
</template>

<style scoped>
.new {
  padding: 18px;
  display: flex;
  flex-direction: column;
  gap: 10px;
  border-style: dashed;
  min-height: 260px;
}
.new.dragging {
  border-color: var(--accent);
  background: var(--accent-soft);
}
.new button {
  justify-content: center;
}
.hint {
  font-size: 13px;
  margin: 0;
}
.file {
  display: none;
}
</style>
