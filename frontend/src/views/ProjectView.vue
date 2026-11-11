<script setup>
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import { api } from '../api.js'
import { availableSteps, isBusy, statusLabel, STEPS } from '../status.js'
import { toast } from '../toasts.js'
import StepBar from '../components/StepBar.vue'
import StepPhoto from '../steps/StepPhoto.vue'
import StepTrace from '../steps/StepTrace.vue'
import StepMount from '../steps/StepMount.vue'
import StepDownload from '../steps/StepDownload.vue'

const props = defineProps({ id: { type: String, required: true } })

const project = ref(null)
const notFound = ref(false)
const name = ref('')
let timer = null

const COMPONENTS = { upload: StepPhoto, trace: StepTrace, mount: StepMount, download: StepDownload }
const available = computed(() => availableSteps(project.value))
const index = computed(() => STEPS.findIndex((s) => s.key === project.value?.step))
const prev = computed(() => STEPS[index.value - 1]?.key)
const next = computed(() => STEPS[index.value + 1]?.key)
const status = computed(() => statusLabel(project.value?.status))

function set(p) {
  const wasBusy = isBusy(project.value)
  project.value = p
  if (document.activeElement?.id !== 'project-name') name.value = p.name
  if (wasBusy && !isBusy(p) && p.status === 'error') toast(p.error, 'error')
  poll()
}

async function load() {
  try {
    set(await api.getProject(props.id))
  } catch (e) {
    if (e.status === 404) notFound.value = true
    else toast(e.message, 'error')
  }
}

function poll() {
  clearTimeout(timer)
  if (isBusy(project.value)) timer = setTimeout(load, 1500)
}

async function go(step) {
  if (!step || step === project.value.step) return
  try {
    set(await api.patchProject(props.id, { step }))
  } catch (e) {
    toast(e.message, 'error')
  }
}

async function rename() {
  const n = name.value.trim()
  if (!n || n === project.value.name) return
  try {
    set(await api.patchProject(props.id, { name: n }))
  } catch (e) {
    toast(e.message, 'error')
  }
}

function changed(result) {
  if (result?.invalidated?.length) toast('Later results were discarded because an earlier step changed.')
  load()
}

watch(() => props.id, load, { immediate: true })
onBeforeUnmount(() => clearTimeout(timer))
</script>

<template>
  <main class="page">
    <p v-if="notFound">Project not found. <router-link to="/">Back to projects</router-link></p>
    <template v-else-if="project">
      <div class="head row">
        <router-link to="/" class="muted back">← Projects</router-link>
        <input
          id="project-name"
          v-model="name"
          type="text"
          class="name"
          aria-label="Project name"
          @blur="rename"
          @keydown.enter="$event.target.blur()"
        />
        <span class="badge" :class="status[1]">
          <span v-if="isBusy(project)" class="spinner" /> {{ status[0] }}
        </span>
      </div>
      <StepBar :current="project.step" :available="available" @go="go" />
      <div class="content">
        <component :is="COMPONENTS[project.step]" :project="project" @changed="changed" />
      </div>
      <footer class="nav row">
        <button :disabled="!prev" @click="go(prev)">Back</button>
        <span class="spacer" />
        <router-link v-if="!next" to="/" class="button primary">Done</router-link>
        <button v-else class="primary" :disabled="!available.includes(next) || isBusy(project)" @click="go(next)">
          Next
        </button>
      </footer>
    </template>
    <p v-else class="muted"><span class="spinner" /> Loading…</p>
  </main>
</template>

<style scoped>
.head {
  margin-bottom: 14px;
  flex-wrap: nowrap;
}
.back {
  text-decoration: none;
  white-space: nowrap;
}
.name {
  font-size: 20px;
  font-weight: 650;
  border-color: transparent;
  background: transparent;
  max-width: 520px;
}
.name:hover,
.name:focus {
  border-color: var(--border);
  background: var(--surface);
}
.content {
  margin: 16px 0;
}
.nav {
  border-top: 1px solid var(--border);
  padding-top: 14px;
}
</style>
