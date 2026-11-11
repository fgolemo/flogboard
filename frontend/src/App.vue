<script setup>
import { useRoute, useRouter } from 'vue-router'
import { api } from './api.js'
import { session } from './session.js'
import Toasts from './components/Toasts.vue'

const route = useRoute()
const router = useRouter()

async function logout() {
  await api.logout().catch(() => {})
  session.authenticated = false
  router.push({ name: 'login' })
}
</script>

<template>
  <header v-if="!route.meta.public" class="topbar">
    <router-link to="/" class="brand">
      <img src="/favicon.svg" alt="" width="22" height="22" />
      FlogBoard
    </router-link>
    <span class="spacer" />
    <button class="ghost" @click="logout">Log out</button>
  </header>
  <router-view />
  <Toasts />
</template>

<style scoped>
.topbar {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 10px 16px;
  border-bottom: 1px solid var(--border);
  background: var(--surface);
  position: sticky;
  top: 0;
  z-index: 10;
}
.brand {
  display: flex;
  align-items: center;
  gap: 8px;
  font-weight: 650;
  color: var(--text);
  text-decoration: none;
}
</style>
