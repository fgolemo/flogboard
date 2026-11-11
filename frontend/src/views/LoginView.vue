<script setup>
import { ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { api } from '../api.js'
import { session } from '../session.js'

const route = useRoute()
const router = useRouter()
const password = ref('')
const error = ref('')
const busy = ref(false)

async function submit() {
  busy.value = true
  error.value = ''
  try {
    await api.login(password.value)
    session.authenticated = true
    router.replace(typeof route.query.next === 'string' ? route.query.next : '/')
  } catch (e) {
    error.value = e.status === 401 ? 'Wrong password.' : e.message
    password.value = ''
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <main class="login">
    <form class="card" @submit.prevent="submit">
      <div class="row">
        <img src="/favicon.svg" alt="" width="28" height="28" />
        <h1>FlogBoard</h1>
      </div>
      <p class="muted">Pegboard holders from a photo.</p>
      <label for="pw">Password</label>
      <input id="pw" v-model="password" type="password" autocomplete="current-password" autofocus required />
      <p v-if="error" class="error-text" role="alert">{{ error }}</p>
      <button class="primary" type="submit" :disabled="busy || !password">
        <span v-if="busy" class="spinner" /> Log in
      </button>
      <p class="muted small">You stay logged in on this browser for a week.</p>
    </form>
  </main>
</template>

<style scoped>
.login {
  min-height: 100vh;
  display: grid;
  place-items: center;
  padding: 16px;
}
form {
  width: min(360px, 100%);
  padding: 28px;
  display: flex;
  flex-direction: column;
  gap: 10px;
}
form p {
  margin: 0;
}
label {
  font-weight: 600;
  margin-top: 6px;
}
button {
  justify-content: center;
}
.small {
  font-size: 13px;
}
</style>
