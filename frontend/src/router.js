import { createRouter, createWebHashHistory } from 'vue-router'
import { api, setUnauthorizedHandler } from './api.js'
import { session } from './session.js'
import LoginView from './views/LoginView.vue'
import HomeView from './views/HomeView.vue'
import ProjectView from './views/ProjectView.vue'

// Hash history: the backend serves a single index.html, so deep links need no server-side fallback.
export const router = createRouter({
  history: createWebHashHistory(),
  routes: [
    { path: '/login', name: 'login', component: LoginView, meta: { public: true } },
    { path: '/', name: 'home', component: HomeView },
    { path: '/projects/:id', name: 'project', component: ProjectView, props: true },
    { path: '/:pathMatch(.*)*', redirect: '/' },
  ],
})

router.beforeEach(async (to) => {
  if (to.meta.public) return true
  if (session.authenticated === null) {
    try {
      await api.session()
      session.authenticated = true
    } catch {
      session.authenticated = false
    }
  }
  return session.authenticated ? true : { name: 'login', query: { next: to.fullPath } }
})

setUnauthorizedHandler(() => {
  session.authenticated = false
  const current = router.currentRoute.value
  if (!current.meta.public) router.push({ name: 'login', query: { next: current.fullPath } })
})
