import { reactive } from 'vue'

export const toasts = reactive([])
let next = 1

export function toast(message, kind = 'info', ms = 5000) {
  const id = next++
  toasts.push({ id, message, kind })
  setTimeout(() => {
    const i = toasts.findIndex((t) => t.id === id)
    if (i >= 0) toasts.splice(i, 1)
  }, ms)
}
