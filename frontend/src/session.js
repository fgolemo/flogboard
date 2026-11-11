import { reactive } from 'vue'

// null = not checked yet
export const session = reactive({ authenticated: null })
