import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

// In development the Vite server proxies /api to the FastAPI backend (uvicorn on :8000).
// In production FastAPI serves the built files from frontend/dist.
export default defineConfig({
  plugins: [vue()],
  build: { chunkSizeWarningLimit: 700 }, // three.js chunk (lazy-loaded)
  server: {
    port: 5173,
    proxy: {
      '/api': { target: process.env.FLOGBOARD_API || 'http://127.0.0.1:8000', changeOrigin: false },
    },
  },
})
