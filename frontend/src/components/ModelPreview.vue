<script setup>
// three.js view of the generated holder and hooks hanging on a piece of pegboard.
// The GLB (from build123d/OpenCascade) is in metres with a Z-up -> Y-up root rotation; we undo both so the scene is
// in the mount frame: mm, x right, y up on the board, z out of the board towards the viewer.
import { onBeforeUnmount, onMounted, ref, watch } from 'vue'
import * as THREE from 'three'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'

const props = defineProps({
  url: { type: String, required: true },
  hookPositions: { type: Array, default: () => [] }, // [[x, y_upper_hole], ...] mount frame, mm
  pegboard: { type: Object, default: () => ({ hole_d: 6.35, board_t: 4.76, pitch: 25.4 }) },
})

const host = ref(null)
const loading = ref(true)
const failed = ref('')
const showBoard = ref(true)

let renderer, scene, camera, controls, model, board, observer, frame
const disposables = []

function makeBoard(box) {
  const { pitch, hole_d, board_t } = props.pegboard
  const [hx, hy] = props.hookPositions[0] || [0, 0]
  const pad = pitch * 1.5
  const ix0 = Math.floor((box.min.x - pad - hx) / pitch)
  const ix1 = Math.ceil((box.max.x + pad - hx) / pitch)
  const iy0 = Math.floor((box.min.y - pad - hy) / pitch)
  const iy1 = Math.ceil((box.max.y + pad - hy) / pitch)
  const [x0, x1] = [hx + (ix0 - 0.5) * pitch, hx + (ix1 + 0.5) * pitch]
  const [y0, y1] = [hy + (iy0 - 0.5) * pitch, hy + (iy1 + 0.5) * pitch]
  const shape = new THREE.Shape()
  shape.moveTo(x0, y0)
  shape.lineTo(x1, y0)
  shape.lineTo(x1, y1)
  shape.lineTo(x0, y1)
  shape.closePath()
  for (let i = ix0; i <= ix1; i++)
    for (let j = iy0; j <= iy1; j++) {
      const hole = new THREE.Path()
      hole.absarc(hx + i * pitch, hy + j * pitch, hole_d / 2, 0, Math.PI * 2, true)
      shape.holes.push(hole)
    }
  const geo = new THREE.ExtrudeGeometry(shape, { depth: board_t, bevelEnabled: false, curveSegments: 16 })
  geo.translate(0, 0, -board_t) // front face at z = 0
  const mat = new THREE.MeshStandardMaterial({ color: 0xc9a77c, roughness: 0.9 })
  disposables.push(geo, mat)
  return new THREE.Mesh(geo, mat)
}

let fitBox = null
const VIEWS = { '3D': [0.55, 0.35, 0.85], Front: [0, 0, 1], Side: [1, 0, 0.0001] }
const view = ref('3D')

function fit(box, dir = VIEWS[view.value]) {
  fitBox = box
  const size = box.getSize(new THREE.Vector3())
  const centre = box.getCenter(new THREE.Vector3())
  const dist = (Math.max(size.x, size.y, size.z) * 2.2 + 30) / Math.min(camera.aspect, 1)
  const d = new THREE.Vector3(...dir).normalize().multiplyScalar(dist)
  camera.position.copy(centre).add(d)
  camera.near = dist / 100
  camera.far = dist * 20
  camera.updateProjectionMatrix()
  controls.target.copy(centre)
  controls.update()
}

function setView(name) {
  view.value = name
  if (fitBox) fit(fitBox)
  render()
}

function render() {
  renderer.render(scene, camera)
}

function load() {
  loading.value = true
  failed.value = ''
  new GLTFLoader().load(
    props.url,
    (gltf) => {
      if (model) scene.remove(model)
      if (board) scene.remove(board)
      model = new THREE.Group()
      const inner = gltf.scene
      inner.scale.setScalar(1000)
      inner.rotation.x = Math.PI / 2 // undo the writer's Z-up -> Y-up conversion
      model.add(inner)
      inner.traverse((o) => {
        if (o.isMesh) {
          o.material = new THREE.MeshStandardMaterial({
            color: o.material?.color ?? 0xcccccc,
            roughness: 0.55,
            metalness: 0.05,
          })
          disposables.push(o.geometry, o.material)
        }
      })
      scene.add(model)
      model.updateMatrixWorld(true)
      const box = new THREE.Box3().setFromObject(model)
      board = makeBoard(box)
      board.visible = showBoard.value
      scene.add(board)
      fit(box)
      loading.value = false
      render()
    },
    undefined,
    (e) => {
      loading.value = false
      failed.value = e?.message || 'could not load the preview'
    },
  )
}

onMounted(() => {
  renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true })
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
  host.value.appendChild(renderer.domElement)
  scene = new THREE.Scene()
  scene.add(new THREE.HemisphereLight(0xffffff, 0x666666, 1.6))
  const sun = new THREE.DirectionalLight(0xffffff, 1.8)
  sun.position.set(80, 140, 200)
  scene.add(sun)
  const back = new THREE.DirectionalLight(0xffffff, 0.5)
  back.position.set(-120, -60, 80)
  scene.add(back)
  camera = new THREE.PerspectiveCamera(35, 1, 1, 5000)
  controls = new OrbitControls(camera, renderer.domElement)
  controls.enableDamping = false
  controls.addEventListener('change', render)
  observer = new ResizeObserver(() => {
    const { clientWidth: w, clientHeight: h } = host.value
    renderer.setSize(w, h, false)
    camera.aspect = w / Math.max(h, 1)
    camera.updateProjectionMatrix()
    render()
  })
  observer.observe(host.value)
  load()
})

watch(() => props.url, load)
watch(showBoard, (v) => {
  if (board) board.visible = v
  if (renderer) render()
})

onBeforeUnmount(() => {
  cancelAnimationFrame(frame)
  observer?.disconnect()
  controls?.dispose()
  disposables.forEach((d) => d.dispose())
  renderer?.dispose()
})
</script>

<template>
  <div class="preview">
    <div ref="host" class="host" />
    <p v-if="loading" class="overlay muted"><span class="spinner" /> Loading preview…</p>
    <p v-if="failed" class="overlay error-text">{{ failed }}</p>
    <div class="toolbar">
      <label class="small check"><input v-model="showBoard" type="checkbox" /> Pegboard</label>
      <span class="spacer" />
      <button v-for="(_, name) in VIEWS" :key="name" :class="{ on: view === name }" @click="setView(name)">
        {{ name }}
      </button>
    </div>
  </div>
</template>

<style scoped>
.preview {
  position: relative;
  height: min(60vh, 560px);
  min-height: 300px;
}
.host {
  position: absolute;
  inset: 0;
}
.host :deep(canvas) {
  display: block;
  width: 100%;
  height: 100%;
  cursor: grab;
}
.overlay {
  position: absolute;
  inset: 0;
  display: grid;
  place-items: center;
  margin: 0;
}
.toolbar {
  position: absolute;
  left: 10px;
  right: 10px;
  bottom: 8px;
  display: flex;
  gap: 4px;
  align-items: center;
}
.toolbar button {
  padding: 3px 10px;
  font-size: 13px;
}
.toolbar button.on {
  border-color: var(--accent);
}
.check {
  display: flex;
  gap: 6px;
  align-items: center;
  font-size: 13px;
}
</style>
