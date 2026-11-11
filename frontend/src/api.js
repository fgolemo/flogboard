// Thin wrapper around the FlogBoard REST API (same origin, session cookie).

export class ApiError extends Error {
  constructor(status, message) {
    super(message)
    this.status = status
  }
}

let unauthorized = () => {}
export function setUnauthorizedHandler(fn) {
  unauthorized = fn
}

function detailMessage(body, status) {
  const d = body?.detail
  if (typeof d === 'string') return d
  if (Array.isArray(d)) return d.map((e) => `${(e.loc || []).slice(1).join('.')}: ${e.msg}`).join('; ')
  return `request failed (${status})`
}

async function request(method, path, { json, form } = {}) {
  const init = { method, credentials: 'same-origin', headers: {} }
  if (json !== undefined) {
    init.headers['Content-Type'] = 'application/json'
    init.body = JSON.stringify(json)
  } else if (form) {
    init.body = form
  }
  const res = await fetch(`/api${path}`, init)
  if (res.status === 401 && path !== '/login') unauthorized()
  if (res.status === 204) return null
  const body = await res.json().catch(() => null)
  if (!res.ok) throw new ApiError(res.status, detailMessage(body, res.status))
  return body
}

const enc = encodeURIComponent

export const api = {
  login: (password) => request('POST', '/login', { json: { password } }),
  logout: () => request('POST', '/logout'),
  session: () => request('GET', '/session'),
  health: () => request('GET', '/health'),

  listProjects: () => request('GET', '/projects'),
  createProject: (name) => request('POST', '/projects', { json: { name } }),
  getProject: (id) => request('GET', `/projects/${enc(id)}`),
  patchProject: (id, fields) => request('PATCH', `/projects/${enc(id)}`, { json: fields }),
  deleteProject: (id) => request('DELETE', `/projects/${enc(id)}`),

  uploadPhoto(id, file) {
    const form = new FormData()
    form.append('file', file)
    return request('POST', `/projects/${enc(id)}/photo`, { form })
  },
  analyze: (id, corners = null) => request('POST', `/projects/${enc(id)}/analyze`, { json: { corners } }),

  getTrace: (id, includeOriginal = false) =>
    request('GET', `/projects/${enc(id)}/trace${includeOriginal ? '?include_original=true' : ''}`),
  putTrace: (id, body) => request('PUT', `/projects/${enc(id)}/trace`, { json: body }),
  resetTrace: (id) => request('POST', `/projects/${enc(id)}/trace/reset`),

  putMount: (id, mount) => request('PUT', `/projects/${enc(id)}/mount`, { json: mount }),
  mountLayout: (id, mount) => request('POST', `/projects/${enc(id)}/mount/layout`, { json: mount }),
  generate: (id) => request('POST', `/projects/${enc(id)}/generate`),

  // Plain URLs (images, downloads); `v` busts the browser cache when the project changes.
  fileUrl: (id, name, v = '') => `/api/projects/${enc(id)}/files/${name}${v ? `?v=${v}` : ''}`,
  exportUrl: (id, kind, params = {}) => `/api/projects/${enc(id)}/export.${kind}?${new URLSearchParams(params)}`,
  downloadUrl: (id, kind) => `/api/projects/${enc(id)}/download/${kind}`,
  previewUrl: (id, v = '') => `/api/projects/${enc(id)}/preview.glb${v ? `?v=${v}` : ''}`,
}
