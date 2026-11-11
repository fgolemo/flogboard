export const STEPS = [
  { key: 'upload', label: 'Photo' },
  { key: 'trace', label: 'Trace' },
  { key: 'mount', label: 'Mount' },
  { key: 'download', label: 'Download' },
]

const LABELS = {
  new: ['No photo yet', ''],
  analyzing: ['Analysing…', 'busy'],
  ready: ['Traced', 'ok'],
  generating: ['Generating…', 'busy'],
  generated: ['Model ready', 'ok'],
  error: ['Needs attention', 'error'],
}

export function statusLabel(status) {
  return LABELS[status] || [status, '']
}

export function isBusy(project) {
  return project && ['analyzing', 'generating'].includes(project.status)
}

/** Furthest step the project can be opened at, from what has been computed. */
export function availableSteps(project) {
  const steps = ['upload']
  if (project?.trace) steps.push('trace', 'mount')
  if (project?.model) steps.push('download')
  return steps
}

export function ago(ts) {
  const s = Date.now() / 1000 - ts
  if (s < 60) return 'just now'
  if (s < 3600) return `${Math.floor(s / 60)} min ago`
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`
  return new Date(ts * 1000).toLocaleDateString()
}
