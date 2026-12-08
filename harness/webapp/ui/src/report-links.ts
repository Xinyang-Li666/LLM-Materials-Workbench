import type { DocumentLink } from './api'
import { element } from './dom'

export type LinkAction =
  | {kind: 'doc'; id: string; line?: number}
  | {kind: 'asset'; url: string; download?: string}
  | {kind: 'external'; url: string}

export function opaqueId(id: unknown): id is string {
  return typeof id === 'string' && /^[A-Za-z0-9_-]{1,128}$/.test(id)
}

export function assetUrl(id: unknown) {
  if (typeof id === 'string' && /^[0-9a-f]{16}$/.test(id)) return '/api/asset/' + id
}

function clean(value: string) {
  return value.replace(/[\x00-\x1f\x7f-\x9f]/g, '').trim().replace(/：/g, ':')
}

export function relative(value: string) {
  try {
    const path = clean(decodeURIComponent(value))
    if (!path || /[\\:?#%]/.test(path) || path.split('/').some(part => !part || part === '..')) return
    return path.split('/').filter(part => part !== '.').join('/') || undefined
  } catch { return }
}

function action(row: DocumentLink, destination: string): LinkAction | undefined {
  if (row.kind === 'external') {
    // Keep path/query case and escaping intact. Only HTTP(S) has an external action.
    if (row.href !== undefined && typeof row.href !== 'string') return
    const value = clean(row.href ?? destination)
    if (value !== clean(destination)) return
    if (!/^https?:\/\//i.test(value) || value.includes('\\')) return
    try {
      const url = new URL(value)
      if (!url.username && !url.password) return {kind: 'external', url: url.href}
    } catch { return }
    return
  }
  const suffix = /(?:\?line=|#L)([1-9]\d*)$/i.exec(destination)
  const path = relative(suffix ? destination.slice(0, suffix.index) : destination)
  if (!path) return
  if (row.kind === 'doc' && /\.md$/i.test(path) && opaqueId(row.doc_id)) {
    const line = row.line ?? Number(suffix?.[1])
    return {kind: 'doc', id: row.doc_id, line: Number.isSafeInteger(line) && line > 0 ? line : undefined}
  }
  const url = assetUrl(row.ref_id)
  if (row.kind === 'asset' && url && !suffix && /\.(png|jpe?g|webp|gif|csv|json|pdf)$/i.test(path))
    return {kind: 'asset', url, download: /\.(csv|json)$/i.test(path) ? path.split('/').at(-1) : undefined}
}

export function actionLink(activate: () => void) {
  const link = element('a')
  link.tabIndex = 0
  link.setAttribute('role', 'link')
  link.onclick = activate
  link.onkeydown = event => {
    if (event.key === 'Enter') { event.preventDefault(); link.click() }
  }
  return link
}

// The wire contract names each occurrence by label and id in document order.
// If the two parsers disagree on a label's occurrence count, leave that label inert.
export function bindLinks(paper: HTMLElement, destinations: {href: string; label: string}[], rows: DocumentLink[],
    follow: (target: LinkAction) => void) {
  const slots = new Map<string, HTMLElement[]>()
  for (const slot of paper.querySelectorAll<HTMLElement>('[data-link-slot]')) {
    const {label} = destinations[Number(slot.dataset.linkSlot)]
    if (!slots.has(label)) slots.set(label, [])
    slots.get(label)!.push(slot)
  }
  const byLabel = new Map<string, DocumentLink[]>()
  const ids = new Set<string>(), duplicates = new Set<string>()
  for (const row of rows) {
    if (!row || typeof row.text !== 'string') continue
    if (ids.has(row.id)) duplicates.add(row.id)
    ids.add(row.id)
    if (!byLabel.has(row.text)) byLabel.set(row.text, [])
    byLabel.get(row.text)!.push(row)
  }
  for (const [label, group] of slots) {
    const matches = byLabel.get(label)
    group.forEach((slot, i) => {
      const {href} = destinations[Number(slot.dataset.linkSlot)]
      slot.removeAttribute('data-link-slot')
      if (group.length !== matches?.length) return
      const row = matches[i]
      const target = action(row, href)
      if (!target || !opaqueId(row.id) || duplicates.has(row.id)) return
      const link = actionLink(() => follow(target))
      link.append(...slot.childNodes)
      link.dataset.linkId = row.id
      if (target.kind === 'asset') link.rel = 'noopener noreferrer'
      slot.replaceWith(link)
    })
  }
}
