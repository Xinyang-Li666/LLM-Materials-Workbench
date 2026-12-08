import MarkdownIt from 'markdown-it'
import { active, DocumentRead, ReadError, type DocumentBody, type FigureRef } from './api'
import { button, element, sourceCard } from './dom'
import { assetUrl, bindLinks, relative, type LinkAction } from './report-links'

const md = new MarkdownIt({ html: false, linkify: false, typographer: false })
// Only this renderer creates image slots. Original destinations never enter URL attributes.
md.renderer.rules.image = (tokens, i, _opts, env) => {
  const image = tokens[i]
  const ordinal = env.images.push({ ref: image.attrGet('src'), alt: image.content })
  return '<span data-image="' + ordinal + '"></span>'
}
// Tokenize blocked links too, so they render as their label. Both URL-bearing
// token types have custom renderers that emit only numbered placeholders.
md.normalizeLink = value => value
md.validateLink = () => true
md.renderer.rules.link_open = (tokens, i, _opts, env) => {
  const href = tokens[i].attrGet('href') ?? ''
  let label = ''
  for (let j = i + 1; j < tokens.length && tokens[j].type !== 'link_close'; j++) {
    const token = tokens[j]
    if (['text', 'code_inline', 'image'].includes(token.type)) label += token.content
    if (['softbreak', 'hardbreak'].includes(token.type)) label += ' '
  }
  const index = env.destinations.push({href, label}) - 1
  return '<span data-link-slot="' + index + '">'
}
md.renderer.rules.link_close = () => '</span>'
md.renderer.rules.table_open = () => '<div class="table-scroll" tabindex="0" role="region" aria-label="报告表格"><table>'
md.renderer.rules.table_close = () => '</table></div>'
for (const tag of ['th_open', 'td_open']) {
  md.renderer.rules[tag] = (tokens, i) => {
    const align = tokens[i].attrGet('style')?.split(':')[1]
    return '<' + tokens[i].tag + (['left','center','right'].includes(align ?? '') ? ' class="align-' + align + '"' : '') + '>'
  }
}

const titleLimit = 40

function normalizeTitle(paper: HTMLElement) {
  const title = paper.querySelector<HTMLElement>('h1')
  if (!title) return
  const full = title.textContent?.trim() ?? ''
  const split = /：|——/.exec(full)
  const main = (split ? full.slice(0, split.index) : full).trim()
  if (split) {
    const subtitle = full.slice(split.index + split[0].length).trim()
    title.textContent = main
    if (subtitle) {
      const note = element('p', subtitle, 'doc-subtitle')
      note.title = subtitle
      title.after(note)
    }
  }
  if (Array.from(main).length > titleLimit) title.classList.add('doc-title-long')
  if (main) document.title = Array.from(main).slice(0, titleLimit).join('')
}

export type ReportContent = Pick<DocumentRead, 'reader' | 'text' | 'pages' | 'meta'> & Pick<DocumentBody, 'assets' | 'links'> & {path?: string; registeredImages?: () => Promise<FigureRef[]>}

export class Report {
  private urls = new Set<string>()
  private cache = new Map<string, Promise<{url: string; meta: Awaited<ReturnType<DocumentRead['reader']['metadata']>>}>>()
  private queue: Promise<unknown> = Promise.resolve()
  constructor(private doc: ReportContent, private onSessionError: (error: ReadError) => void,
      private followLink?: (target: LinkAction) => void) {
    doc.reader.signal.addEventListener('abort', () => {
      for (const url of this.urls) URL.revokeObjectURL(url)
      this.urls.clear()
      this.cache.clear()
    }, {once: true})
  }
  private async place(slot: HTMLElement, alt: string, row: FigureRef) {
    const { reader } = this.doc
    const key = JSON.stringify([row.aid, row.version])
    try {
      if (!this.cache.has(key)) {
        const work = this.queue.then(async () => {
          active(reader.signal)
          const {blob, meta} = await reader.image(row)
          active(reader.signal)
          const url = URL.createObjectURL(blob)
          this.urls.add(url)
          const decoded = element('img')
          decoded.src = url
          try {
            await decoded.decode()
            active(reader.signal)
          } catch (err) {
            if (this.urls.delete(url)) URL.revokeObjectURL(url)
            throw err
          }
          return {url, meta}
        })
        this.queue = work.catch(() => {})
        this.cache.set(key, work)
      }
      const {url, meta} = await this.cache.get(key)!
      active(reader.signal)
      const img = element('img')
      img.alt = alt
      img.src = url
      slot.replaceChildren(img, sourceCard('图件来源 · v' + meta.version, [...meta.source_refs, meta.digest]))
    } catch (err) {
      if (reader.signal.aborted) return
      if (err instanceof ReadError && (err.status === 401 || err.code === 'BINDING_CHANGED')) this.onSessionError(err)
      // Keep the same caption, location and unavailable label for all unreadable images.
    }
  }
  render() {
    const {text, pages, meta} = this.doc
    const layout = element('div', undefined, 'report-layout')
    const paper = element('article', undefined, 'paper')
    const side = element('aside')
    const env = {images: [] as {ref: string; alt: string}[], destinations: [] as {href: string; label: string}[]}
    const tokens = md.parse(text, env)
    let cutoff = tokens.length
    if (pages.at(-1)?.next_cursor) {
      // The last top-level block (including a list/table/fence) can continue on the next page.
      for (let i = tokens.length - 1; i >= 0; i--) {
        if (tokens[i].level === 0 && tokens[i].map) { cutoff = i; break }
      }
    }
    const visible = tokens.slice(0, cutoff)
    for (const token of visible) {
      if (token.map && token.nesting !== -1) {
        token.attrSet('data-line', String(token.map[0] + 1))
        token.attrSet('data-end-line', String(token.map[1]))
      }
      if (token.type === 'heading_open') token.attrSet('id', 'line-' + (token.map![0] + 1))
    }
    paper.innerHTML = md.renderer.render(visible, md.options, env)
    if (this.followLink) bindLinks(paper, env.destinations, this.doc.links ?? [], this.followLink)
    if (cutoff < tokens.length) {
      const line = tokens[cutoff].map![0]
      paper.append(element('small', '原文续页 · 第 ' + (line + 1) + ' 行起'), element('pre', text.split(/\r\n?|\n/).slice(line).join('\n')))
    }
    let pendingImages: Promise<FigureRef[]> | undefined
    const entries = [...(meta?.image_map ?? []), ...pages.flatMap(p => p.image_map ?? [])]
    const assets = new Map((this.doc.assets ?? []).filter(row => row && typeof row.path === 'string')
      .map(row => [relative(row.path), assetUrl(row.ref_id)]))
    for (const slot of paper.querySelectorAll<HTMLElement>('[data-image]')) {
      const ordinal = Number(slot.dataset.image)
      const {ref, alt: label} = env.images[ordinal - 1]
      const alt = label.replace(/[\x00-\x1f\x7f]/g, '').trim()
      const safeAlt = alt === ref || /(?:[/\\].*\.(?:png|jpe?g|gif|webp))\b/i.test(alt) ? '' : alt
      const line = Number(slot.closest('[data-line]')?.getAttribute('data-line'))
      const canonical = relative(ref)
      const match = (map: FigureRef[]) => canonical ? map.filter(row => row.ordinal === ordinal && relative(row.relative_ref) === canonical &&
        (!row.image_line || row.image_line === line) && Number.isSafeInteger(row.version) && row.version > 0) : []
      const rows = match(entries)
      const row = rows[0]
      slot.textContent = (safeAlt ? safeAlt + ' · ' : '') + (this.doc.path ? '图片不可用' : '图件不可用') + ' · 第 ' + line + ' 行'
      const para = slot.parentElement
      if (para?.tagName === 'P' && para.childNodes.length === 1) {
        const figure = element('figure')
        const next = para.nextElementSibling
        para.replaceWith(figure)
        figure.dataset.line = String(line)
        figure.append(slot)
        if (next?.tagName === 'P' && (row?.caption_line ? Number(next.getAttribute('data-line')) === row.caption_line :
            /^图\s*\d+\s*[.．、：:｜|]/.test(next.textContent ?? ''))) {
          const caption = element('figcaption')
          caption.append(...next.childNodes)
          figure.append(caption)
          next.remove()
        }
      }
      const placeMatch = (matches: FigureRef[]) => {
        const first = matches[0]
        if (this.doc.reader.signal.aborted) return
        if (first) {
          if (matches.every(r => r.aid === first.aid && r.version === first.version))
            void this.place(slot, safeAlt, first)
          return
        }
        if (!canonical || !/\.(png|jpe?g|webp|gif)$/i.test(canonical)) return
        const directory = this.doc.path?.split('/').slice(0, -1).join('/')
        const url = assets.get(directory ? directory + '/' + canonical : canonical)
        if (!url) return
        const fallback = slot.textContent
        const img = element('img')
        img.alt = safeAlt
        img.loading = 'lazy'
        img.onerror = () => { slot.textContent = fallback }
        img.src = url
        slot.replaceChildren(img)
      }
      if (!rows.length && canonical && this.doc.registeredImages) {
        pendingImages ??= this.doc.registeredImages().catch(err => {
          if (!this.doc.reader.signal.aborted && err instanceof ReadError && (err.status === 401 || err.code === 'BINDING_CHANGED'))
            this.onSessionError(err)
          return []
        })
        void pendingImages.then(map => placeMatch(match(map)))
      } else placeMatch(rows)
    }
    normalizeTitle(paper)
    const locator = element('section', undefined, 'locator')
    for (const para of paper.querySelectorAll<HTMLElement>('p[data-line]')) {
      const start = Number(para.dataset.line), end = Number(para.dataset.endLine)
      const label = '第 ' + start + '–' + end + ' 行'
      const locate = button('定位原文', () => {
        const refs = pages.flatMap(p => p.items.filter(i => (i.start_line ?? 1) <= end && (i.end_line ?? end) >= start)
          .flatMap(i => i.source_refs))
        if (this.doc.path) refs.push(this.doc.path)
        const card = sourceCard(label, refs)
        card.open = true
        locator.replaceChildren(card)
        card.querySelector('summary')!.focus()
      })
      locate.className = 'locate'
      locate.setAttribute('aria-label', '定位原文 · ' + label)
      para.append(locate)
    }
    const toc = element('nav', undefined, 'toc')
    toc.setAttribute('aria-label', '报告目录')
    for (const heading of paper.querySelectorAll<HTMLElement>('h1,h2,h3,h4,h5,h6')) {
      const a = element('a', heading.textContent ?? '')
      a.href = '#' + heading.id
      a.onclick = event => {
        event.preventDefault()
        heading.tabIndex = -1
        heading.focus()
        heading.scrollIntoView()
      }
      toc.append(a)
    }
    if (toc.childElementCount) side.append(element('h2', '报告目录'), toc)
    if (pages.length || this.doc.path) side.append(element('h2', '原件定位'), locator)
    for (const p of pages) for (const item of p.items) {
      const loc = '第 ' + item.start_line + '–' + item.end_line + ' 行 · 字节 [' + item.offset + ', ' + item.end_offset + ')'
      const card = sourceCard(loc, [...item.source_refs, 'v' + p.server_version, p.digest, item.page_digest])
      card.append(button('复制定位', () => { void navigator.clipboard.writeText([item.id, 'v'+p.server_version, loc].join(' · ')).catch(() => {}) }))
      side.append(card)
    }
    layout.append(paper, side)
    return layout
  }
}
