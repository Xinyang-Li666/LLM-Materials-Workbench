import { active, Reader, ReadError, requireData, type Coverage, type Session } from './api'
import { pagedList, readArea, section, type ListPage, type OnError } from './catalog'
import { button, element, coverageMessage } from './dom'
import { actionLink, assetUrl, opaqueId, type LinkAction } from './report-links'
import './knowledge.css'

const zones = {authoritative:'权威', pending:'待审', quarantined:'隔离'}
const kinds = {knowledge:'科研', engineering:'工程'}
type Zone = keyof typeof zones
interface Cell {zone: Zone; type: keyof typeof kinds; status: 'ready'|'partial'|'unavailable'; count: number | null}
interface Overview {
  cells: Cell[]; unique_active: number
  coverage: Record<Zone, {typed: number; active: number; untyped: number}>
}
interface Entry {memory_id: string; title: string | null; memory_status: Zone}
interface Detail extends Entry {snippet?: string; sources: {location: string; source_sha256: string}[]}
interface Hit {
  branch_label?: string; memory_id: string; source_project_id: string; locations: string[]
  detail: {status: 'ok' | 'unavailable'; title?: string | null; snippet?: string | null}
}
interface Recall {status: 'ok'|'partial'|'no_match'|'unavailable'; hits: Hit[]}

function overviewCard(data: Overview) {
  const body = document.createDocumentFragment()
  requireData(Number.isSafeInteger(data.unique_active) && data.unique_active >= 0 && data.cells.length === 6)
  body.append(element('p', '去重总数 ' + data.unique_active + ' 条。兼具科研和工程用途的条目计入两类。'))
  const grid = element('dl', undefined, 'metrics')
  for (const [zone, name] of Object.entries(zones)) {
    for (const [type, kind] of Object.entries(kinds)) {
      const cell = data.cells.find(c => c.zone === zone && c.type === type)
      requireData(cell && (cell.count === null || Number.isSafeInteger(cell.count) && cell.count >= 0))
      const block = element('div', undefined, 'number-block')
      block.append(element('dt', name + ' · ' + kind), element('dd', cell.count === null ? '未核实' : String(cell.count)))
      if (cell.status === 'partial') block.append(element('small', '部分覆盖'))
      grid.append(block)
    }
  }
  body.append(grid)
  const coverage = Object.entries(zones).map(([zone, label]) => {
    const counts = data.coverage[zone as Zone]
    return label + ' ' + counts.typed + '/' + counts.active + ' 条'
  })
  body.append(element('p','已核实类型的覆盖情况　' + coverage.join('，'), 'coverage-note'))
  return body
}

function sourceLink(location: string) {
  // Resolve only project Markdown through the existing authenticated document browser.
  const match = /^(.+\.md):([1-9]\d*)$/i.exec(location)
  if (!match || !Number.isSafeInteger(Number(match[2])) || /[\\:\x00-\x1f]/.test(match[1]) ||
      match[1].split('/').some(part => !part || part === '.' || part === '..')) return element('span', location)
  const link = element('a', location)
  link.href = '#/doc/' + encodeURIComponent(match[1]) + '?line=' + match[2]
  return link
}

function searchForm(reader: Reader, parent: HTMLElement, onError: OnError, sourceProject?: string) {
  const form = element('form', undefined, 'catalog-controls')
  const label = element('label', '搜索项目记忆')
  const input = element('input')
  input.type = 'search'
  input.required = true
  input.maxLength = 256
  input.placeholder = '输入科研问题或关键词'
  label.append(input)
  const submit = element('button', '检索')
  form.append(label, submit)
  const results = element('div')
  results.setAttribute('aria-live', 'polite')
  parent.append(form, results)
  const area = readArea(reader, results, onError)
  form.onsubmit = event => {
    event.preventDefault()
    const q = input.value.trim()
    if (!q || new TextEncoder().encode(q).length > 256) {
      area.clear()
      results.textContent = q ? '检索词过长，请缩短后重试。' : '请输入检索词。'
      return
    }
    void area.load(async child => {
      const {status, hits} = await child.catalog<Recall>('knowledge/recall', sourceProject ? {q, source_project:sourceProject} : {q})
      requireData(Array.isArray(hits) && ['ok','partial','no_match','unavailable'].includes(status))
      if (status === 'unavailable') return element('p', '项目记忆暂时无法读取。')
      if (!hits.length) return element('p', status === 'partial' ? '部分项目记忆暂时不可读，已查询的项目没有匹配的条目。' : '没有匹配的记忆条目。')
      const projects = (child.binding as Partial<Pick<Session,'projects'>>).projects ?? []
      const result = document.createDocumentFragment()
      if (status === 'partial') result.append(element('p', '部分项目记忆或详情暂时不可读。'))
      const list = element('ul', undefined, 'catalog-list')
      for (const hit of hits) {
        requireData(typeof hit.memory_id === 'string' && typeof hit.source_project_id === 'string' &&
          Array.isArray(hit.locations) && hit.locations.every(location => typeof location === 'string') &&
          hit.detail && ['ok','unavailable'].includes(hit.detail.status))
        const project = projects.find(p => typeof p !== 'string' && p.project_id === hit.source_project_id)
        const label = typeof project === 'object' ? project.name ?? hit.source_project_id : hit.source_project_id
        const li = element('li')
        const detail = element('details')
        detail.append(element('summary', hit.detail.title || hit.memory_id), element('small', '来源项目 · ' + label + (hit.branch_label ? ' · ' + hit.branch_label : '')))
        if (hit.detail.snippet) detail.append(element('p', hit.detail.snippet))
        if (hit.detail.status !== 'ok') detail.append(element('p', '详情暂时无法读取。'))
        for (const location of hit.locations) {
          const row = element('p')
          row.append(hit.source_project_id === child.binding.project_id ? sourceLink(location) : element('span', location))
          detail.append(row)
        }
        li.append(detail)
        list.append(li)
      }
      result.append(list)
      return result
    })
  }
}

const categoryLabels = {
  library: '文献', wiki: 'Wiki', memory: '记忆', recent: '近期论文推送', published: '已发表论文', terms: '专业词库'
}
type CategoryId = keyof typeof categoryLabels
type EntryCategory = 'library' | 'wiki' | 'published'
type ReadableCategory = EntryCategory | 'memory'
const primaryCount: Record<ReadableCategory,string> = {
  library:'index_entries', wiki:'notes', memory:'active_memories', published:'profiles'
}
interface Category {
  id: CategoryId
  availability: 'available' | 'partial' | 'unbound' | 'disabled'
  counts: {unit: string; count: number | null}[]
}
interface Cover {status: Coverage; reason: string | null}
interface Target {kind: 'document' | 'registered_pdf' | 'artifact'; id: string; version: string; source_project?: string; href?: string}
interface Ref {source_id: string; version: string; sha256: string; locator: string; source_project?: string; source_title?: string}
interface CatalogEntry {
  id: string; category: EntryCategory; title: string; version: string; topic_id: string | null
  topic_label?: string | null; subdir: string | null; doi: string | null; pdf_targets: Target[]; sources: Ref[]; metadata_conflict?: boolean
}
interface EntriesPage {
  library_topics?: {id:string; label:string; count:number}[]
  source_issues?: {project_id:string; reason:'unreadable'|'source_changed'}[]
  items: CatalogEntry[]; next_cursor: string | null; snapshot: string | null; coverage: Cover; total_count?: number
}
interface CatalogDetail {item: CatalogEntry; excerpt: string | null; refs: Ref[]; links: Target[]; coverage: Cover}

// Keep the additional GET selectors local to this view while retaining Reader's binding and signal checks.
type KnowledgePath = 'knowledge/categories' | 'knowledge/entries' | 'knowledge/entry'
interface CatalogReads {
  catalog<T>(path: KnowledgePath | Parameters<Reader['catalog']>[0], params?: Record<string,string>): Promise<T>
}

interface CatalogScope {project?: string; legacy: boolean; local?: boolean}
function catalogScope(scope: CatalogScope): Record<string,string> {
  if (scope.legacy) return {}
  if (scope.local) return {scope:'project'}
  return scope.project ? {source_project:scope.project} : {}
}
function projectName(reader: Reader, id: string) {
  const projects = (reader.binding as Partial<Pick<Session,'projects'>>).projects ?? []
  const project = projects.find(p => typeof p !== 'string' && p.project_id === id)
  return typeof project === 'object' ? project.name ?? id : id
}
function originalLink(target: Target, reader: Reader) {
  if (typeof target.href !== 'string' || !target.href.startsWith('/') || target.href.startsWith('//')) return
  let url: URL
  try { url = new URL(target.href, location.origin) } catch { return }
  const prefix = '/v1/p/' + encodeURIComponent(reader.binding.project_id) + '/knowledge/original'
  const ticket = url.searchParams.get('ticket')
  if (url.origin !== location.origin || url.pathname !== prefix || url.hash || !ticket ||
      url.searchParams.size !== 1) return
  const link = element('a', target.kind === 'registered_pdf' ? '打开 PDF' : '打开原件')
  link.href = url.href
  link.target = '_blank'
  link.rel = 'noopener noreferrer'
  return link
}

const wikiFolders = ['literature','concepts','methods','projects']
function coverageText(cover: Cover) {
  requireData(cover && Object.hasOwn(coverageMessage, cover.status))
  const reasons: Record<string,string> = {
    unbound: '来源尚未绑定。', unreadable: '来源读取失败。', schema_mismatch: '来源格式不兼容。',
    holdings_unbound: '馆藏待绑定。', style_profile_missing: '风格说明缺失。',
    profile_missing: '风格说明缺失。', missing_profile: '风格说明缺失。'
  }
  return (cover.reason && Object.hasOwn(reasons, cover.reason) && reasons[cover.reason]) || coverageMessage[cover.status]
}

function entryBrowser(reader: Reader, panel: HTMLElement, onError: OnError, category: EntryCategory,
    follow: (target: LinkAction) => void, scope: CatalogScope, count?: number, sourceLabel?: HTMLElement) {
  const picker = element('div', undefined, 'library-topics')
  picker.setAttribute('role','group')
  picker.setAttribute('aria-label','研究课题')
  let activeTopic = ''
  if (category === 'library') panel.append(picker)
  const project = element('div')
  if (category === 'library' || category === 'wiki') {
    if (scope.legacy || scope.local || scope.project) project.append(element('h3', (scope.legacy ? '当前读取项目 · ' : '来源范围 · ') + projectName(reader, scope.project ?? reader.binding.project_id)))
    if (count !== undefined && !scope.project)
      project.append(element('small', '共 ' + count + (category === 'library' ? ' 条题录' : ' 篇笔记')))
    project.hidden = true
    panel.append(project)
  }
  if (category === 'published') panel.append(element('p','写作风格校准 · references/style-profiles/'))
  const listing = element('div')
  const footer = element('div')
  footer.setAttribute('aria-live', 'polite')
  panel.append(listing, footer)
  const detail = section(panel, '条目正文')
  const body = element('div')
  detail.append(body)
  detail.hidden = true
  const details = readArea(reader, body, onError)
  const pages = readArea(reader, footer, onError)
  const known = new Map<string, CatalogEntry>()
  const topics = new Map<string | null, {root:HTMLDetailsElement; lists:Map<string,HTMLUListElement>}>()
  let snapshot: string | null | undefined
  let complete = false
  let partial = false
  const cursors = new Set<string>()

  function openEntry(id: string, version: string) {
    detail.hidden = false
    detail.tabIndex = -1
    detail.focus()
    void details.load(async (child: CatalogReads) => {
      const data = await child.catalog<CatalogDetail>('knowledge/entry', {category, entry_id:id, version, ...catalogScope(scope)})
      const note = coverageText(data.coverage)
      if (['no_source','denied','zero_match'].includes(data.coverage.status)) return element('p', note)
      const item = data.item
      requireData(item?.id === id && item.category === category && item.version === version &&
        typeof item.title === 'string' && Array.isArray(data.links) && Array.isArray(data.refs) &&
        Array.isArray(item.pdf_targets) && Array.isArray(item.sources) && (data.excerpt === null || typeof data.excerpt === 'string'))
      const fragment = document.createDocumentFragment()
      fragment.append(element('h3', item.title), element('small', '版本 ' + version))
      if (note) fragment.append(element('p', note))
      if (item.metadata_conflict) fragment.append(element('p', '同一 DOI 的来源元数据有差异，请核对出处。'))
      if (item.doi) {
        const doi = element('p','DOI ')
        if (/^10\.\d{4,9}\/[^\s\\\u0000-\u001f]+$/i.test(item.doi)) {
          const url = 'https://doi.org/' + item.doi.split('/').map(encodeURIComponent).join('/')
          const link = actionLink(() => follow({kind:'external',url}))
          link.textContent = item.doi
          doi.append(link)
        } else doi.append(item.doi)
        fragment.append(doi)
      }
      // Keep excerpts inert. Only the registered, versioned targets can initiate navigation.
      const targetKey = (t: Target) => JSON.stringify([t.source_project,t.kind,t.id,t.version])
      const linked = new Set<string>()
      if (data.excerpt) {
        const excerpt = element('p', undefined, 'knowledge-excerpt')
        let offset = 0
        if (category === 'wiki') for (const match of data.excerpt.matchAll(/\[\[([^\[\]|\n]+)(?:\|([^\[\]\n]+))?\]\]/g)) {
          const name = match[1].trim()
          const matches = data.links.filter(t => t.kind === 'document' && (t.id === name || known.get(t.id)?.title === name))
          // Older projections send the authorized entries but omit resolved Wiki links.
          // A plain name can be resolved locally once the complete topic directory is known.
          if (!matches.length && complete && (scope.legacy || scope.local) && !/[\\/#:]/.test(name) && name !== '.' && name !== '..') {
            const peers = Array.from(known.values()).filter(peer => peer.topic_id === item.topic_id &&
              (peer.id === name || peer.title === name || peer.title === name + '.md'))
            if (peers.length === 1) matches.push({kind:'document', id:peers[0].id, version:peers[0].version})
          }
          if (matches.length !== 1 || match.index! > 0 && data.excerpt[match.index! - 1] === '!') continue
          const target = matches[0]
          requireData(typeof target.id === 'string' && target.id && typeof target.version === 'string' && target.version)
          const original = originalLink(target, reader)
          if (!original && !scope.legacy && !scope.local) continue
          if (original) original.textContent = match[2] || name
          excerpt.append(data.excerpt.slice(offset, match.index), original ?? button(match[2] || name, () => openEntry(target.id, target.version)))
          linked.add(targetKey(target))
          offset = match.index! + match[0].length
        }
        excerpt.append(data.excerpt.slice(offset))
        fragment.append(excerpt)
      }
      for (const target of [...data.links,...item.pdf_targets]) {
        if (linked.has(targetKey(target))) continue
        linked.add(targetKey(target))
        requireData(typeof target.id === 'string' && target.id && typeof target.version === 'string' && target.version)
        const row = element('p')
        const original = originalLink(target, reader)
        if (original) {
          row.append(original)
          if (target.source_project) row.append(element('small', '来源项目 · ' + projectName(reader, target.source_project)))
        } else if (!scope.legacy && !scope.local) {
          row.append(element('span','阅读目标待核 · ' + target.id))
        } else if (target.kind === 'document' && category === 'wiki') {
          row.append(button(known.get(target.id)?.title ?? target.id, () => openEntry(target.id, target.version)))
        } else if (target.kind === 'document' && opaqueId(target.id)) {
          const link = element('a', '打开文档 · ' + target.id)
          link.href = '#/doc/' + encodeURIComponent(target.id)
          row.append(link)
        } else {
          const url = target.kind === 'registered_pdf' && assetUrl(target.id)
          if (url) {
            const link = element('a','打开 PDF · ' + target.id)
            link.href = url
            link.target = '_blank'
            link.rel = 'noopener noreferrer'
            row.append(link)
          } else row.append(element('span','阅读目标待核 · ' + target.id))
        }
        row.append(element('small','版本 ' + target.version))
        fragment.append(row)
      }
      if (category === 'published' && !data.excerpt && !item.pdf_targets.length && !data.links.length) {
        fragment.append(element('p','尚无可打开的阅读目标。'))
      }
      if (category === 'library' && !item.pdf_targets.length) fragment.append(element('p','此条题录暂无可定位的 PDF。'))
      for (const ref of data.refs.length ? data.refs : item.sources) fragment.append(element('p', [ref.source_project ? projectName(reader, ref.source_project) : ref.source_id, ref.locator, ref.version, ref.sha256].join(' · ')))
      return fragment
    }, '当前条目或指定版本暂未提供。')
  }

  function topicList(topic: string | null, subdir = '') {
    let branch = topics.get(topic)
    if (!branch) {
      const root = element('details')
      root.open = true
      root.append(element('summary', topic ?? '未标项目'))
      branch = {root, lists:new Map()}
      topics.set(topic, branch)
      listing.insertBefore(root, topic === null ? null : topics.get(null)?.root ?? null)
    }
    const existing = branch.lists.get(subdir)
    if (existing) return existing
    const list = element('ul', undefined, 'catalog-list')
    if (subdir) {
      const folder = element('details')
      folder.open = true
      folder.append(element('summary', subdir), list)
      const later = wikiFolders.slice(wikiFolders.indexOf(subdir)+1)
        .map(name => branch.lists.get(name)).find(Boolean)
      branch.root.insertBefore(folder, later?.parentElement ?? null)
    } else branch.root.append(list)
    branch.lists.set(subdir, list)
    return list
  }

  const flat = element('ul', undefined, 'catalog-list')
  function clearEntries() {
    project.hidden = true
    listing.replaceChildren()
    flat.replaceChildren()
    known.clear()
    topics.clear()
    details.clear()
    detail.hidden = true
  }
  function load(cursor?: string) {
    void pages.load(async (child: Reader) => {
      const api: CatalogReads = child
      const params: Record<string,string> = {category, ...catalogScope(scope)}
      if (cursor) params.cursor = cursor
      if (activeTopic) params.topic_id = activeTopic
      let page: EntriesPage
      try {
        page = await api.catalog<EntriesPage>('knowledge/entries', params)
      } catch (err) {
        if (!cursor && !scope.project && !scope.legacy && !scope.local && err instanceof ReadError && [404,503,504].includes(err.status)) {
          page = await api.catalog<EntriesPage>('knowledge/entries', {category, scope:'project'})
          scope = {...scope, local:true}
          project.replaceChildren(element('h3', '来源范围 · ' + projectName(reader, reader.binding.project_id)))
          listing.append(element('p','全项目目录暂不可读，当前仅展示本项目。'))
        } else {
          if (!child.signal.aborted && err instanceof ReadError && [401,403,409].includes(err.status)) clearEntries()
          throw err
        }
      }
      active(child.signal)
      if (category === 'library' && !cursor && page.library_topics?.length) {
        if (sourceLabel && !scope.project) sourceLabel.hidden = true
        picker.replaceChildren()
        const option = (id: string, label: string) => {
          const tab = button(label, () => {
            if (activeTopic === id) return
            activeTopic = id
            clearEntries()
            cursors.clear()
            partial = complete = false
            load()
          })
          if (activeTopic === id) tab.setAttribute('aria-current','true')
          picker.append(tab)
        }
        option('', '全部课题')
        for (const topic of page.library_topics) option(topic.id, topic.label + ' · ' + topic.count)
      }
      const total = page.total_count
      if (!cursor && !scope.project && count === undefined && typeof total === 'number' && Number.isSafeInteger(total) && total >= 0) {
        project.querySelector('small')?.remove()
        project.append(element('small', (page.source_issues?.length ? '已读到 ' : '共 ') + total + (category === 'library' ? ' 条题录' : ' 篇笔记')))
      }
      const note = coverageText(page.coverage)
      if (['denied','no_source'].includes(page.coverage.status) || (cursor && page.snapshot !== snapshot)) {
        clearEntries()
        if (page.coverage.status === 'no_source' && (!cursor || page.snapshot === snapshot))
          return element('p', category === 'library' ? '所选范围尚未绑定文献索引。' : note)
        return element('p', cursor && page.snapshot !== snapshot ? '数据版本已变化，请重新打开分类。' : note)
      }
      requireData(Array.isArray(page.items) && (page.next_cursor === null ||
        typeof page.next_cursor === 'string' && page.next_cursor.length > 0 && !cursors.has(page.next_cursor)))
      for (const item of page.items) {
        requireData(Array.isArray(item.sources) && item.category === category && typeof item.id === 'string' && item.id &&
          typeof item.version === 'string' && item.version && typeof item.title === 'string' &&
          (category !== 'wiki' || typeof item.topic_id === 'string' && item.topic_id && wikiFolders.includes(item.subdir ?? '')))
      }
      snapshot = page.snapshot
      if (page.items.length) project.hidden = false
      partial ||= page.coverage.status === 'partial'
      for (const item of page.items) {
        let list = flat
        if (category === 'wiki') list = topicList(item.topic_label || item.topic_id!, item.subdir!)
        if (category === 'library' && !activeTopic)
          list = topicList(item.topic_label || item.topic_id || null)
        if (list === flat && !flat.parentNode) listing.append(flat)
        known.set(item.id, item)
        const row = element('li')
        row.append(button(item.title, () => openEntry(item.id, item.version)))
        if (item.doi) row.append(element('small', 'DOI ' + item.doi))
        const projects = [...new Set(item.sources.map(ref => ref.source_project).filter((id): id is string => Boolean(id)))]
        if (projects.length && category !== 'wiki' && !item.topic_label) row.append(element('small', '来源项目 · ' + projects.map(id => projectName(reader,id)).join('、')))
        list.append(row)
      }
      const result = document.createDocumentFragment()
      if (page.source_issues?.length) {
        if (!cursor) {
          const warning = element('div', undefined, 'source-warning')
          if (page.items.length) warning.append(element('p', '仅显示可读取来源的结果。'))
          for (const issue of page.source_issues) {
            const reason = issue.reason === 'source_changed'
              ? '文献索引已更新，请让工作台维护者核对并更新索引登记。'
              : '来源暂时无法读取，请重试。若仍失败，请检查来源目录和读取权限。'
            warning.append(element('p', projectName(reader, issue.project_id) + ' · ' + reason))
          }
          warning.append(button('重新读取', () => { clearEntries(); cursors.clear(); partial = false; load() }))
          listing.prepend(warning)
        }
      } else if (category === 'library' && !cursor && !page.items.length && page.coverage.reason === 'holdings_unbound') {
        listing.append(element('p', '所选文献索引暂无题录。'))
      } else if (note && page.coverage.reason !== 'holdings_unbound' &&
          !Array.from(listing.children).some(node => node.tagName === 'P' && node.textContent === note)) {
        listing.append(element('p', note))
      }
      if (page.next_cursor) {
        const next = page.next_cursor
        cursors.add(next)
        result.append(button('读取下一页', () => load(next)))
      } else {
        complete = !partial
      }
      return result
    }, '当前服务暂未提供此分类。')
  }
  load()
}

export function knowledge(reader: Reader, panel: HTMLElement, onError: OnError,
    follow: (target: LinkAction) => void, showLibrary = false) {
  const nav = element('nav', undefined, 'knowledge-categories')
  nav.setAttribute('aria-label','知识分类')
  const status = element('div')
  status.setAttribute('aria-live','polite')
  const filter = element('select')
  filter.add(new Option('全部项目', ''))
  const filterLabel = element('label', '来源项目')
  filterLabel.append(filter)
  filterLabel.hidden = true
  const content = element('div')
  panel.append(filterLabel, status, content)
  const buttons = new Map<ReadableCategory, HTMLButtonElement>()
  const counts = new Map<ReadableCategory, number>()
  let current: AbortController | undefined
  let selected: ReadableCategory | undefined
  let legacy = true
  let local = false
  reader.signal.addEventListener('abort', () => current?.abort(), {once:true})
  function select(id: ReadableCategory) {
    if (reader.signal.aborted) return
    if (id === 'library' && selected !== id) filter.value = ''
    current?.abort()
    current = new AbortController()
    const child = reader.withSignal(current.signal)
    for (const [key, btn] of buttons) {
      if (key === id) btn.setAttribute('aria-current','true')
      else btn.removeAttribute('aria-current')
    }
    selected = id
    filterLabel.hidden = legacy || local || id === 'published' || id === 'wiki'
    content.replaceChildren()
    const region = section(content, categoryLabels[id])
    if (id === 'memory') {
      memoryPanel(child, region, onError, !legacy, filter.value || undefined)
      return
    }
    entryBrowser(child, region, onError, id, follow, {project:id === 'published' || id === 'wiki' ? undefined : filter.value || undefined, legacy, local:local || !legacy && id === 'published'}, counts.get(id), filterLabel)
  }
  filter.onchange = () => { if (selected) select(selected) }

  void readArea(reader, status, onError).load(async child => {
    const api: CatalogReads = child
    let rows: Category[]
    try {
      let data: {categories:Category[]; source_projects?:string[]}
      try {
        data = await api.catalog('knowledge/categories', {summary:'registration'})
      } catch (err) {
        if (!(err instanceof ReadError)) throw err
        if (err.status === 400) data = await api.catalog('knowledge/categories')
        else if ([503,504].includes(err.status)) {
          data = await api.catalog('knowledge/categories', {scope:'project', summary:'registration'})
          local = true
        } else throw err
      }
      rows = data.categories
      legacy = !Array.isArray(data.source_projects)
      filterLabel.hidden = legacy || local
      if (!legacy && !local) {
        requireData(data.source_projects!.every(id => typeof id === 'string' && id))
        for (const project of new Set(data.source_projects)) filter.add(new Option(projectName(reader, project), project))
      }
      if (local) panel.insertBefore(element('p','全项目目录暂不可读，当前仅展示本项目。'),content)
    } catch (err) {
      if (err instanceof ReadError && err.status === 404 && !child.signal.aborted) {
        if (showLibrary) {
          select('library')
          return document.createTextNode('')
        }
        select('memory')
      }
      throw err
    }
    active(child.signal)
    requireData(Array.isArray(rows) && new Set(rows.map(c => c.id)).size === rows.length)
    for (const row of rows) {
      requireData(Object.hasOwn(categoryLabels,row.id) && Array.isArray(row.counts) &&
        ['available','partial','unbound','disabled'].includes(row.availability) &&
        row.counts.every(metric => typeof metric.unit === 'string' &&
          (metric.count === null || Number.isSafeInteger(metric.count) && metric.count >= 0)))
    }
    nav.replaceChildren()
    buttons.clear()
    counts.clear()
    for (const id of Object.keys(primaryCount) as ReadableCategory[]) {
      const row = rows.find(row => row.id === id)
      if (!row || (id !== 'memory' && (row.availability === 'unbound' || row.availability === 'disabled'))) continue
      if (id === 'memory' && legacy && row.availability === 'unbound' &&
          rows.some(other => other.id !== 'memory' && ['available','partial'].includes(other.availability))) continue
      const count = row.counts.find(metric => metric.unit === primaryCount[id])?.count
      // Keep cross-project memory search available when this project has no local memory.
      if (count === 0 && id !== 'memory' && !(id === 'published' && row.availability === 'available')) continue
      if (typeof count === 'number') counts.set(id, count)
      const btn = button(categoryLabels[id], () => select(id))
      buttons.set(id, btn)
      nav.append(btn)
    }
    if (buttons.size) panel.insertBefore(nav, status)
    else nav.remove()
    if (showLibrary) select('library')
    else if (!legacy && buttons.size) select(buttons.keys().next().value!)
    return document.createTextNode('')
  }, '当前服务暂未提供知识分类目录。')
}

function memoryPanel(reader: Reader, panel: HTMLElement, onError: OnError, aggregate = false, project?: string) {
  if (aggregate) {
    searchForm(reader, section(panel,'检索知识'), onError, project)
    if (project !== reader.binding.project_id) return
  }
  const overview = element('div')
  panel.append(overview)
  const search = section(panel,'检索知识')
  const browse = section(panel,'知识条目')
  const detail = section(panel,'条目详情')
  const body = element('div')
  detail.append(body)
  detail.hidden = true
  const details = readArea(reader, body, onError)
  function showDetail(id: string) {
    detail.hidden = false
    detail.tabIndex = -1
    detail.focus()
    void details.load(async child => {
      const item = await child.knowledgeItem<Detail>(id)
      requireData(item.memory_id === id && Array.isArray(item.sources))
      const fragment = document.createDocumentFragment()
      fragment.append(element('h3', item.title || id))
      if (item.snippet) fragment.append(element('p', item.snippet))
      fragment.append(element('h4', 'L1 出处'))
      for (const ref of item.sources) {
        const entry = element('p')
        entry.append(sourceLink(ref.location), element('small', 'SHA-256 ' + ref.source_sha256))
        fragment.append(entry)
      }
      if (!item.sources.length) fragment.append(element('p','暂无可定位的来源。'))
      return fragment
    }, '未找到此知识条目。')
  }
  if (!aggregate) searchForm(reader, search, onError)
  else search.hidden = true
  void readArea(reader, overview, onError).load(async child => {
    const data = await child.catalog<Overview>('knowledge/overview')
    active(child.signal)
    return overviewCard(data)
  })
  const filter = element('select')
  filter.add(new Option('全部状态', ''))
  for (const [value, label] of Object.entries(zones)) filter.add(new Option(label, value))
  const label = element('label', '状态筛选')
  label.append(filter)
  browse.append(label)
  const refresh = pagedList<Entry>(reader, browse, onError, (child,cursor) => {
    const params: Record<string,string> = {}
    if (filter.value) params.status = filter.value
    if (cursor) params.cursor = cursor
    return child.catalog('knowledge/items', params)
  }, item => {
    const li = element('li')
    li.append(button(item.title || item.memory_id, () => showDetail(item.memory_id)), element('small', zones[item.memory_status]))
    return li
  }, '此状态下暂无知识条目。')
  filter.onchange = () => { details.clear(); detail.hidden = true; refresh() }
  refresh()
}

interface ReviewItem {
  item_id: string; snippet: string
  rule_hit_json: {classification: string; rules: string[]}
}
const reasons: Record<string,string> = {
  conflict:'已有记录之间存在冲突', missing_reference:'缺少来源引用', cross_project:'来源属于其他项目',
  ungrounded_model:'模型生成的说法缺少证据', missing_verification:'仍需核实结果', sensitive:'含敏感信息',
  overclaim:'结论超出证据范围', injection:'内容含干预审核的指令', source_not_allowlisted:'来源尚未获认可'
}
const classes: Record<string,string> = {authoritative:'权威', pending:'待审', untrusted:'不可信'}
const operations: Record<string,string> = {
  baseline:'建立基线', snapshot:'保存快照', summarize:'汇总记忆', promote:'提升为权威',
  archive:'归档', quarantine:'隔离', discard:'舍弃', rollback:'回档'
}
interface Snapshot {epoch: string; op: string; target?: string; ts: string}
export function review(reader: Reader, panel: HTMLElement, onError: OnError) {
  panel.append(element('span','只读展示','badge'))
  const queue = section(panel,'待审项')
  pagedList<ReviewItem>(reader, queue, onError,
    (child,cursor) => child.catalog('review', cursor ? {cursor} : {}), item => {
      const li = element('li')
      const {rules, classification} = item.rule_hit_json
      requireData(Array.isArray(rules))
      li.append(element('strong', item.snippet || item.item_id),
        element('small', '建议分类 · ' + (classes[classification] ?? '未判定') + '　' + item.item_id),
        element('p', rules.length ? rules.map(key => reasons[key] ?? '其他依据（' + key + '）').join('，') : '暂无分类依据。'))
      return li
    }, '暂无待审项')()
  const history = section(panel,'回档历史')
  pagedList<Snapshot>(reader, history, onError, async (child,cursor) => {
    const page = await child.catalog<{snapshots: Snapshot[]; next_cursor?: string | null}>('review/history', cursor ? {cursor} : {})
    return {items:page.snapshots, next_cursor:page.next_cursor} satisfies ListPage<Snapshot>
  }, item => {
    const li = element('li')
    li.append(element('strong', '版本 ' + item.epoch + ' · ' + (operations[item.op] ?? '历史记录')),
      element('small', item.ts))
    if (item.target) li.append(element('span', item.target))
    return li
  }, '暂无回档历史。')()
}
