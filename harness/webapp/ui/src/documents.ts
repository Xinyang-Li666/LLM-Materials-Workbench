import { active, sha256, Reader, ReadError, type DocumentEntry, type DocumentList } from './api'
import { button, element } from './dom'
import { Report } from './report'
import { opaqueId, type LinkAction } from './report-links'

const mainReport = '研究主报告.md'
const groups = ['主报告', '看板说明', '专题']
function groupFor(path: string, main: string | undefined) {
  const name = path.split('/').at(-1)!
  return path === main ? 0 : /^README\.md$/i.test(name) || name.includes('说明') ? 1 : 2
}
function modified(entry: DocumentEntry) {
  return typeof entry.mtime === 'number' ? entry.mtime : Date.parse(entry.mtime) || 0
}
function requestedPath() {
  if (!location.hash.startsWith('#/doc/')) return
  try { return decodeURIComponent(location.hash.slice(6).split('?')[0]) } catch { return '' }
}
function loading(label: string) {
  const node = element('div', label, 'skeleton')
  node.setAttribute('aria-busy', 'true')
  return node
}
function errorCard(err: unknown, retry: () => void, label = '重新读取') {
  const status = err instanceof ReadError ? err.status : 0
  const reasons: Record<number, string> = {
    400: '文档路径无效', 403: '无权读取此文档', 404: '未找到此文档', 409: '文档版本已变化',
    413: '文档超过大小上限', 415: '编码不支持', 422: '来源校验失败', 429: '读取过于频繁'
  }
  const node = element('section', undefined, 'panel')
  node.setAttribute('role', 'alert')
  node.append(element('p', (status ? 'HTTP ' + status : '网络错误') + ' · ' + (reasons[status] ?? '暂时无法读取')),
    button(label, retry))
  return node
}
function sessionError(err: unknown) {
  return err instanceof ReadError && (err.status === 401 || err.code === 'BINDING_CHANGED')
}

export async function browseDocuments(reader: Reader, root: HTMLElement, onError: (err: unknown) => void,
    legacyReport: () => void, followLink: (target: LinkAction) => void) {
  const {signal} = reader
  root.replaceChildren(loading('正在读取项目文档…'))
  let catalog: DocumentList
  try {
    catalog = await reader.documents()
    active(signal)
  } catch (err) {
    if (signal.aborted) return
    // An older server has no directory route. Its registered, versioned report remains readable.
    if (err instanceof ReadError && err.status === 404 && err.code === 'READ_FAILED' && requestedPath() === undefined) legacyReport()
    else if (sessionError(err)) onError(err)
    else root.replaceChildren(errorCard(err, () => void browseDocuments(reader, root, onError, legacyReport, followLink)))
    return
  }

  const reports = catalog.reports ?? []
  const primary = reports.find(r => r.kind === 'main')
  const main = primary ? catalog.items.find(item => primary.doc_id && item.doc_id === primary.doc_id)?.path :
    catalog.items.find(item => item.group === '主报告')?.path ?? mainReport
  const group = (path:string) => groupFor(path, main)
  const entries = catalog.items.slice().sort((a,b) => group(a.path) - group(b.path) ||
    modified(b) - modified(a) || a.path.localeCompare(b.path, 'zh-CN'))
  const layout = element('div', undefined, 'document-browser')
  const sidebar = element('nav', undefined, 'document-nav')
  sidebar.setAttribute('aria-label', '项目文档')
  sidebar.append(element('h2', '项目文档'))
  const list = element('div', undefined, 'document-list')
  sidebar.id = 'project-documents'
  const narrow = window.matchMedia('(width < 720px)')
  const drawer = element('dialog', undefined, 'document-drawer')
  drawer.setAttribute('aria-label', '项目文档')
  let wideOpen = true
  try { wideOpen = localStorage.getItem('ui.documents.expanded') !== 'false' } catch {}
  const toggle = button('项目文档', () => {
    if (narrow.matches) {
      drawer.showModal()
      syncToggle()
    } else {
      wideOpen = !wideOpen
      try { localStorage.setItem('ui.documents.expanded', String(wideOpen)) } catch {}
      arrange()
    }
  })
  toggle.className = 'document-toggle'
  toggle.setAttribute('aria-controls', sidebar.id)
  const close = button('关闭文档列表', () => drawer.close())
  close.className = 'document-close'
  drawer.addEventListener('close', syncToggle)
  drawer.onclick = event => {
    if (event.target === drawer && event.clientX >= drawer.getBoundingClientRect().right) drawer.close()
  }
  function syncToggle() {
    const expanded = narrow.matches ? drawer.open : wideOpen
    toggle.setAttribute('aria-expanded', String(expanded))
    toggle.textContent = expanded ? '收起项目文档' : '展开项目文档'
  }
  function arrange() {
    if (drawer.open) drawer.close()
    if (narrow.matches) drawer.append(sidebar)
    else layout.prepend(sidebar)
    sidebar.hidden = !narrow.matches && !wideOpen
    layout.classList.toggle('full-width', narrow.matches || !wideOpen)
    syncToggle()
  }
  const panel = element('section', undefined, 'document-body')
  panel.setAttribute('aria-label', '文档正文')
  panel.tabIndex = 0
  sidebar.append(close, list)
  if (catalog.truncated) sidebar.append(element('small', '仅显示前 5000 项'))
  layout.append(panel)
  const picker = element('select')
  picker.setAttribute('aria-label', '研究报告')
  const note = element('small')
  note.setAttribute('role', 'status')
  const activeBranch = reports.find(r => r.branch_id === catalog.active_branch_id && r.kind === 'branch')
  const missingText = activeBranch?.availability === 'unbound' ? '当前分支报告尚未绑定，请先登记读取权限。' :
    activeBranch ? '当前分支尚未形成报告。' : '项目主报告暂不可用。'
  if (reports.length) {
    const controls = element('div', undefined, 'branch-report-controls')
    const empty = element('option', '选择报告')
    empty.disabled = true
    empty.value = ''
    picker.append(empty)
    for (const r of reports) {
      const suffix = r.availability === 'missing' ? '（尚无报告）' : r.availability === 'unbound' ? '（未绑定）' : ''
      const option = element('option', r.label + suffix)
      option.disabled = !r.doc_id
      option.value = r.doc_id ?? 'unavailable:' + r.branch_id
      picker.append(option)
    }
    picker.value = activeBranch && !activeBranch.doc_id ? 'unavailable:' + activeBranch.branch_id : ''
    picker.onchange = () => {
      const index = entries.findIndex(entry => entry.doc_id === picker.value)
      if (index >= 0) void open(index, 'push')
    }
    controls.append(toggle, element('span', '研究报告'), picker, note)
    root.replaceChildren(controls, layout, drawer)
  } else root.replaceChildren(toggle, layout, drawer)
  arrange()
  narrow.addEventListener('change', arrange, {signal})
  if (!entries.length) {
    panel.append(element('p', reports.length ? missingText : '项目根下未找到 .md'))
    return
  }

  let selected = -1, focused = 0
  let reading: AbortController | undefined
  signal.addEventListener('abort', () => reading?.abort(), {once: true})
  const buttons: HTMLButtonElement[] = []
  function move(index: number, focus: boolean) {
    buttons[focused].tabIndex = -1
    focused = index
    buttons[index].tabIndex = 0
    if (focus) buttons[index].focus()
  }
  async function open(index: number, historyMode: 'push' | 'replace', route?: string, line?: number) {
    reading?.abort()
    reading = new AbortController()
    const child = reader.withSignal(reading.signal)
    if (selected >= 0) buttons[selected].removeAttribute('aria-current')
    selected = index
    const {path,doc_id} = entries[index]
    picker.value = reports.find(r => r.doc_id === doc_id)?.doc_id ?? ''
    note.textContent = activeBranch && activeBranch.doc_id !== doc_id ? '本次委托归属 · ' + activeBranch.label : ''
    const hash = route ?? '#/doc/' + encodeURIComponent(opaqueId(entries[index].doc_id) ? entries[index].doc_id! : path)
    if (location.hash !== hash) {
      if (historyMode === 'push') history.pushState(null, '', hash)
      else history.replaceState(null, '', hash)
    }
    move(index, false)
    buttons[index].setAttribute('aria-current', 'page')
    if (drawer.open) drawer.close()
    const name = element('div', path, 'document-name')
    document.title = Array.from(path.split('/').at(-1)!).slice(0,40).join('')
    panel.replaceChildren(name, loading('正在读取文档…'))
    try {
      const data = await child.document(path)
      active(child.signal)
      const report = new Report({...data, reader: child, pages: [],
        registeredImages: async () => {
          const page = await child.page('reports')
          const digest = await sha256(new TextEncoder().encode(data.text).buffer)
          return page.digest === digest ? page.image_map ?? [] : []
        }}, onError, followLink)
      panel.replaceChildren(name, data.text ? report.render() : element('p', '此版本的原文为空。'))
      if (line) {
        const block = Array.from(panel.querySelectorAll<HTMLElement>('.paper [data-line]')).find(node =>
          Number(node.dataset.line) <= line && line <= Number(node.dataset.endLine ?? node.dataset.line))
        block?.scrollIntoView()
      }
    } catch (err) {
      if (child.signal.aborted) return
      if (sessionError(err)) onError(err)
      else panel.replaceChildren(name, errorCard(err, () => void open(index, 'replace', route, line)))
    }
  }
  entries.forEach(({path}, index) => {
    if (!index || group(path) !== group(entries[index - 1].path)) {
      list.append(element('h3', groups[group(path)]))
    }
    const item = button(path, () => void open(index, 'push'))
    item.tabIndex = -1
    item.onfocus = () => move(index, false)
    buttons.push(item)
    list.append(item)
  })
  document.addEventListener('keydown', event => {
    if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey || event.defaultPrevented) return
    if (event.target instanceof Element && event.target.closest('input, select, textarea, [contenteditable=true]')) return
    const inList = list.contains(event.target as Node)
    const key = event.key
    let index = focused
    if (inList && key === 'Home') index = 0
    else if (inList && key === 'End') index = entries.length - 1
    else if (inList && key === 'ArrowDown') index++
    else if (inList && key === 'ArrowUp') index--
    else if (key === 'g' || key === 'n' || key === 'p') {
      index = key === 'g' ? entries.findIndex(item => item.path === main) : selected + (key === 'n' ? 1 : -1)
      if (index < 0 || index >= entries.length) return
      void open(index, 'push')
    } else return
    event.preventDefault()
    move(Math.max(0, Math.min(entries.length - 1, index)), inList)
  }, {signal})
  const defaultIndex = Math.max(0, entries.findIndex(item => item.path === (catalog.default ?? mainReport)))
  function openDefault() {
    if (!reports.length || catalog.default) return void open(defaultIndex, 'replace')
    reading?.abort()
    if (selected >= 0) buttons[selected].removeAttribute('aria-current')
    selected = -1
    picker.value = activeBranch ? 'unavailable:' + activeBranch.branch_id : ''
    note.textContent = ''
    panel.replaceChildren(element('p', missingText))
  }
  function followHash() {
    const id = requestedPath()
    if (id === undefined) return openDefault()
    const route = location.hash
    const line = Number(new URLSearchParams(route.split('?')[1]).get('line'))
    const index = entries.findIndex(item => item.doc_id === id || item.path === id)
    if (index >= 0) {
      void open(index, 'replace', route, Number.isSafeInteger(line) && line > 0 ? line : undefined)
    } else {
      reading?.abort()
      if (selected >= 0) buttons[selected].removeAttribute('aria-current')
      selected = -1
      move(defaultIndex, false)
      document.title = '项目文档'
      panel.replaceChildren(errorCard(new ReadError(404, 'NOT_FOUND'), openDefault, '打开默认文档'))
    }
  }
  window.addEventListener('hashchange', followHash, {signal})
  followHash()
}
