import './theme.css'
import { browseDocuments } from './documents'
import { setupFontScale } from './font'
import { active, DocumentRead, Reader, ReadError, session, sessionAction, type Evidence, type ReadCache, type Session, type View } from './api'
import { button, coverageMessage, element } from './dom'
import { Report } from './report'
import type { LinkAction } from './report-links'
import { tools, jobs } from './project-sources'
import { agents } from './agents'
import { materials } from './materials'
import { knowledge } from './knowledge'
import { results } from './results'
import { evidence } from './evidence'

const content = document.querySelector<HTMLElement>('#content')!
const status = document.querySelector<HTMLElement>('#status')!
const actions = document.querySelector<HTMLElement>('#actions')!
const workspace = document.querySelector<HTMLElement>('#workspace')!
const projectPicker = document.querySelector<HTMLElement>('#project-picker')!
const projects = document.querySelector<HTMLSelectElement>('#projects')!
const theme = document.querySelector<HTMLSelectElement>('#theme')!
const logout = document.querySelector<HTMLButtonElement>('#logout')!
const navigation = document.querySelectorAll<HTMLButtonElement>('button[data-view]')
const cache: ReadCache = new Map()
let current: Session | undefined
let lastEvidence: Evidence | undefined
let controller = new AbortController()
let expiry: number | undefined
type Screen = Exclude<View, 'literature'>
let view: Screen = 'reports'

function reset() {
  controller.abort()
  controller = new AbortController()
  document.title = '材料科研工作台'
  if (projectPicker.parentElement !== workspace) workspace.prepend(projectPicker)
  content.replaceChildren()
  actions.replaceChildren()
  status.textContent = ''
  return controller.signal
}
function clearSession() {
  reset()
  window.clearTimeout(expiry)
  cache.clear()
  lastEvidence = undefined
  current = undefined
  projects.replaceChildren()
  projects.disabled = true
  logout.hidden = true
  for (const tab of navigation) tab.disabled = true
}
function explain(err: unknown, signal: AbortSignal) {
  if (signal.aborted) return
  const error = err instanceof ReadError ? err : new ReadError(0, 'NETWORK')
  cache.clear()
  if (error.status === 401 || error.code === 'BINDING_CHANGED' || !current) clearSession()
  else reset()
  const messages: Record<number,string> = {
    401: '会话已失效。请从本机配对入口建立会话，再重新读取。',
    403: coverageMessage.denied, 404: coverageMessage.denied,
    409: error.code === 'STALE_READ' ? '来源版本或摘要已变化。请从首页重新读取。' : '项目绑定已变化，请重新读取。',
    422: '来源校验失败。请重新读取。', 429: '读取过于频繁，请稍后重试。',
    503: '来源暂时不可用。', 504: '来源读取超时。'
  }
  status.textContent = messages[error.status] ?? '读取失败，请重新读取。'
  actions.append(button('重新读取', () => void connect()))
}
async function connect() {
  clearSession()
  const signal = controller.signal
  status.textContent = '正在读取会话…'
  try {
    const next = await session(signal)
    active(signal)
    const remaining = Date.parse(next.expires_at) - Date.now()
    if (!(remaining > 0)) throw new ReadError(401, 'SESSION')
    current = next
    for (const project of next.projects) {
      const id = typeof project === 'string' ? project : project.project_id
      const name = typeof project === 'string' ? id : project.name ?? id
      projects.append(new Option(name, id))
    }
    projects.value = next.project_id
    projects.disabled = projects.length < 2
    logout.hidden = false
    expiry = window.setTimeout(() => explain(new ReadError(401, 'SESSION'), controller.signal), Math.min(remaining, 2147483647))
    const linked = linkedView(location.hash)
    openView(linked ?? view, linked === 'knowledge')
  } catch (err) { explain(err, signal) }
}
async function downloadAsset(url: string, filename: string, signal: AbortSignal) {
  try {
    const response = await fetch(url, {mode: 'same-origin', redirect: 'error', signal})
    if (!response.ok) throw new ReadError(response.status, 'DOWNLOAD_FAILED')
    const blob = await response.blob()
    active(signal)
    const anchor = element('a')
    anchor.href = URL.createObjectURL(blob)
    anchor.download = filename
    anchor.click()
    window.setTimeout(() => URL.revokeObjectURL(anchor.href), 1000)
  } catch (err) {
    if (!signal.aborted) status.textContent = '附件下载失败' + (err instanceof ReadError ? '（HTTP ' + err.status + '）' : '') + '。'
  }
}

function followLink(target: LinkAction) {
  if (target.kind === 'doc') {
    location.hash = '/doc/' + target.id + (target.line ? '?line=' + target.line : '')
    return
  }
  if (target.kind === 'asset') {
    if (target.download) {
      void downloadAsset(target.url, target.download, controller.signal)
      return
    }
    const anchor = element('a')
    anchor.href = target.url
    anchor.rel = 'noopener noreferrer'
    anchor.target = '_blank'
    anchor.click()
    return
  }
  if (!window.confirm('在系统浏览器中打开外部链接？\n' + target.url)) return
  const host = window as Window & {
    shell?: {openExternal(url: string): Promise<void> | void}
    chrome?: {webview?: unknown}
  }
  if (typeof host.shell?.openExternal === 'function') {
    void Promise.resolve().then(() => host.shell!.openExternal(target.url)).catch(() => {
      status.textContent = '系统浏览器未能打开外部链接。'
    })
  } else if (window === window.top && !host.chrome?.webview && !/Electron|WebView/i.test(navigator.userAgent)) {
    window.open(target.url, '_blank', 'noopener,noreferrer')
  } else {
    status.textContent = '当前宿主未提供系统浏览器入口。可复制此地址打开：' + target.url
  }
}
const materialsHash = '#/materials'
function linkedView(hash: string): Screen | undefined {
  if (hash === materialsHash) return 'materials'
  if (hash === '#/agents') return 'agents'
  if (/^(?:#\/?literature|#\/knowledge\/library)(?:\?|$)/.test(hash)) return 'knowledge'
  if (hash.startsWith('#/doc/')) return 'reports'
}

function openView(selected: Screen, showLibrary = false) {
  if (!current) return
  view = selected
  const signal = reset()
  const reader = new Reader(current, signal, cache)
  for (const tab of navigation) {
    tab.disabled = false
    if (tab.dataset.view === (view === 'results' || view === 'evidence' ? 'jobs' : view)) tab.setAttribute('aria-current', 'page')
    else tab.removeAttribute('aria-current')
  }
  status.textContent = '正在读取…'
  if (selected === 'evidence') {
    actions.append(button('返回计算任务', () => openView('jobs')))
    void reader.evidence().then(data => {
      active(signal)
      status.textContent = coverageMessage[data.coverage]
      if (data.coverage === 'denied' || data.coverage === 'no_source') {
        lastEvidence = undefined
        cache.clear()
        return
      }
      lastEvidence = data
      content.replaceChildren(evidence(data))
    }).catch(err => {
      if (signal.aborted) return
      if (lastEvidence && err instanceof ReadError && (err.status === 503 || err.status === 504)) {
        const reason = err.status === 504 ? '读取超时' : '来源暂时不可用'
        status.textContent = reason + '。显示上次成功观测（stale），最后成功时刻 ' + lastEvidence.checked_at
        content.replaceChildren(evidence(lastEvidence))
        actions.append(button('重新读取', () => openView('evidence')))
        return
      }
      lastEvidence = undefined
      explain(err, signal)
    })
    return
  }
  if (selected !== 'reports' && selected !== 'results') {
    status.textContent = ''
    const title = {materials:'材料库', knowledge:'知识库', tools:'工具库', jobs:'计算任务', agents:'协作轨迹'}[selected]
    document.title = title
    const panel = element('section', undefined, 'panel catalog')
    panel.append(element('h1', title))

    content.append(panel)
    const onError = (err: unknown) => explain(err, signal)
    if (selected === 'knowledge') knowledge(reader, panel, onError, followLink, showLibrary)
    else if (selected === 'materials') materials(reader, panel, onError, current.projects)
    else ({tools, jobs, agents})[selected](reader, panel, onError)
    if (selected === 'jobs') actions.append(button('查看项目执行快照', () => openView('results')))
    return
  }
  const doc = new DocumentRead(reader, selected)
  const report = selected === 'reports' ? new Report(doc, err => explain(err, signal)) : undefined
  async function loadPage() {
    actions.replaceChildren()
    try {
      await doc.next()
      active(signal)
      const page = doc.pages.at(-1)!
      if (!doc.meta) {
        reset()
        cache.clear()
      }
      content.replaceChildren()
      const empty = page.items.length === 0 || doc.meta?.size_bytes === 0
      status.textContent = [coverageMessage[page.coverage],
        empty && ['ready','partial'].includes(page.coverage) ? '此版本的原文为空。' : ''].filter(Boolean).join(' ')
      if (doc.meta && !empty) {
        const meta = element('div', undefined, 'record-head')
        meta.append(element('span', selected === 'reports' ? '项目主报告' : '执行快照'),
          element('span', '源版本 ' + page.server_version + ' · 归属版本 ' + page.ownership_version))
        content.append(meta, report ? report.render() : results(doc))
      }
      if (page.next_cursor) actions.append(button('读取下一页', () => void loadPage()))
      if (selected === 'results') {
        actions.append(button('查看项目证据来源', () => openView('evidence')))
        actions.append(button('返回计算任务', () => openView('jobs')))
      }
    } catch (err) { explain(err, signal) }
  }
  if (selected === 'reports') {
    status.textContent = ''
    void browseDocuments(reader, content, err => explain(err, signal), () => void loadPage(), followLink).catch(err => explain(err, signal))
  } else void loadPage()
}
async function change(action: 'project' | 'logout', project?: string) {
  if (!current) return
  const hash = action === 'project' && view === 'materials' ? materialsHash : ''
  history.replaceState(null, '', location.pathname + location.search + hash)
  const previous = current
  clearSession()
  const signal = controller.signal
  try {
    await sessionAction(action, previous, signal, project)
    active(signal)
    if (action === 'logout') {
      status.textContent = '已退出会话。'
      actions.append(button('读取新会话', () => void connect()))
    } else await connect()
  } catch (err) { explain(err, signal) }
}
setupFontScale()
document.querySelector<HTMLAnchorElement>('.skip')!.onclick = event => {
  event.preventDefault()
  document.querySelector<HTMLElement>('#reading')!.focus()
}
window.addEventListener('hashchange', event => {
  if (!current) return
  const hash = location.hash
  const linked = linkedView(hash)
  if (linked === 'knowledge') openView(linked, true)
  else if (linked && view !== linked) openView(linked)
  else if (!hash && linkedView(new URL(event.oldURL).hash) && view !== 'reports') openView('reports')
})
projects.onchange = () => void change('project', projects.value)
logout.onclick = () => void change('logout')
for (const tab of navigation) tab.onclick = () => {
  const selected = tab.dataset.view as Screen
  const hash = location.hash
  const linked = linkedView(hash)
  if (selected === 'materials' && hash !== materialsHash)
    history.pushState(null, '', materialsHash)
  else if ((linked === 'materials' || linked === 'knowledge') && selected !== linked)
    history.pushState(null, '', location.pathname + location.search)
  openView(selected, selected === 'knowledge' && linked === 'knowledge')
}
content.addEventListener('click', event => {
  if (view !== 'knowledge' || !(event.target instanceof Element)) return
  const link = event.target.closest('a')
  if (link && link.hash.startsWith('#/doc/') && link.hash === location.hash &&
      !event.ctrlKey && !event.metaKey && !event.shiftKey && !event.altKey) {
    event.preventDefault()
    openView('reports')
  }
})
try { theme.value = localStorage.getItem('reading-theme') ?? 'light' } catch {}
if (!theme.value) theme.value = 'light'
document.documentElement.dataset.theme = theme.value
theme.onchange = () => {
  document.documentElement.dataset.theme = theme.value
  try { localStorage.setItem('reading-theme', theme.value) } catch {}
}
window.addEventListener('pagehide', clearSession)
window.addEventListener('pageshow', event => { if (event.persisted) void connect() })
document.addEventListener('visibilitychange', () => {
  if (document.hidden && current) clearSession()
  else if (!document.hidden && !current) void connect()
})
void connect()
