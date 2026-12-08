import { active, Reader, ReadError, requireData } from './api'
import { button, element } from './dom'

export type OnError = (err: unknown) => void
export function section(parent: HTMLElement, title: string) {
  const node = element('section')
  node.setAttribute('aria-label', title)
  node.append(element('h2', title))
  parent.append(node)
  return node
}

// A filter, detail selection or search supersedes only its own request.
export function readArea(reader: Reader, area: HTMLElement, onError: OnError) {
  let pending: AbortController | undefined
  reader.signal.addEventListener('abort', () => pending?.abort(), {once:true})
  function clear() {
    pending?.abort()
    area.replaceChildren()
    area.removeAttribute('aria-busy')
  }
  async function load(read: (child: Reader) => Promise<Node>, missing = '当前服务暂未提供此项读取。') {
    clear()
    if (reader.signal.aborted) return
    pending = new AbortController()
    const child = reader.withSignal(pending.signal)
    area.setAttribute('aria-busy', 'true')
    area.textContent = '正在读取…'
    try {
      const node = await read(child)
      active(child.signal)
      area.replaceChildren(node)
    } catch (err) {
      if (child.signal.aborted) return
      if (err instanceof ReadError && (err.status === 401 || err.code === 'BINDING_CHANGED')) return onError(err)
      let message = '暂时无法读取，请稍后重试。'
      if (err instanceof ReadError) {
        if (err.code === 'MEMORY_UNBOUND') message = '当前项目尚未绑定知识库。'
        else if (err.code === 'MEMORY_SEARCH_UNAVAILABLE') message = '当前项目暂未启用语义检索。'
        else if (err.status === 403) message = '当前项目无权读取此项。'
        else if (err.status === 404) message = missing
        else if (err.status === 409) message = '数据版本已变化，请重新打开此视图。'
        else if (err.status === 422) message = '返回的数据不完整，暂时无法展示。'
      }
      area.replaceChildren(element('p', message), button('重试', () => void load(read, missing)))
    } finally {
      if (!child.signal.aborted) area.removeAttribute('aria-busy')
    }
  }
  return {clear, load}
}

export interface ListPage<T> {items: T[]; next_cursor?: string | null}
export function pagedList<T>(reader: Reader, parent: HTMLElement, onError: OnError,
    read: (reader: Reader, cursor?: string) => Promise<ListPage<T>>,
    row: (item: T) => HTMLElement, empty: string) {
  const list = element('ul', undefined, 'catalog-list')
  const footer = element('div')
  footer.setAttribute('aria-live', 'polite')
  parent.append(list, footer)
  const area = readArea(reader, footer, onError)
  function load(cursor?: string) {
    void area.load(async child => {
      const page = await read(child, cursor)
      active(child.signal)
      requireData(Array.isArray(page.items) && (!page.next_cursor || typeof page.next_cursor === 'string' && page.next_cursor !== cursor))
      const rows = page.items.map(row)
      list.append(...rows)
      if (page.next_cursor) return button('读取下一页', () => load(page.next_cursor!))
      return document.createTextNode(list.childElementCount ? '' : empty)
    })
  }
  return () => { list.replaceChildren(); load() }
}
