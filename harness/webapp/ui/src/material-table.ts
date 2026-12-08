import { ReadError, active, requireData, type Reader } from './api'
import { readArea, type OnError } from './catalog'
import { button, element } from './dom'
import { formatMaterialValue, materialObservation, materialViewDataset, materialViewQuery, sourceParams, type MaterialDataset, type MaterialView, type ObservationKind } from './material-chart'

type Column = {id: string; label: string; unit: string | null}
type Row = {id: string; formula?: string | null; composition_text?: string | null; kind: ObservationKind; value_notes?: Record<string,string>; values: Record<string, number | null>}
type TablePage = {dataset: MaterialDataset | null; columns: Column[]; rows: Row[]; next_cursor: string | null
  available_kinds?: SourceKind[]; total_count?: number; formula_count?: number; composition_count?: number}
type SourceKind = 'experiment' | 'theory'
type OnCount = (count: number | null, formulaCount?: number, compositionCount?: number) => void
const kinds = {experiment:'实验',theory:'理论',unknown:'待核'}
const content = (s: unknown): s is string => typeof s === 'string' && !!s.trim()
const label = (col: Column) => col.unit ? col.label + ' (' + col.unit + ')' : col.label
const empty = () => document.createDocumentFragment()

function formulaCell(formula?: string | null, composition?: string | null) {
  const cell = element('th')
  cell.scope = 'row'
  cell.setAttribute('aria-label', composition ?? formula ?? '化学式未解析')
  const name = element('span', undefined, 'material-composition')
  cell.append(name)
  if (composition && composition !== formula) {
    cell.title = composition
    name.textContent = composition
    return cell
  }
  if (!formula) return cell
  cell.title = formula
  // Keep variable stoichiometry, fractions and charge notation as written.
  if (/[xyzδ/+=−–-]/u.test(formula)) {
    name.textContent = formula
    return cell
  }
  let start = 0
  for (const group of formula.matchAll(/([A-Z][a-z]?|[)\]}])(\d+(?:\.\d+)?)/g)) {
    const index = group.index!
    const part = element('span', group[1])
    part.style.display = 'inline-block'
    part.style.maxInlineSize = '100%'
    part.append(element('sub', group[2]))
    name.append(formula.slice(start, index), part)
    start = index + group[0].length
  }
  name.append(formula.slice(start))
  return cell
}

function sameDataset(a: MaterialDataset | null, b: MaterialDataset) {
  return a?.topic_id === b.topic_id && a.id === b.id && a.version === b.version
}

async function readTable(reader: Reader, params: Record<string,string>) {
  const page = await reader.catalog<TablePage>('materials/table' as Parameters<Reader['catalog']>[0], params)
  const {dataset,columns,rows,next_cursor:next,total_count:total,formula_count:formulas} = page
  requireData(page.available_kinds === undefined || Array.isArray(page.available_kinds) &&
    page.available_kinds.every(kind => kind === 'experiment' || kind === 'theory'))
  requireData(Array.isArray(columns) && Array.isArray(rows) &&
    (next === null || rows.length && content(next) && next !== params.cursor) &&
    (total === undefined || Number.isSafeInteger(total) && total >= rows.length) &&
    (formulas === undefined || Number.isSafeInteger(formulas) && formulas >= 0 && (total === undefined || formulas <= total)))
  requireData(page.composition_count === undefined || Number.isSafeInteger(page.composition_count) &&
    page.composition_count >= (formulas ?? 0) && (total === undefined || page.composition_count <= total))
  if (dataset === null) { requireData(!columns.length && !rows.length && next === null); return page }
  requireData([dataset.id,dataset.topic_id,dataset.version].every(content) &&
    columns.every(col => content(col.id) && content(col.label) && (col.unit === null || content(col.unit))) &&
    new Set(columns.map(col => col.id)).size === columns.length &&
    new Set(rows.map(row => row.id)).size === rows.length &&
    rows.every(row => content(row.id) && Object.hasOwn(kinds,row.kind) &&
      (row.formula == null || content(row.formula)) && (row.composition_text == null || content(row.composition_text)) && row.values &&
      columns.every(col => row.values[col.id] === null || Number.isFinite(row.values[col.id]))))
  return page
}

export function selectMaterialRow(container: HTMLElement, id: string | null) {
  for (const row of container.querySelectorAll<HTMLTableRowElement>('tr[data-observation-id]')) {
    if (row.dataset.observationId === id) row.setAttribute('aria-current','true')
    else row.removeAttribute('aria-current')
  }
}

export async function materialTable(reader: Reader, onError: OnError,
    selected: () => string | null, select: (id: string | null) => void, view?: MaterialView,
    onCount?: OnCount, dataset?: MaterialDataset,
    filters?: {host: HTMLElement; changed: (kind?: SourceKind) => void}): Promise<Node> {
  const expectedDataset = view ? materialViewDataset(view) : dataset
  const params = view ? materialViewQuery(view) : dataset ? sourceParams(dataset) : {}
  let first: TablePage
  try { first = await readTable(reader,params) }
  catch (err) {
    if (err instanceof ReadError && err.status === 404) return empty()
    throw err
  }
  active(reader.signal)
  if (first.dataset && expectedDataset) requireData(sameDataset(first.dataset,expectedDataset))
  onCount?.(first.total_count ?? null, first.formula_count, first.composition_count)
  if (!first.dataset || !first.rows.length) return empty()
  const bound = first.dataset
  const columns = first.columns
  const section = element('section', undefined, 'standard-material-table')
  section.setAttribute('aria-label','材料观测')
  const detail = element('aside')
  detail.setAttribute('aria-label','表格观测来源')
  const controls = element('div',undefined,'catalog-controls material-source-filters')
  controls.setAttribute('role','group')
  controls.setAttribute('aria-label','来源类型')
  let kind: SourceKind | undefined
  let sort: string | undefined
  let order: 'asc' | 'desc' = 'asc'
  const sourceButtons = new Map<SourceKind, HTMLButtonElement>()
  for (const option of first.available_kinds ?? []) {
    const choice = button(kinds[option], () => {
      kind = kind === option ? undefined : option
      for (const [key, control] of sourceButtons)
        control.setAttribute('aria-pressed', String(key === kind))
      filters?.changed(kind)
      reset()
    })
    choice.setAttribute('aria-pressed','false')
    sourceButtons.set(option,choice)
    controls.append(choice)
  }
  const table = element('table')
  table.setAttribute('aria-label','材料观测')
  const head = table.createTHead()
  const body = table.createTBody()
  const scroll = element('div',undefined,'table-scroll')
  scroll.tabIndex = 0
  scroll.setAttribute('role','region')
  scroll.setAttribute('aria-label','材料表，可横向滚动')
  scroll.append(table)
  const status = element('div')
  status.setAttribute('aria-live','polite')
  const sentinel = element('div',undefined,'material-table-sentinel')
  sentinel.setAttribute('aria-hidden','true')
  const filterHost = filters?.host ?? section
  filterHost.append(controls)
  section.append(scroll,status,sentinel,detail)
  const source = readArea(reader,detail,onError)
  const rows = [...first.rows]
  const ids = new Set(rows.map(row => row.id))
  const consumed = new Set<string>()
  let next = first.next_cursor
  let counts = {total:first.total_count, formulas:first.formula_count}
  let pending: AbortController | undefined
  let failed = false
  const observer = new IntersectionObserver(entries => {
    if (!pending && !failed && next !== null && entries.some(entry => entry.isIntersecting))
      void load(next)
  })
  reader.signal.addEventListener('abort', () => {
    observer.disconnect()
    pending?.abort()
  }, {once:true})

  function armObserver() {
    observer.disconnect()
    sentinel.hidden = next === null || !!pending || failed
    if (!sentinel.hidden && !reader.signal.aborted) observer.observe(sentinel)
  }

  function appendRows(items: Row[]) {
    const current = selected()
    for (const item of items) {
      const row = body.insertRow()
      row.dataset.observationId = item.id
      if (item.id === current) row.setAttribute('aria-current','true')
      row.append(formulaCell(item.formula, item.composition_text))
      row.insertCell().textContent = kinds[item.kind]
      for (const col of columns) {
        const cell = row.insertCell()
        cell.className = 'material-numeric'
        const value = item.values[col.id]
        cell.textContent = value === null ? '—' : formatMaterialValue(value)
        if (value !== null && item.value_notes?.[col.id]) cell.append(' · ' + item.value_notes[col.id])
      }
      row.insertCell().append(button('查看来源', () => {
        select(item.id)
        void source.load(async child => {
          const fragment = document.createDocumentFragment()
          const close = button('关闭表格来源', () => {
            source.clear()
            select(null)
          })
          fragment.append(close,await materialObservation(child,bound,item.id,item.kind))
          return fragment
        })
      }))
    }
  }

  const header = head.insertRow()
  function heading(title: string) {
    const th = element('th',title)
    th.scope = 'col'
    header.append(th)
    return th
  }
  heading(first.composition_count === undefined ? '化学式' : '化学式 / 成分')
  heading('来源类型')
  for (const col of columns) {
    const th = heading('')
    th.className = 'material-numeric'
    const choice = button(label(col), () => {
      order = sort === col.id && order === 'asc' ? 'desc' : 'asc'
      sort = col.id
      for (const cell of header.cells) cell.removeAttribute('aria-sort')
      th.setAttribute('aria-sort',order === 'asc' ? 'ascending' : 'descending')
      reset()
    })
    th.append(choice)
  }
  heading('出处')

  function clearRows() {
    rows.length = 0
    ids.clear()
    consumed.clear()
    next = null
    body.replaceChildren()
    source.clear()
  }

  async function load(cursor?: string) {
    if (reader.signal.aborted || pending || cursor !== undefined && cursor !== next) return
    const controller = new AbortController()
    pending = controller
    failed = false
    armObserver()
    table.setAttribute('aria-busy','true')
    status.textContent = cursor ? '正在加载更多…' : '正在读取…'
    const query = {...params,...(kind ? {kind} : {}),...(sort ? {sort,order} : {}),...(cursor ? {cursor} : {})}
    try {
      const fresh = await readTable(reader.withSignal(controller.signal),query)
      active(controller.signal)
      if (!sameDataset(fresh.dataset,bound)) throw new ReadError(409,'STALE_READ')
      requireData(fresh.columns.length === columns.length && fresh.columns.every((col,i) =>
        col.id === columns[i].id && col.label === columns[i].label && col.unit === columns[i].unit))
      if (cursor) {
        const inconsistent = (counts.total !== undefined && fresh.total_count !== undefined && counts.total !== fresh.total_count)
          || (counts.formulas !== undefined && fresh.formula_count !== undefined && counts.formulas !== fresh.formula_count)
        if (inconsistent) throw new ReadError(409,'STALE_READ')
      }
      requireData(fresh.rows.every(row => !ids.has(row.id)) &&
        (fresh.next_cursor === null || !consumed.has(fresh.next_cursor)))
      if (cursor) consumed.add(cursor)
      else {
        counts = {total:fresh.total_count,formulas:fresh.formula_count}
        onCount?.(counts.total ?? null, counts.formulas, fresh.composition_count)
      }
      rows.push(...fresh.rows)
      for (const row of fresh.rows) ids.add(row.id)
      next = fresh.next_cursor
      appendRows(fresh.rows)
      status.replaceChildren()
    } catch (err) {
      if (controller.signal.aborted) return
      failed = true
      if (err instanceof ReadError && (err.status === 401 || err.code === 'BINDING_CHANGED')) {
        clearRows()
        onCount?.(null)
        onError(err)
        return
      }
      const needsReset = err instanceof ReadError && [403,404,409].includes(err.status)
      if (needsReset) {
        clearRows()
        onCount?.(null)
      }
      const message = err instanceof ReadError && err.status === 409 ? '材料数据版本已变化。'
        : err instanceof ReadError && err.status === 403 ? '当前项目无权读取此项。'
        : '材料表暂时无法读取。'
      status.replaceChildren(element('p',message),button('重试',() => {
        if (needsReset) reset()
        else void load(cursor)
      }))
    } finally {
      if (pending === controller) {
        pending = undefined
        table.removeAttribute('aria-busy')
        armObserver()
      }
    }
  }

  function reset() {
    observer.disconnect()
    pending?.abort()
    pending = undefined
    clearRows()
    select(null)
    onCount?.(null)
    void load()
  }
  appendRows(rows)
  armObserver()
  return section
}
