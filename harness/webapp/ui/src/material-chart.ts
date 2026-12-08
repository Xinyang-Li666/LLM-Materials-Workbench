import { ReadError, requireData, type Coverage, type Reader } from './api'
import { button, element } from './dom'
import { readArea, type OnError } from './catalog'
import './material-chart.css'

type Mode = 'scatter' | 'trend' | 'histogram'
type Kind = 'experiment' | 'theory'
export type ObservationKind = Kind | 'unknown'
type Named = {id: string; label: string}
type Cover = {status: Coverage; reason: string | null}
export type MaterialDataset = {id: string; topic_id: string; version: string}
type Scope = {id: string; conditions: string; basis: string; scan_field: string | null}
type Axis = Named & {unit: string | null; basis: string | null; conditions: string | null; ordered?: boolean}
type PointRef = {source_id: string; version: string; sha256: string; locator: string; parser_version: string}
type Point = {id: string; topic_id: string; formula_row_id: string | null
  formula?: string; temperature_K?: number; citation?: string; x: number; y: number; segment: string; sources: PointRef[]}
type Bin = {lo: number; hi: number; count: number; fraction: number}
type Series = Named & {kind: Kind; basis: string | null; total: number; returned: number; points: Point[]; bins: Bin[]}
interface Chart {
  topic_id: string; dataset_id: string; version: string; scope: Scope; mode: Mode; x: string; y: string
  axis_x: Axis; axis_y: Axis; coverage: Cover; matched: number; valid: number
  excluded: {reason: string; count: number}[]; series: Series[]; sampled: boolean; method: string | null
}
interface Detail {
  id: string; topic_id: string; formula_row_id: string | null; record_id: string; kind: ObservationKind; review_state: string | null
  origin?: {physical_page: number; start: number; end: number; quote: string}
  fields: {field_id: string; raw: string | number | null; value: number | null; unit: string | null
    basis: string | null; qualifier: string | null}[]; sources: PointRef[]
}
type Filter = 'temperature' | 'method' | 'source'
export interface MaterialView {
  view_id: string; title: string; topic_id: string; dataset_id: string; dataset_version: string
  chart_type: 'scatter'; x_field: string; y_field: string; filters: Partial<Record<Filter, string>>
  revision: number
}
interface Views {items: MaterialView[]; selected_view_id: string | null; selected_invalid?: boolean}

interface Projections {
  'materials/views': Views
  'materials/chart': Chart
  'materials/point': Detail
}
function readMaterial<K extends keyof Projections>(reader: Reader, path: K, params?: Record<string, string>) {
  return reader.catalog<Projections[K]>(path as Parameters<Reader['catalog']>[0], params)
}

const modes = {scatter: '散点图', histogram: '直方图', trend: '趋势图'}
const kinds = {experiment: '实验', theory: '理论'}
const reasons: Record<string, string> = {
  unknown_unit: '单位未知', unknown_kind: '来源类型未知', non_finite: '非有限数值', range_value: '区间值',
  unknown_source: '来源类型未知', missing: '缺值', incompatible_unit: '单位不相容', incompatible_basis: '物性口径不相容',
  interval: '区间值', unsupported_shape: '不支持的数值形式'
}
const present = (value: unknown): value is string => typeof value === 'string' && value.trim().length > 0
const integer = (value: number) => Number.isSafeInteger(value) && value >= 0
const filterKeys = new Set<string>(['temperature','method','source'])

export function sourceParams(d: MaterialDataset) {
  return {topic_id: d.topic_id, dataset_id: d.id, version: d.version}
}

export async function savedMaterialViews(reader: Reader): Promise<Views> {
  let response: Views
  try {
    response = await readMaterial(reader, 'materials/views')
  } catch (err) {
    if (err instanceof ReadError && err.status === 404) return {items:[],selected_view_id:null}
    throw err
  }
  const {items, selected_view_id: selected} = response
  requireData(Array.isArray(items) && items.every(item => item && present(item.view_id) && present(item.title)) &&
    new Set(items.map(item => item.view_id)).size === items.length &&
    (selected === null || items.some(item => item.view_id === selected)) &&
    (response.selected_invalid === undefined || typeof response.selected_invalid === 'boolean') &&
    (!response.selected_invalid || selected === null))
  items.forEach(materialViewQuery)
  return response
}

export function materialViewDataset(view: MaterialView) {
  return {id:view.dataset_id,topic_id:view.topic_id,version:view.dataset_version}
}
export function materialViewQuery(view: MaterialView): Record<string,string> {
  requireData([view.view_id,view.title,view.topic_id,view.dataset_id,view.dataset_version,view.x_field,view.y_field]
    .every(present) && view.chart_type === 'scatter' && view.x_field !== view.y_field &&
    Number.isSafeInteger(view.revision) && view.revision > 0 &&
    view.filters && typeof view.filters === 'object' && !Array.isArray(view.filters))
  const params = sourceParams(materialViewDataset(view))
  for (const [key, value] of Object.entries(view.filters)) {
    requireData(filterKeys.has(key) && typeof value === 'string' && /^[a-f0-9]{64}$/.test(value))
    Object.assign(params, {['filter_' + key]:value})
  }
  return params
}

export async function materialChart(reader: Reader, view: MaterialView, onError: OnError,
    select?: (id: string | null) => void, kind?: Kind): Promise<Node> {
  const dataset = materialViewDataset(view)
  const params = {...materialViewQuery(view),view_mode:'browse',mode:view.chart_type,x:view.x_field,y:view.y_field}
  const chart = await readMaterial(reader, 'materials/chart', params)
  requireData(chart.topic_id === dataset.topic_id && chart.dataset_id === dataset.id &&
    chart.version === dataset.version && chart.mode === params.mode && chart.x === params.x &&
    chart.y === params.y && chart.scope.scan_field === null)

  if (chart.coverage.status === 'denied') throw new ReadError(403, 'ACCESS_DENIED')
  if (['unreadable','schema_mismatch','missing_fields','missing_headers'].includes(chart.coverage.reason ?? ''))
    throw new ReadError(503, 'MATERIALS_SOURCE_UNAVAILABLE')
  if (!chart.valid || chart.coverage.status === 'no_source' || chart.coverage.status === 'zero_match')
    return document.createDocumentFragment()
  requireData(chart.axis_x.id === chart.x && chart.axis_y.id === chart.y &&
    [chart.axis_x, chart.axis_y].every(a => [a.unit,a.basis,a.conditions].every(present)) &&
    chart.series.every(s => s.basis == null || s.basis === chart.axis_y.basis))

  const section = element('section', undefined, 'material-chart')
  section.setAttribute('aria-label', '材料观测图表')
  const series = chart.series.filter(s => !kind || s.kind === kind)
  if (!series.length) return element('p','当前来源没有成对的物性记录。')
  const filtered = {...chart, series,valid:series.reduce((n,s) => n+s.total,0)}
  const thermal = dataset.id === 'thermal-conductivity' && chart.x === 'thermal_conductivity' && chart.y === 'linear_expansion_avg'
  if (thermal) section.classList.add('thermal-figure')
  const chartNode = renderChart(reader, dataset, filtered, onError, true, select, thermal ? chart.series : undefined)
  const excluded = chart.excluded.map(r => (reasons[r.reason] ?? r.reason) + ' ' + r.count).join('，')
  if (thermal) {
    const caption = series.map(s => {
      const temperatures = new Set(s.points.map(point => point.temperature_K))
      const value = temperatures.values().next().value
      const single = s.points.length === s.total && temperatures.size === 1 && Number.isFinite(value)
      const condition = single ? ' · ' + (s.kind === 'theory' ? '目标温度 ' : '') + value + ' K' : ''
      return kinds[s.kind] + ' ' + s.total + ' 个观测' + condition
    })
    chartNode.append(element('small',caption.join('　/　')))
  } else if (excluded && !kind) chartNode.append(element('small', '排除观测：' + excluded))
  section.append(element('h2', view.title), chartNode)
  return section
}

function svg<K extends keyof SVGElementTagNameMap>(tag: K, attrs: Record<string, string | number>) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag)
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, String(value))
  return node
}
const axisName = (a: Axis) => [a.label, a.unit, a.conditions, a.basis].join(' · ')
export const formatMaterialValue = (v: number) => String(Number(v.toPrecision(5)))
function validSource(r: PointRef) {
  return present(r.source_id) && present(r.version) && /^[a-f0-9]{64}$/i.test(r.sha256) && present(r.locator) && present(r.parser_version)
}
export async function materialObservation(reader: Reader, dataset: MaterialDataset, id: string,
    kind: ObservationKind, point?: Point, thermalAxes = false) {
  const detail = await readMaterial(reader, 'materials/point', {...sourceParams(dataset),point_id:id})
  requireData(detail.topic_id === dataset.topic_id && detail.id === id && detail.kind === kind &&
    present(detail.record_id) && Array.isArray(detail.fields) && detail.sources.length && detail.sources.every(validSource))
  if (point) requireData(detail.formula_row_id === point.formula_row_id &&
    point.sources.every(ref => detail.sources.some(other => ref.source_id === other.source_id &&
      ref.version === other.version && ref.sha256 === other.sha256 &&
      ref.parser_version === other.parser_version && ref.locator === other.locator)))
  const card = element('article', undefined, 'tool-card')
  const thermal = thermalAxes && point?.formula
  const metadata = thermal ? element('details',undefined,'source') : card
  if (thermal) {
    card.append(element('h3',point.formula!),element('p',kinds[kind as Kind] ?? ''))
    metadata.append(element('summary','来源记录与计算口径'))
    card.append(element('p','热导率 ' + formatMaterialValue(point.x) + ' W/(m·K)'),
      element('p','平均线膨胀系数 ' + formatMaterialValue(point.y) + ' × 10⁻⁶ K⁻¹'))
    if (Number.isFinite(point.temperature_K)) card.append(element('p','热导率温度 ' + point.temperature_K + ' K'))
  } else card.append(element('h3','原始观测'))
  metadata.append(element('p', '记录 ID ' + detail.record_id))
  if (point?.citation?.startsWith('https://doi.org/')) {
    const paper = element('a','查看原始文献')
    paper.href = point.citation
    paper.target = '_blank'
    paper.rel = 'noopener noreferrer'
    card.append(paper)
  }
  for (const f of detail.fields) metadata.append(element('p', [f.field_id, f.raw ?? f.value ?? '缺值', f.unit, f.basis, f.qualifier].filter(v => v != null).join(' · ')))
  for (const r of detail.sources) metadata.append(element('p', r.source_id + ' · ' + r.version + ' · ' + r.locator),
    element('small', 'SHA-256 ' + r.sha256), element('small', '解析器版本 ' + r.parser_version))
  if (detail.review_state) metadata.append(element('small', detail.review_state))
  if (detail.origin) {
    const {physical_page, quote} = detail.origin
    const pdf = element('a', '打开 PDF 原文第 ' + physical_page + ' 页')
    pdf.href = reader.materialPdf({...sourceParams(dataset), point_id: id}, physical_page)
    pdf.target = '_blank'
    pdf.rel = 'noopener noreferrer'
    metadata.append(element('blockquote', quote), pdf)
  }
  if (thermal) card.append(metadata)
  return card
}
function validateSeries(c: Chart) {
  requireData(c.series.length && integer(c.valid) && c.series.reduce((n,s) => n + s.total, 0) === c.valid)
  for (const s of c.series) {
    requireData((s.kind === 'experiment' || s.kind === 'theory') && integer(s.total))
    if (c.mode === 'histogram') {
      const common = c.series[0].bins
      requireData(s.bins.length === common.length && s.returned === s.bins.length && !s.points.length &&
        s.bins.every((b,i) => Number.isFinite(b.lo) && Number.isFinite(b.hi) && b.lo <= b.hi && integer(b.count) &&
          Number.isFinite(b.fraction) && b.fraction >= 0 && b.fraction <= 1 && common[i].lo === b.lo && common[i].hi === b.hi) &&
        s.bins.reduce((n,b) => n + b.count, 0) === s.total)
    } else requireData(s.returned === s.points.length && s.points.every(p => p.topic_id === c.topic_id &&
      Number.isFinite(p.x) && Number.isFinite(p.y) && p.sources.length && p.sources.every(validSource)))
  }
}
function trendLines(layer: SVGElement, series: Series, chart: Chart, px: (v:number) => number, py: (v:number) => number) {
  if (!present(series.basis) || !present(chart.scope.conditions) || !chart.axis_x.ordered || chart.scope.scan_field !== chart.x) return
  const groups = new Map<string, Point[]>()
  for (const p of series.points) {
    if (!present(p.formula_row_id) || !present(p.segment)) continue
    const sources = [...new Set(p.sources.map(r => JSON.stringify([r.source_id,r.version,r.sha256,r.parser_version])))].sort()
    const key = JSON.stringify([p.formula_row_id,p.segment,sources])
    const group = groups.get(key) ?? []
    group.push(p)
    groups.set(key, group)
  }
  for (const group of groups.values()) {
    if (group.length < 2) continue
    const points = group.sort((a,b) => a.x - b.x).map(p => px(p.x) + ',' + py(p.y)).join(' ')
    layer.append(svg('polyline', {points, fill:'none', class:'trend ' + series.kind}))
  }
}
function renderChart(reader: Reader, d: MaterialDataset, c: Chart, onError: OnError, browse = false,
    select?: (id: string | null) => void, axisSeries = c.series) {
  validateSeries(c)
  const block = element('div', undefined, browse ? 'browse-results' : undefined)
  const fig = element('figure')
  fig.setAttribute('aria-label', modes[c.mode])
  const thermal = d.id === 'thermal-conductivity' && c.x === 'thermal_conductivity' && c.y === 'linear_expansion_avg'
  const histogram = c.mode === 'histogram'
  const count = c.y === 'count'
  const scatterAxisName = (axis: Axis) => {
    const label = axis.id === 'temperature_K' ? '温度' : axis.id === 'thermal_conductivity' ? '热导率' : axis.id === 'linear_expansion_avg' ? '平均线膨胀系数' : axis.label
    return `${label} (${axis.unit})`
  }
  const labelX = browse ? scatterAxisName(c.axis_x) : axisName(c.axis_x) + (c.scope.scan_field === c.x ? ' · 扫描量' : '')
  const labelY = browse ? scatterAxisName(c.axis_y) : axisName(c.axis_y) + (histogram ? ' · 各系列全部有效观测' : '')
  const detail = element('aside', undefined, 'material-detail')
  detail.setAttribute('aria-label', '观测来源')
  detail.hidden = true
  const detailBody = element('div')
  detailBody.setAttribute('aria-live', 'polite')
  let current: {row: HTMLTableRowElement; mark: SVGElement; trigger: HTMLElement | SVGElement} | undefined
  function clearSelection() {
    current?.row.removeAttribute('aria-current')
    current?.mark.setAttribute('aria-pressed', 'false')
    current = undefined
  }
  const close = button('关闭观测详情', () => {
    const trigger = current?.trigger
    clearSelection()
    select?.(null)
    selection.clear()
    detail.hidden = true
    trigger?.focus()
  })
  detail.addEventListener('keydown', event => {
    if (event.key === 'Escape') close.click()
  })
  detail.append(close, detailBody)
  const selection = readArea(reader, detailBody, onError)
  function inspect(p: Point, kind: Kind, row: HTMLTableRowElement, mark: SVGElement, trigger: HTMLElement | SVGElement) {
    clearSelection()
    current = {row, mark, trigger}
    select?.(p.id)
    row.setAttribute('aria-current', 'true')
    mark.setAttribute('aria-pressed', 'true')
    detail.hidden = false
    if (browse) close.focus({preventScroll:true})
    void selection.load(child => materialObservation(child, d, p.id, kind, p, thermal),
      '该版本的观测详情暂不可读。')
  }
  const table = element('table')
  table.setAttribute('aria-label', histogram ? '分箱数据' : '入图观测')
  const head = table.createTHead().insertRow()
  for (const label of ['系列',labelX,labelY,histogram ? '系列有效数' : '来源']) {
    const th = element('th', label)
    th.scope = 'col'
    head.append(th)
  }
  const rows = table.createTBody()
  const xs: number[] = [], ys: number[] = []
  for (const s of axisSeries) {
    for (const p of s.points) { xs.push(p.x); ys.push(p.y) }
    for (const b of s.bins) { xs.push(b.lo,b.hi); ys.push(0, count ? b.count : b.fraction) }
  }
  requireData(xs.length && ys.length)
  // Keep both source filters on the same axes, with readable intervals.
  function extent(values: number[]) {
    const lo = Math.min(...values), hi = Math.max(...values)
    if (!thermal || lo === hi) return [lo, hi]
    const rough = (hi - lo) / 4
    const scale = 10 ** Math.floor(Math.log10(rough))
    const step = ([1,2,2.5,5,10].find(n => n * scale >= rough) ?? 10) * scale
    return [Math.floor(lo / step) * step, Math.ceil(hi / step) * step, step]
  }
  const [xmin,xmax,xstep] = extent(xs), [ymin,ymax,ystep] = extent(ys)
  const px = (x: number) => xmin === xmax ? 350 : 68 + 570 * ((x - xmin) / (xmax - xmin))
  const py = (y: number) => ymin === ymax ? 132 : 238 - 208 * ((y - ymin) / (ymax - ymin))
  const graphic = svg('svg', {viewBox:'0 0 662 280', role:'group', 'aria-label':modes[c.mode]})
  function tick(x: number, y: number, value: number, anchor: string) {
    const label = svg('text', {x,y,'text-anchor':anchor})
    label.textContent = formatMaterialValue(value)
    graphic.append(label)
  }
  const xsteps = xstep ? Math.round((xmax-xmin)/xstep) : 4
  const ysteps = ystep ? Math.round((ymax-ymin)/ystep) : 4
  for (let i = 0; i <= Math.max(xsteps,ysteps); i++) {
    if (i <= ysteps && (i === 0 || ymax !== ymin)) {
      const y = ymin + (ymax - ymin) * i / ysteps
      graphic.append(svg('line', {x1:68, x2:638, y1:py(y), y2:py(y), class:'grid'}))
      tick(60, py(y) + 4, y, 'end')
    }
    if (i <= xsteps && (i === 0 || xmax !== xmin)) {
      const x = xmin + (xmax - xmin) * i / xsteps
      tick(px(x), 260, x, 'middle')
    }
  }
  if (thermal) {
    graphic.append(svg('path',{d:'M68 30 V238 H638',fill:'none',stroke:'currentColor','stroke-width':1}))
  }
  const lines = svg('g', {}), marks = svg('g', {})
  graphic.append(lines, marks)
  const legend = element('div', undefined, 'legend')
  for (const [index,s] of c.series.entries()) {
    const name = s.label === kinds[s.kind] ? s.label : kinds[s.kind] + ' · ' + s.label
    legend.append(element('span', (s.kind === 'experiment' ? (thermal ? '★ ' : '◇ ') : '● ') + name + '（' + s.total + '）', s.kind))
    if (c.mode === 'trend') trendLines(lines, s, c, px, py)
    for (const p of s.points) {
      const x = px(p.x), y = py(p.y)
      const mark = s.kind === 'experiment'
        ? svg('polygon', {points:thermal ? Array.from({length:10},(_,i) => { const a = Math.PI*i/5-Math.PI/2, r = i%2 ? 3.2 : 8; return [x+r*Math.cos(a), y+r*Math.sin(a)].join(',') }).join(' ') : [[x,y-6],[x+6,y],[x,y+6],[x-6,y]].map(v => v.join(',')).join(' ')})
        : svg('circle', {cx:x, cy:y, r:5})
      mark.setAttribute('class', 'point ' + s.kind)
      if (p.formula) { const title = svg('title',{}); title.textContent = p.formula; mark.append(title) }
      mark.setAttribute('role', 'button')
      mark.setAttribute('aria-label', name + ' ' + (p.formula || p.id) + '（' + p.x + '，' + p.y + '）')
      mark.setAttribute('tabindex', '0')
      mark.setAttribute('aria-pressed', 'false')
      const row = rows.insertRow()
      const show = () => inspect(p, s.kind, row, mark, mark)
      mark.onclick = show
      mark.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); show() } }
      marks.append(mark)
      for (const v of [name,p.x,p.y]) row.insertCell().textContent = browse && typeof v === 'number' ? formatMaterialValue(v) : String(v)
      const sourceButton = button(browse ? '查看来源' : '查看观测 ' + p.id, () => inspect(p, s.kind, row, mark, sourceButton))
      if (browse) sourceButton.title = p.id
      row.insertCell().append(sourceButton)
    }
    for (const [i,b] of s.bins.entries()) {
      const value = count ? b.count : b.fraction
      const left = xmin === xmax ? px(b.lo) - 50 : px(b.lo)
      const width = xmin === xmax ? 100 : px(b.hi) - left
      const slot = width / c.series.length
      marks.append(svg('rect', {class:'bin ' + s.kind, x:left + slot * (index + .08), y:py(value),
        width:slot * .84, height:py(0) - py(value)}))
      const row = rows.insertRow()
      for (const v of [name,'[' + b.lo + ', ' + b.hi + (i === s.bins.length-1 ? ']' : ')'),value,s.total]) row.insertCell().textContent = String(v)
    }
  }
  const viewport = element('div', undefined, 'plot-scroll')
  viewport.tabIndex = 0
  viewport.setAttribute('role','region')
  viewport.setAttribute('aria-label','图形，可横向滚动')
  viewport.append(graphic)
  if (thermal) fig.append(legend)
  fig.append(element('figcaption', 'Y 轴 · ' + labelY), viewport, element('p', 'X 轴 · ' + labelX))
  if (!thermal) fig.append(legend)
  const tableArea = element('details')
  const scroll = element('div', undefined, 'table-scroll')
  scroll.tabIndex = 0
  scroll.append(table)
  tableArea.append(element('summary', histogram ? '查看分箱数据' : '查看入图观测'), scroll)
  block.append(fig, tableArea, detail)
  if (c.sampled) block.append(element('small', '有效观测 ' + c.valid + '，入图 ' + c.series.reduce((n,s) => n + s.returned,0) + ' · ' + (c.method ?? '抽样')))
  return block
}
