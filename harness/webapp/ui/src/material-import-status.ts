import { ReadError, type Reader } from './api'
import { type OnError } from './catalog'
import { element } from './dom'

const phases = {scan:'清点文献',sample:'等待确认样表',extract:'提取中',published:'已入库',failed:'提取中断'}
type Job = {dataset_name:string; phase:keyof typeof phases; pdf_count:number; processed_count:number;
  record_count:number; needs_review_count:number; sample:Record<string,string>[]}

function jobStatus(job: Job) {
  const item = element('details')
  item.append(element('summary',job.dataset_name + ' · ' + phases[job.phase] + ' · ' +
    job.processed_count + '/' + job.pdf_count + ' 篇 · ' + job.record_count + ' 条记录' +
    (job.needs_review_count ? ' · ' + job.needs_review_count + ' 条待核对' : '')))
  if (job.sample.length) {
    const table = element('table')
    table.setAttribute('aria-label','提取样表')
    const header = table.createTHead().insertRow()
    for (const title of ['成分','物性','数值','单位','来源']) header.append(element('th',title))
    const body = table.createTBody()
    for (const sample of job.sample) {
      const row = body.insertRow()
      for (const key of ['composition','property','value','unit','source'])
        row.insertCell().textContent = sample[key] || '—'
    }
    const scroll = element('div',undefined,'table-scroll')
    scroll.append(table)
    item.append(scroll)
  }
  return item
}

export function monitorImports(reader: Reader, area: HTMLElement, onError: OnError, onPublished: () => void) {
  let previous: string | undefined
  let publications: string | undefined
  let timer: number | undefined
  const poll = async () => {
    try {
      const {items} = await reader.catalog<{items:Job[]}>('material-imports')
      if (reader.signal.aborted) return
      const state = JSON.stringify(items)
      if (state !== previous) {
        const expanded = Array.from(area.querySelectorAll('details'), node => node.open)
        area.replaceChildren(...items.map((job,i) => {
          const node = jobStatus(job)
          node.open = expanded[i] ?? (job.phase === 'sample')
          return node
        }))
        previous = state
        const published = JSON.stringify(items.filter(job => job.phase === 'published'))
        if (publications !== undefined && publications !== published) onPublished()
        publications = published
      }
    } catch (err) {
      if (reader.signal.aborted) return
      if (err instanceof ReadError && (err.status === 401 || err.code === 'BINDING_CHANGED')) { onError(err); return }
      if (err instanceof ReadError && [404,403].includes(err.status)) return
      area.textContent = '建库进度暂不可读，稍后自动重试。'
      previous = undefined
    }
    if (!reader.signal.aborted) timer = window.setTimeout(poll, 5000)
  }
  reader.signal.addEventListener('abort', () => clearTimeout(timer), {once:true})
  void poll()
}
