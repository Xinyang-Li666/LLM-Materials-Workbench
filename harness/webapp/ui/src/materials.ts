import { materialChart, materialViewDataset, savedMaterialViews, type MaterialDataset, type MaterialView } from './material-chart'
import { monitorImports } from './material-import-status'
import { materialTable, selectMaterialRow } from './material-table'
import { active, ReadError, requireData, type Reader, type Session } from './api'
import { readArea, type OnError } from './catalog'
import { element } from './dom'


type Source = MaterialDataset & {label: string; topic: string; preferred?: boolean}
const sourceKey = (source: MaterialDataset) => JSON.stringify([source.topic_id, source.id, source.version])

async function readSources(reader: Reader): Promise<Source[]> {
  try {
    const {items} = await reader.catalog<{items: Source[]}>('materials/table-sources' as Parameters<Reader['catalog']>[0])
    requireData(Array.isArray(items) && items.every(item => item &&
      [item.id,item.topic_id,item.version,item.label,item.topic].every(value => typeof value === 'string' && value.trim())) &&
      new Set(items.map(sourceKey)).size === items.length)
    return items
  } catch (err) {
    if (err instanceof ReadError && err.status === 404) return []
    throw err
  }
}

function mountMaterialsWorkspace(reader: Reader, panel: HTMLElement, onError: OnError,
    dataset?: MaterialDataset) {
  const sources = element('div', undefined, 'materials-region')
  const count = element('p')
  count.setAttribute('aria-live','polite')
  count.classList.add('material-record-count')
  count.hidden = true
  const controls = element('div', undefined, 'materials-region')
  const sourceFilters = element('div')
  const chart = element('div', undefined, 'materials-region')
  const table = element('div', undefined, 'materials-region')
  chart.dataset.materialsRegion = 'chart'
  table.dataset.materialsRegion = 'table'
  panel.append(sources, count, controls, sourceFilters, chart, table)
  const chartArea = readArea(reader, chart, onError)
  const tableArea = readArea(reader, table, onError)
  let observation: string | null = null
  function select(id: string | null) {
    observation = id
    selectMaterialRow(table, id)
  }
  function show(view?: MaterialView, dataset?: MaterialDataset) {
    observation = null
    count.hidden = true
    count.textContent = ''
    sourceFilters.replaceChildren()
    function draw(kind?: 'experiment' | 'theory') {
      if (view) void chartArea.load(child => materialChart(child, view, onError, select, kind),
        '已保存的图表来源暂不可读。')
      else chartArea.clear()
    }
    draw()
    void tableArea.load(child => materialTable(child, onError, () => observation, select, view, (total, formulas, compositions) => {
      if (child.signal.aborted) return
      count.hidden = total === null
      const coverage = compositions !== undefined ? ` · ${compositions} 条有成分记录` :
        formulas !== undefined ? ` · ${formulas} 条有化学式` : ''
      count.textContent = total === null ? '' : `${total} 条材料记录${coverage}`
    }, dataset, {host:sourceFilters, changed:draw}), '材料表来源暂不可读。')
  }
  void readArea(reader, sources, onError).load(async child => {
    const views = await savedMaterialViews(child)
    active(child.signal)
    const selected = views.items.find(item => item.view_id === views.selected_view_id)
    const layout = document.createDocumentFragment()
    function choose(dataset?: MaterialDataset, initial = false) {
      controls.replaceChildren()
      const matching = dataset ? views.items.filter(item => sourceKey(materialViewDataset(item)) === sourceKey(dataset)) : views.items
      const initialView = matching.find(view => view === selected) ?? (dataset ? matching.at(-1) : undefined)
      if (initial && views.selected_invalid) controls.append(element('p', '已保存的图表配置已失效，请重新确认。'))
      if (matching.length > 1 || (!initialView && matching.length > 0)) {
        const label = element('label', '已保存图表')
        const choices = element('select')
        if (!initialView) choices.append(new Option('请选择已保存图表','',true,true))
        for (const item of matching) choices.add(new Option(item.title,item.view_id))
        choices.value = initialView?.view_id ?? ''
        choices.onchange = () => show(matching.find(item => item.view_id === choices.value), dataset)
        label.append(choices)
        controls.append(label)
      }
      show(initialView, dataset)
    }
    choose(dataset, true)
    return layout
  })
}

export function materials(reader: Reader, panel: HTMLElement, onError: OnError, projects: Session['projects']) {
  const catalog = element('div')
  const detail = element('div')
  const intake = element('button','＋ 新增数据库')
  intake.type = 'button'
  const feedback = element('span')
  feedback.setAttribute('aria-live','polite')
  const toolbar = element('div',undefined,'catalog-controls')
  toolbar.append(catalog,intake,feedback)
  const progress = element('div')
  panel.append(toolbar, progress, detail)
  intake.onclick = async () => {
    intake.disabled = true
    feedback.textContent = '正在联系主对话…'
    try {
      await reader.requestMaterialIntake()
      feedback.textContent = '已发送至当前项目主对话，请在那里提供 PDF 文件夹路径。'
    } catch (err) {
      if (reader.signal.aborted) return
      intake.disabled = false
      feedback.textContent = err instanceof ReadError && err.status === 409
        ? '当前项目还未绑定主对话。请在该项目的主对话中发起建库。'
        : '未收到投递回执，请先查看主对话。'
    }
  }
  const preference = 'material-dataset:' + reader.binding.project_id
  let selection: AbortController | undefined
  reader.signal.addEventListener('abort', () => selection?.abort(), {once:true})
  function display(project: string, source?: Source) {
    selection?.abort()
    selection = new AbortController()
    detail.replaceChildren()
    mountMaterialsWorkspace(reader.forMaterialSource(project).withSignal(selection.signal), detail, onError, source)
  }
  const catalogArea = readArea(reader, catalog, onError)
  const refresh = () => catalogArea.load(async child => {
    const results: {project:string; name:string; source:Source; key:string}[][] = []
    // One session permits four in-flight reads. Leave room for import polling
    // and an earlier table request that has been cancelled in the browser.
    for (let offset = 0; offset < projects.length; offset += 2) {
      active(child.signal)
      results.push(...await Promise.all(projects.slice(offset, offset + 2).map(async item => {
        const project = typeof item === 'string' ? item : item.project_id
        const name = typeof item === 'string' ? item : item.name ?? project
        try {
          return (await readSources(child.forMaterialSource(project))).map(source =>
            ({project, name, source, key:JSON.stringify([project, sourceKey(source)])}))
        } catch (err) {
          if (err instanceof ReadError && err.status === 403) return []
          throw err
        }
      })))
    }
    const entries = results.flat()
    active(child.signal)
    if (!entries.length) {
      display(reader.binding.project_id)
      return document.createDocumentFragment()
    }
    const label = element('label', '材料数据集')
    const picker = element('select')
    picker.setAttribute('aria-label', '材料数据集')
    for (const {name, source, key} of entries) {
      const same = entries.filter(entry => entry.source.label === source.label)
      const title = same.length === 1 ? source.label : [source.label, name, source.topic, source.version].join(' · ')
      picker.add(new Option(title, key))
    }
    const selected = entries.find(item => item.key === sessionStorage.getItem(preference)) ??
      entries.find(item => item.project === sessionStorage.getItem('material-source:' + reader.binding.project_id)) ??
      entries.find(item => item.project === reader.binding.project_id) ?? entries[0]
    picker.value = selected.key
    display(selected.project, selected.source)
    picker.onchange = () => {
      const chosen = entries[picker.selectedIndex]
      sessionStorage.setItem(preference, chosen.key)
      display(chosen.project, chosen.source)
    }
    label.append(picker)
    return label
  })
  void refresh()
  monitorImports(reader, progress, onError, () => void refresh())
}
