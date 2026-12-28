import { calculationCards } from './calculation-cards'
import { Reader, requireData } from './api'
import { readArea, section, type OnError } from './catalog'
import { button, element } from './dom'
import { actionLink, type LinkAction } from './report-links'

type Field = string | number | null
interface Observation {property: string; sample?: Field; value?: Field; unit?: string; temperature_as_reported?: Field}
interface Article {title?: string; doi?: string; pdf?: string; observations: Observation[]}
interface Literature {
  snapshot: {source_file: string; sha256: string; version?: Field}
  articles: Article[]
  by_property: Record<string,number>
  observations_total: number
}
function display(value: unknown) {
  if (typeof value === 'string' && value.trim()) return value
  if (typeof value === 'number' && Number.isFinite(value)) return String(value)
  return '未提供'
}
export function dataTable(title: string, headings: string[], rows: unknown[][]) {
  const table = element('table')
  table.setAttribute('aria-label', title)
  const head = table.createTHead().insertRow()
  for (const heading of headings) {
    const th = element('th', heading)
    th.scope = 'col'
    head.append(th)
  }
  const body = table.createTBody()
  for (const fields of rows) {
    const row = body.insertRow()
    for (const value of fields) row.insertCell().textContent = display(value)
  }
  const scroll = element('div', undefined, 'table-scroll')
  scroll.tabIndex = 0
  scroll.setAttribute('role', 'region')
  scroll.setAttribute('aria-label', title + '，可横向滚动')
  scroll.append(table)
  return scroll
}
export function literature(reader: Reader, panel: HTMLElement, onError: OnError, follow: (target: LinkAction) => void) {
  const controls = element('div', undefined, 'catalog-controls')
  const filter = element('select')
  const label = element('label', '物性筛选')
  filter.add(new Option('全部物性', ''))
  filter.disabled = true
  label.append(filter)
  controls.append(label)
  const result = element('div')
  panel.append(controls, result)
  const area = readArea(reader, result, onError)
  function load() {
    const property = filter.value
    void area.load(async child => {
      const data = await child.catalog<Literature>('literature', property ? {property} : undefined)
      requireData(Array.isArray(data.articles) && data.by_property && data.snapshot?.sha256)
      const content = document.createDocumentFragment()
      const {version, sha256, source_file} = data.snapshot
      const revision = String(version ?? sha256.slice(0, 8)).replace(/^v/i, '')
      const badge = element('span', '项目文献筛选 v' + revision, 'badge')
      badge.title = source_file + ' · SHA-256 ' + sha256
      content.append(badge, element('p', data.articles.length + ' 篇文献 · ' + data.observations_total + ' 条观测'))
      for (const article of data.articles) {
        requireData(Array.isArray(article.observations))
        const card = element('article', undefined, 'source-entry')
        card.append(element('h2', article.title || '题名未提供'))
        if (article.doi) {
          const doi = article.doi.trim().replace(/^https?:\/\/(?:dx\.)?doi\.org\//i, '')
          if (/^10\.\d{4,9}\/[^\s\\\u0000-\u001f]+$/i.test(doi)) {
            const url = 'https://doi.org/' + doi.split('/').map(encodeURIComponent).join('/')
            const link = actionLink(() => follow({kind:'external', url}))
            link.textContent = doi
            card.append(link)
          } else card.append(element('span', article.doi))
        }
        card.append(element('small', '来源：' + (article.pdf || source_file)))
        if (article.observations.length) {
          card.append(dataTable('文献观测', ['物性','样品','数值','单位','温度'],
            article.observations.map(o => [o.property, o.sample, o.value, o.unit, o.temperature_as_reported])))
        } else card.append(element('p', '此篇文献暂无观测。'))
        content.append(card)
      }
      if (!data.articles.length) content.append(element('p', '没有匹配的文献。'))
      if (!property) {
        filter.replaceChildren(new Option('全部物性', ''))
        for (const name of Object.keys(data.by_property)) filter.add(new Option(name, name))
        filter.disabled = filter.length < 2
      }
      return content
    })
  }
  filter.onchange = load
  load()
}

interface ToolCover {
  status: 'ready' | 'no_source' | 'zero_match' | 'partial' | 'denied'
  reason?: string | null
}
interface Deposit {
  id: string
  name: string
  status: string
  version: string
  adoption_ref?: string | null
  applicability: string
  source?: {source_id: string; locator: string; version: string; sha256: string}
  mcp_ref?: string | null
}
interface Skill {name: string; description: string; source: string}
interface Server {name: string; transport: string; status: string}
interface CatalogServer {name: string; registration?: Server; projectQuery?: boolean}
interface ToolCatalog {
  deposits?: Deposit[]
  mcp: Server[]
  first_party?: {id: string; status: string}[]
  local_tools?: {id: string; name: string; description: string; status: string; entry: string; scope: string}[]
  skills: Skill[]
  deposit_coverage?: ToolCover
  section_coverage?: {deposits: ToolCover; mcp: ToolCover; skills: ToolCover; first_party?: ToolCover; local_tools?: ToolCover}
}
function toolText(value: unknown): value is string {
  return typeof value === 'string' && value.trim().length > 0
}
// The self-developed catalog is global. An exact MCP name can add live registration status.
const firstPartyServers = new Map([
  ['scicrucible', {name:'SciCrucible', purpose:'查阅材料文献、Wiki 和物性证据'}],
  ['llm-matgen', {name:'LLM-MatGen', purpose:'生成、转换材料结构并处理轨迹'}],
  ['forge-extract', {name:'Forge Extract', purpose:'从文献中提取带出处的材料数据，用于构建材料数据库',
    usage:'SciCrucible 子工具。通过科研对话按需调用，按项目数据提取流程执行。'}]
])
const mcpPurposes = new Map([
  ['node_repl', '运行 JavaScript 并处理本地数据'],
  ['openaiDeveloperDocs', '查阅 OpenAI 官方开发文档']
])
// Canonical skill directory IDs from SciCrucible's project registry.
const sciCrucibleSkills = new Map([
  ['forge-db', '规划、复核并交付材料数据库'],
  ['forge-download', '按 DOI 获取论文正文和补充材料'],
  ['forge-extract', '从论文提取可追溯的材料数据'],
  ['forge-discovery', '发现材料科研的知识来源'],
  ['forge-health', '检查科研知识库的内容和结构'],
  ['forge-ingest', '将论文整理为知识库笔记'],
  ['forge-search', '检索材料知识库并回查来源'],
  ['forge-think', '围绕材料科学问题讨论已有证据'],
  ['forge-todo', '管理科研待办事项'],
  ['forge-weekly', '筛选并整理近期科研文献'],
  ['forge-writing', '依据文献撰写论文'],
])
function skillId(record: Skill) {
  return /^skills\/([^/]+)\/SKILL\.md$/.exec(record?.source ?? '')?.[1] ?? ''
}
const skillPurposes = new Map([
  ['dft-structure-viewer', '本地增强 · 查看 VASP、CP2K、LAMMPS、CIF 和 DeePMD 结构，支持双帧对照与局部测距'],
  ['文献提取', '从文献提取结构观测'],
  ['brainstorming', '梳理需求并讨论设计方案'],
  ['defuddle', '提取网页的正文内容'],
  ['dispatching-parallel-agents', '分派可并行执行的任务'],
  ['executing-plans', '按实施计划推进和验证任务'],
  ['find-skills', '查找适合当前任务的技能'],
  ['finishing-a-development-branch', '验证并收尾开发分支'],
  ['json-canvas', '创建或编辑 Obsidian 白板'],
  ['markitdown', '把文档转换为 Markdown'],
  ['nature-academic-search', '检索学术文献并核对 DOI'],
  ['nature-citation', '整理科研文献引用'],
  ['nature-data', '撰写论文的数据可用性声明'],
  ['nature-figure', '制作论文插图与科研图表'],
  ['nature-paper2ppt', '把论文整理成中文组会幻灯片'],
  ['nature-polishing', '润色学术英文'],
  ['nature-reader', '精读论文并整理研究笔记'],
  ['nature-response', '逐条起草审稿回复'],
  ['nature-writing', '撰写和修改英文论文'],
  ['obsidian-bases', '配置 Obsidian 数据视图'],
  ['obsidian-cli', '用命令行管理 Obsidian'],
  ['obsidian-markdown', '编辑 Obsidian 笔记'],
  ['receiving-code-review', '处理并落实代码审查意见'],
  ['requesting-code-review', '组织代码变更审查'],
  ['skill-creator', '创建和改进技能'],
  ['subagent-driven-development', '把实施任务分派给子 Agent'],
  ['systematic-debugging', '定位故障原因并验证修复'],
  ['test-driven-development', '先复现问题，再实现并验证修复'],
  ['using-git-worktrees', '用 Git 工作树隔离开发任务'],
  ['using-superpowers', '查阅开发流程和技能使用方式'],
  ['verification-before-completion', '在交付前核对测试和结果'],
  ['vision', '分析截图和图像内容'],
  ['writing-plans', '编写分步实施计划'],
  ['writing-skills', '编写和校验技能说明']
])
function orderedServers(rows: Server[], projectTools: ToolCatalog['first_party']) {
  const byName = new Map<string, CatalogServer>()
  for (const row of rows) {
    if (!toolText(row?.name)) continue
    const previous = byName.get(row.name)?.registration
    const registration = previous ? {
      name: row.name,
      status: previous.status === row.status ? row.status : '',
      transport: previous.transport === row.transport ? row.transport : ''
    } : row
    byName.set(row.name, {name:row.name, registration})
  }
  for (const row of projectTools ?? []) {
    if (row?.status === 'registered' && firstPartyServers.has(row.id)) {
      byName.set(row.id, {...byName.get(row.id), name:row.id, projectQuery:true})
    }
  }
  const first = [...firstPartyServers.keys()].map(name => {
    const record = byName.get(name)
    byName.delete(name)
    return record ?? {name}
  })
  return [...first, ...byName.values()]
}

function toolCard(name: string, description?: string, status?: string) {
  const card = element('article', undefined, 'tool-card')
  const head = element('div', undefined, 'card-head')
  head.append(element('h3', name))
  if (description) head.append(element('span', description, 'tool-purpose'))
  if (status) head.append(element('span', status, 'badge'))
  card.append(head)
  return card
}

function toolDetails(label: string, ...lines: string[]) {
  const details = element('details')
  details.append(element('summary', label))
  for (const line of lines) details.append(element('p', line))
  return details
}

function toolGroup(parent: HTMLElement, title: string) {
  const group = element('div', undefined, 'tool-group')
  group.setAttribute('role', 'region')
  group.setAttribute('aria-label', title)
  parent.append(group)
  return group
}

function toolSection<T>(parent: HTMLElement, title: string, rows: T[] | undefined,
    cover: ToolCover | undefined, render: (row: T) => HTMLElement | null, retry: () => void) {
  if (cover?.status === 'denied') {
    toolGroup(parent, title).append(element('p', '无读取权限。'))
    return
  }
  if (cover?.status === 'no_source' || cover?.status === 'zero_match') return
  if (cover && cover.status !== 'ready' && cover.status !== 'partial') rows = undefined

  const grid = element('div', undefined, 'tool-cards')
  if (Array.isArray(rows)) {
    for (const row of rows) {
      const card = render(row)
      if (card) grid.append(card)
    }
  }
  const failed = cover?.reason === 'unreadable' || cover?.reason === 'timeout' || !Array.isArray(rows)
  if (!grid.childElementCount && !failed && cover?.status !== 'partial') return
  const group = toolGroup(parent, title)
  if (grid.childElementCount) group.append(grid)
  if (failed) group.append(element('p', '读取失败，完整数量待核。'), button('重试', retry))
  else if (cover?.status === 'partial') group.append(element('p', '仅读到部分记录，完整数量待核。'))
}

export function tools(reader: Reader, panel: HTMLElement, onError: OnError) {
  const body = element('div')
  panel.append(body)
  const area = readArea(reader, body, onError)
  function refresh() {
    void area.load(async child => {
      const data = await child.catalog<ToolCatalog>('tools')
      const content = element('div')
      const covers = data.section_coverage
      const ownTools = element('div')
      const externalTools = element('div')
      const localTools = element('div')
      if (data.local_tools !== undefined || covers?.local_tools) {
        toolSection(localTools, '本机工具', data.local_tools, covers?.local_tools, row => {
          if (!toolText(row?.name) || !toolText(row.description)) return null
          const tem = row.id === 'measure-tem'
          const summary = tem ? '测量 TEM 板条投影的长度、表观宽度和近邻距离，生成轮廓复核图。'
            : row.description.split(/(?<=。)/u)[0]
          const status = tem && row.status?.includes('开发候选') ? '仅供开发候选 · 不用于定相或反演厚度' : row.status
          const card = toolCard(row.name, summary, status)
          card.append(toolDetails('调用说明', '通过科研对话调用', row.description,
            ...(status !== row.status ? [row.status] : []), '本机入口：' + display(row.entry), display(row.scope)))
          return card
        }, refresh)
      }
      const registeredLinks: {card: HTMLElement; name: string; mcp: string}[] = []
      const servers = new Map<string, HTMLElement>()
      let depositRows = data.deposits
      let depositCover = covers?.deposits ?? data.deposit_coverage
      if (!depositCover && depositRows === undefined) depositCover = {status:'no_source'}
      // Conflicting projections are unreadable. Honor a denial in either projection.
      if (covers?.deposits && data.deposit_coverage &&
          (covers.deposits.status !== data.deposit_coverage.status || covers.deposits.reason !== data.deposit_coverage.reason)) {
        depositRows = undefined
        depositCover = [covers.deposits, data.deposit_coverage].some(c => c.status === 'denied')
          ? {status:'denied'} : {status:'partial', reason:'unreadable'}
      }
      const mcpReadable = !covers?.mcp || ['ready', 'partial'].includes(covers.mcp.status)
      const projectTools = (!covers?.first_party || covers.first_party.status === 'ready') &&
        Array.isArray(data.first_party) ? data.first_party : []
      const mcpRows = orderedServers(mcpReadable && Array.isArray(data.mcp) ? data.mcp : [], projectTools)
      // The scoped project registration and local MCP config have independent read states.
      const renderServer = (record: CatalogServer) => {
        const {name, registration, projectQuery} = record
        const builtIn = firstPartyServers.get(name)
        const status = registration?.status
        const label = status === 'configured' ? '已配置' : status === 'disabled' ? '已禁用' : '状态未知'
        const badge = projectQuery ? '项目查询已登记' :
          registration ? (status === 'configured' ? undefined : label) :
          builtIn?.usage ? '按需调用' : '接入未核验'
        const card = toolCard(builtIn?.name ?? name, builtIn?.purpose ?? mcpPurposes.get(name), badge)
        const lines: string[] = []
        if (registration) lines.push('MCP 状态：' + label, '传输方式：' + display(registration.transport))
        if (builtIn) lines.push('登记名称：' + name)
        if (builtIn?.usage) lines.push(builtIn.usage)
        card.append(toolDetails('登记详情', ...lines))
        if (registration) servers.set(name, card)
        return card
      }
      toolSection(ownTools, '自研 MCP', mcpRows.filter(row => firstPartyServers.has(row.name)),
        undefined, renderServer, refresh)
      ownTools.append(...localTools.children)
      toolSection(externalTools, 'MCP 服务', mcpRows.filter(row => !firstPartyServers.has(row.name)),
        mcpReadable ? covers?.mcp : undefined, renderServer, refresh)
      const mcpFailed = covers?.mcp?.status === 'denied' || mcpReadable && !Array.isArray(data.mcp)
      const projectFailed = covers?.first_party?.status === 'partial'
      if (mcpFailed) {
        const group = externalTools.firstElementChild ?? toolGroup(externalTools, 'MCP 服务')
        if (covers?.mcp?.status === 'denied') group.append(element('p', '无读取权限。'))
        else if (!group.querySelector('button')) {
          group.append(element('p', '读取失败，完整数量待核。'), button('重试', refresh))
        }
      }
      if (projectFailed) {
        const group = ownTools.querySelector('[aria-label="自研 MCP"]') ?? toolGroup(ownTools, '自研 MCP')
        group.append(element('p', '项目工具登记读取失败。'), button('重试', refresh))
      }
      toolSection(ownTools, '沉淀', depositRows, depositCover, record => {
        if (record?.status !== 'adopted' || !toolText(record.id) || !toolText(record.name) ||
            !toolText(record.applicability)) return null
        const evidenced = toolText(record.version) && toolText(record.adoption_ref)
        const card = toolCard(record.name, record.applicability, evidenced ? undefined : '缺采纳凭据')
        const ref = record.source
        const source = ref && [ref.source_id, ref.version, ref.locator].filter(toolText).join(' · ')
        card.append(toolDetails(evidenced ? '采纳凭据' : '登记详情',
          (evidenced ? '已采纳版本：' : '登记版本：') + display(record.version),
          '采纳回执：' + display(record.adoption_ref), '出处：' + display(source)))
        if (evidenced && toolText(record.mcp_ref)) registeredLinks.push({card, name:record.name, mcp:record.mcp_ref})
        return card
      }, refresh)
      const renderSkill = (record: Skill) => {
        if (!toolText(record?.name)) return null
        const id = skillId(record)
        const ownedPurpose = sciCrucibleSkills.get(id)
        const purpose = ownedPurpose ?? skillPurposes.get(id) ?? skillPurposes.get(record.name)
        const card = toolCard(record.name, purpose, ownedPurpose ? 'SciCrucible' : undefined)
        const lines: string[] = []
        if (toolText(record.description)) lines.push(record.description)
        if (toolText(record.source)) lines.push('出处：' + record.source)
        if (lines.length) card.append(toolDetails('登记详情', ...lines))
        return card
      }
      if (Array.isArray(data.skills) &&
          (!covers?.skills || ['ready', 'partial'].includes(covers.skills.status))) {
        // Forge Extract already has a standalone card in the self-developed catalog.
        const ownedSkills = data.skills.filter(record => {
          const id = skillId(record)
          return sciCrucibleSkills.has(id) && id !== 'forge-extract'
        })
        toolSection(ownTools, 'SciCrucible 技能', ownedSkills, undefined, renderSkill, refresh)
      }
      toolSection(externalTools, 'Skills', Array.isArray(data.skills) ?
        data.skills.filter(record => !sciCrucibleSkills.has(skillId(record))) : undefined,
        covers?.skills, renderSkill, refresh)
      ownTools.classList.add('tool-grid')
      externalTools.classList.add('tool-grid')
      if (ownTools.childElementCount) section(content, '自研工具').append(ownTools)
      if (externalTools.childElementCount) section(content, '外部工具').append(externalTools)
      for (const {card, name, mcp} of registeredLinks) {
        const server = servers.get(mcp)
        if (!server) continue
        server.tabIndex = card.tabIndex = -1
        card.append(button('关联 MCP：' + mcp, () => server.focus()))
        server.append(button('关联沉淀：' + name, () => card.focus()))
      }
      return content
    })
  }
  refresh()
}

const counts = {total:'总数', scheduler_success:'调度成功', scientifically_accepted:'科学验收', active:'进行中', needs_attention:'需关注'}
interface Jobs {
  branches?: Record<string, string>
  snapshot: {checked_at?: string; observed_at?: string; slot_summary?: string}
  counts: Record<keyof typeof counts, number | null>
  tasks: {
    branch_id?: string; logical_task_id: string; simulation_content?: string | null; site?: string
    job_id?: Field; state?: string | null; updated_at?: string | null
    stage_status?: string; slot_wait?: string; submission_block?: string; block_observed_at?: string
  }[]
}
const blockLabels = new Map([
  ['batch_window','批次窗口已满'], ['project_slots','项目并发已满'], ['trial_slots','授权并发已满'],
  ['clock_unavailable', '服务器时钟不可用'], ['approval_rejected', '审批核验未通过'],
  ['trial_inactive', '授权未生效或已到期'], ['task_limit', '累计任务数已达上限'],
  ['validation_unavailable', '授权核验不可用']
])
const stageLabels: Record<string,string> = {
  passed:'已验收', unmapped:'阶段已验收，逐项待核', not_listed:'未列入合格结果', conflict:'验收证据待核'
}
const jobStates: Record<string, [number, string]> = {
  FAILED:[0,'失败'], TERMINATED:[1,'已终止'], NEEDS_ATTENTION:[2,'需关注'],
  SUBMISSION_UNCERTAIN:[3,'待对账'], RUNNING:[4,'运行中'], COMPLETING:[5,'收尾中'],
  WAITING:[6,'排队中'], UNSUBMITTED:[7,'待提交'], SUBMITTED:[8,'已提交 · 终态待核对'],
  FINISHED:[9,'计算完成'], PARENT_ACCEPTED:[10,'已验收'],
  PARENT_UNACCEPTED:[9,'父态未验收'], PARENT_EVIDENCE_INCOMPLETE:[8,'父态证据不完整']
}
const beijingTime = new Intl.DateTimeFormat('sv-SE', {
  timeZone:'Asia/Shanghai', year:'numeric', month:'2-digit', day:'2-digit',
  hour:'2-digit', minute:'2-digit', hourCycle:'h23'
})
const jobTime = (value?: string | null) =>
  value && /(?:Z|[+-]\d{2}:\d{2})$/i.test(value) ? Date.parse(value) || 0 : 0
const jobState = (state?: string | null): [number, string] => jobStates[(state ?? '').toUpperCase()] ?? [8,'状态未核实']
const displayJobTime = (value?: string | null) => jobTime(value) ? beijingTime.format(jobTime(value)) : null

export function jobs(reader: Reader, panel: HTMLElement, onError: OnError) {
  let branch = ''
  const body = element('div')
  const area = readArea(reader, body, onError)
  function refresh() {
    void area.load(async child => {
      const data = await child.catalog<Jobs>('jobs')
      requireData(data.counts && Array.isArray(data.tasks))
      const content = document.createDocumentFragment()
      const branches = Object.entries(data.branches ?? {})
      const target = element('div')
      function render() {
        const visible = data.tasks.filter(t => !branch || (t.branch_id ?? '*') === branch)
        const states = visible.map(t => t.state?.toUpperCase())
        const totals = branch ? {
          total: visible.length,
          scheduler_success: states.some(s => s?.startsWith('PARENT_')) ? null : states.filter(s=>s==='FINISHED').length,
          scientifically_accepted: visible.some(t => t.stage_status || t.state?.toUpperCase().startsWith('PARENT_'))
            ? visible.filter(t => t.stage_status ? t.stage_status === 'passed' : t.state?.toUpperCase() === 'PARENT_ACCEPTED').length : null,
          active: states.filter(s => ['WAITING','RUNNING','COMPLETING','SUBMISSION_UNCERTAIN','NEEDS_ATTENTION'].includes(s ?? '')).length,
          needs_attention: states.filter(s => s==='SUBMISSION_UNCERTAIN'||s==='NEEDS_ATTENTION').length
        } : data.counts
        target.replaceChildren()
        if (branches.length) target.append(element('small', '当前可见 ' + visible.length + ' / 项目总数 ' + data.tasks.length))
        const metrics = element('dl', undefined, 'metrics')
        for (const key of Object.keys(counts) as (keyof typeof counts)[]) {
          const card = element('div', undefined, 'number-block')
          card.append(element('dt', counts[key]), element('dd', display(totals[key])))
          metrics.append(card)
        }
        if (data.snapshot?.slot_summary) target.append(element("small", data.snapshot.slot_summary))
        const observed = displayJobTime(data.snapshot?.observed_at)
        const checked = displayJobTime(data.snapshot?.checked_at)
        if (observed) target.append(element('small', '台账观测：' + observed + '（北京时间）'))
        if (checked) target.append(element('small', '页面读取：' + checked + '（北京时间）'))
        target.append(metrics)
        const rank = (t: typeof visible[number]) => t.submission_block ? 2 : jobState(t.state)[0]
        const tasks = [...visible].sort((a,b) => rank(a) - rank(b) ||
          jobTime(b.updated_at) - jobTime(a.updated_at) || a.logical_task_id.localeCompare(b.logical_task_id))
        if (tasks.length) target.append(dataTable('计算任务', ['模拟内容','状态','任务 ID','站点','作业号','更新时间'],
          tasks.map(t => [t.simulation_content,
            t.submission_block ? '提交被阻止 · ' + (blockLabels.get(t.submission_block) ?? '待核对') : t.slot_wait ? '待提交 · ' + blockLabels.get(t.slot_wait) :
              t.stage_status && t.state?.toUpperCase() === 'FINISHED' ? stageLabels[t.stage_status] :
              jobState(t.state)[1] + (t.stage_status && t.stage_status !== 'passed' ? ' · ' + stageLabels[t.stage_status] : ''),
            t.logical_task_id, t.site, t.job_id, displayJobTime(t.block_observed_at ?? t.updated_at)])))
        else target.append(element('p', '暂无计算任务。'))
      }
      if (branches.length) {
        const label = element('label', '研究分支 ')
        const select = element('select')
        select.add(new Option('全部任务', ''))
        for (const [id,name] of branches) select.add(new Option(name, id))
        select.add(new Option('未归属','*'))
        if (branch !== '*' && !branches.some(([id]) => id === branch)) branch = ''
        select.value = branch
        select.onchange = () => { branch = select.value; render() }
        label.append(select)
        content.append(label)
      } else branch = ''
      content.append(target)
      render()
      return content
    })
  }
  panel.append(button('刷新', refresh), body)
  calculationCards(reader,panel,onError,false)
  refresh()
}
