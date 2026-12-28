import { calculationCards } from './calculation-cards'
import './agents.css'
import { active, Reader, ReadError, requireData, type Coverage } from './api'
import { readArea, section, type OnError } from './catalog'
import { button, coverageMessage, element, sourceCard } from './dom'
export function agents(reader: Reader, panel: HTMLElement, onError: OnError) {
  runtimeGraph(reader, panel, onError)
  calculationCards(reader,panel,onError,true)
}

type RunState = 'passed' | 'running' | 'pending' | 'waiting_human' | 'skipped'
interface Ref {source_id:string; version:string; sha256:string; locator:string}
interface RunNode {
  delivery?:string|null
  scores?: {bank:string; case_id:string; points:number; source:Ref}[]
  criteria?: {name:string; passed:boolean|null}[]
  id:string; title:string; kind:'step'|'gate'|'system'; execution_kind:'model'|'deterministic'|'human'
  persona:string|null; state:RunState|null; reason:string|null; attempt:number|null
  requested_model:string|null; actual_model:string|null; observed_at:string|null
  duration_ms?:number|null; review_item_id:string|null; refs:Ref[]
  history:{number:number; outcome:string; at:string|null; refs:Ref[]}[]
}
interface Edge {from:string; to:string; kind:'forward'|'manual_return'|'optional'; label:string|null}
interface Cover {status:Coverage; reason:string|null; as_of:string|null}
interface Graph {
  round_ids?:string[]; selected_round?:string|null; discussion_info?:string|null
  roles?:string[]; lead_layout?:boolean; design_available?:boolean
  runs:{id:string; label:string; observed_at:string|null}[]
  selected_run_id:string|null; snapshot:string|null; coverage:Cover; nodes:RunNode[]; edges:Edge[]
}
interface Card {
  id:string; run_id:string; node_id:string; seq:number; at:string|null; role:string
  presentation:'liaison_message'|'role_artifact'|'system_event'; title:string; summary:string|null
  status:'ok'|'partial'|'failed'; refs:Ref[]
}
interface Feed {run_id:string; snapshot:string; items:Card[]; next_cursor:string|null; coverage:Cover}

// Bind the two G1 paths to the existing authenticated GET reader.
interface RunProjections { 'agents/graph':Graph; 'agents/feed':Feed }
function readRun<K extends keyof RunProjections>(reader:Reader,path:K,params:Record<string,string>) {
  const endpoint: {catalog<T>(path:string, params:Record<string,string>):Promise<T>} = reader
  return endpoint.catalog<RunProjections[K]>(path,params)
}
const stateLabels: Record<RunState,string> = {
  passed:'已通过', running:'运行中', pending:'待开始', waiting_human:'等人工', skipped:'本轮跳过'
}
const reasons:Record<string,string> = {
  unbound:'来源未绑定', unreadable:'来源暂不可读', schema_mismatch:'来源格式不匹配',
  uncorrelated:'关联记录待核', conflict:'记录存在冲突', closed:'审核项已关闭',
  failed:'执行失败', revoked:'已撤销', timeout:'执行超时', submission_unknown:'提交状态待核',
  missing_sequence:'运行事件序号有缺口', incomplete_ledger:'运行账本尚不完整',
  freeze_unverified:'方案冻结状态待核', field_conflict:'节点身份字段存在冲突',
  ...stateLabels
}
function reasonText(reason:string) { return Object.hasOwn(reasons,reason) ? reasons[reason] : reason }
function coverNote(body:HTMLElement, coverage:Cover) {
  requireData(coverage && Object.hasOwn(coverageMessage, coverage.status))
  const note = [coverageMessage[coverage.status], coverage.reason && reasonText(coverage.reason),
    coverage.as_of && '观测于 ' + coverage.as_of].filter(Boolean).join(' · ')
  if (note) body.append(element('p',note,'coverage-note'))
}
function referenceList(refs:Ref[]) {
  const list = element('ul',undefined,'run-refs')
  for (const ref of refs) {
    const item = element('li')
    item.append(element('strong',ref.source_id + ' · ' + ref.version),element('code',ref.locator),
      element('small','SHA-256 ' + ref.sha256))
    list.append(item)
  }
  return list
}
function roleLabel(node:RunNode) {
  if (node.execution_kind === 'deterministic') return node.title === '工具与能力分发' ? '系统 · LeadDriver' : '系统'
  return node.persona || (node.execution_kind === 'human' ? '人工' : '角色待核')
}
function statusLabel(node:RunNode) { return node.state ? stateLabels[node.state] : '状态待核' }
function duration(node:RunNode) {
  const ms = node.duration_ms
  return typeof ms === 'number' && Number.isFinite(ms) && ms >= 0 ? '耗时 ' + (ms/1000) + ' 秒' : '耗时待核'
}

// Rank only forward edges. A new attempt at evidence occupies its original column.
function stages(graph:Graph) {
  const byId = new Map(graph.nodes.map(node => [node.id,node]))
  requireData(byId.size === graph.nodes.length)
  const children = new Map<string,string[]>()
  const parents = new Map<string,number>()
  const returns = new Set<string>()
  for (const edge of graph.edges) {
    requireData(byId.has(edge.from) && byId.has(edge.to))
    if (edge.kind === 'manual_return') {
      requireData((edge.to === 'evidence' || edge.to === 'lead' && edge.from === 'acceptance') && edge.from !== edge.to)
      returns.add(edge.from)
      continue
    }
    requireData(edge.kind === 'forward' || edge.kind === 'optional')
    const ids = children.get(edge.from) ?? []
    ids.push(edge.to)
    children.set(edge.from,ids)
    parents.set(edge.to,(parents.get(edge.to) ?? 0)+1)
  }
  let ready = graph.nodes.filter(n=>!parents.has(n.id))
  const columns:RunNode[][] = []
  let count = 0
  while (ready.length) {
    columns.push(ready.sort((a,b)=>Number(returns.has(a.id))-Number(returns.has(b.id))))
    count += ready.length
    const next:RunNode[] = []
    for (const node of ready) {
      for (const id of children.get(node.id) ?? []) {
        const remaining = parents.get(id)!-1
        parents.set(id,remaining)
        if (!remaining) next.push(byId.get(id)!)
      }
    }
    ready = next
  }
  requireData(count === graph.nodes.length)
  return columns
}

function stageDetail(node:RunNode, index:number) {
  const detail = element('details')
  detail.id = 'run-stage-' + index
  detail.dataset.stageId = node.id
  detail.append(element('summary',node.refs.length ? '来源与运行详情（'+node.refs.length+'）' : '运行详情'),element('p',roleLabel(node)))
  detail.className = 'run-node-details'
  if (node.execution_kind === 'model') detail.append(element('p','请求模型 · '+(node.requested_model ?? '待核')),
    element('p',node.actual_model ? '实测模型 · '+node.actual_model : '实测模型待核'))
  detail.append(element('p',[node.attempt !== null && '第 '+node.attempt+' 次',duration(node),
    node.observed_at && '最后观测 '+node.observed_at].filter(Boolean).join(' · ')))
  if (node.review_item_id) detail.append(element('p','关联审核项 · '+node.review_item_id))
  if (node.reason) detail.append(element('p',reasonText(node.reason),'run-reason'))
  if (node.refs.length) detail.append(referenceList(node.refs))
  for (const attempt of node.history) {
    detail.append(element('h4','第 '+attempt.number+' 次 · '+reasonText(attempt.outcome)),
      element('small',attempt.at ?? '时间待核'),referenceList(attempt.refs))
  }
  return detail
}

const svgNS = 'http://www.w3.org/2000/svg'
function svg<K extends keyof SVGElementTagNameMap>(tag:K, attrs:Record<string,string>) {
  const el = document.createElementNS(svgNS,tag)
  for (const [name,value] of Object.entries(attrs)) el.setAttribute(name,value)
  return el
}

// Anchor paths to laid-out HTML cards so wrapping, font scaling and themes share one layout.
function connectEdges(board:HTMLElement, cards:Map<string,HTMLElement>, edges:Edge[], signal:AbortSignal, compact:boolean) {
  const layer = svg('svg',{'aria-hidden':'true',class:'run-wires'})
  const markerId = 'run-arrow-'+crypto.randomUUID()
  const marker = svg('marker',{id:markerId,viewBox:'0 0 8 8',refX:'7',refY:'4',
    markerWidth:'6',markerHeight:'6',orient:'auto'})
  marker.append(svg('path',{d:'M0 0 L8 4 L0 8 Z',fill:'currentColor'}))
  const defs = svg('defs',{})
  defs.append(marker)
  layer.append(defs)
  board.prepend(layer)
  const wires = edges.map(edge => {
    const path = svg('path',{'data-kind':edge.kind,'data-from':edge.from,'data-to':edge.to,
      fill:'none',stroke:'currentColor','stroke-width':'1.5','marker-end':'url(#'+markerId+')'})
    layer.append(path)
    const label = edge.kind === 'manual_return' ? svg('text',{'text-anchor':'middle',fill:'currentColor'}) : null
    if (label) { label.textContent = edge.label || '补充证据 · 回到取证'; layer.append(label) }
    return {edge,path,label}
  })
  const observer = new ResizeObserver(() => {
    const base = board.getBoundingClientRect()
    const bounds = new Map(Array.from(cards,([id,card])=>[id,card.getBoundingClientRect()]))
    for (const {edge,path,label} of wires) {
      const a = bounds.get(edge.from)!, b = bounds.get(edge.to)!
      if (compact) {
        const x = a.left-base.left+a.width/2, end = b.left-base.left+b.width/2
        const y = a.bottom-base.top, dest = b.top-base.top-2
        if (label) {
          const right = base.width-11
          const startY = a.top-base.top+a.height/2, endY = b.top-base.top+b.height/2
          path.setAttribute('d',`M ${a.right-base.left} ${startY} H ${right} V ${endY} H ${b.right-base.left+2}`)
          label.setAttribute('visibility','hidden')
        } else {
          const mid = (y+dest)/2
          path.setAttribute('d',`M ${x} ${y} C ${x} ${mid}, ${end} ${mid}, ${end} ${dest}`)
        }
      } else if (label) {
        const x1 = a.left-base.left+a.width/2, x2 = b.left-base.left+b.width/2
        const y = base.height-11
        path.setAttribute('d',`M ${x1} ${a.bottom-base.top} V ${y} L ${x2} ${y} V ${b.bottom-base.top+2}`)
        label.setAttribute('x',String((x1+x2)/2))
        label.setAttribute('y',String(y-6))
      } else {
        const x = a.right-base.left, end = b.left-base.left-2, middle = (x+end)/2
        const y = a.top-base.top+a.height/2, dest = b.top-base.top+b.height/2
        path.setAttribute('d',`M ${x} ${y} C ${middle} ${y}, ${middle} ${dest}, ${end} ${dest}`)
      }
    }
  })
  observer.observe(board)
  for (const card of cards.values()) observer.observe(card)
  signal.addEventListener('abort',()=>observer.disconnect(),{once:true})
}

const roleNames:Record<string,string> = {
  intent_clarification:'意图澄清', evidence_retrieval:'知识取证', 'peer-1':'共研 A', 'peer-2':'共研 B', 'peer-3':'共研 C',
  adjudicator:'共研裁决', engineer:'工程执行', lead:'项目负责人', program_optimization:'程序优化',
  rsi_coordination:'RSI 协调', knowledge_verification:'知识核验', independent_evaluation:'独立评价',
  review:'评审', critical_analysis:'批判分析', research_planning:'科研规划', task_organization:'任务组织'
}
const roleCapabilities:Record<string,[string,string]> = {
  intent_clarification:['识别用户意图与歧义','确认目标、约束和待澄清问题'],
  evidence_retrieval:['查找知识与证据','提供可回查的证据包和工具结果'],
  'peer-1':['独立研判与提出方案','交付共研 A 席提案与未决问题'],
  'peer-3':['探索新成分与可证伪机制','交付共研 C 席提案与验证判据'],
  'peer-2':['独立研判与提出方案','交付共研 B 席提案与未决问题'],
  adjudicator:['对照证据裁决分歧','记录采纳理由、异议与补证需求'],
  engineer:['执行批准范围内的工程任务','交付候选工件、验证结果与限制'],
  lead:['理解委托与协调研发','明确目标、作出决策并接手新一轮'],
  program_optimization:['分析实现与复用机会','提交可验证的优化候选'],
  rsi_coordination:['复盘既有运行记录','归纳可沉淀的改进候选'],
  knowledge_verification:['核实证据和引用','指出矛盾、缺口与适用条件'],
  independent_evaluation:['独立审核工程结果','交付审核决定与可回查依据']
}
function roleDirectory(body:HTMLElement, roles:string[] = []) {
  if (!roles.length) return
  const area = section(body,'现有角色')
  const list = element('ul',undefined,'role-directory')
  for (const role of roles) {
    const item = element('li',roleNames[role] || role)
    const description = roleCapabilities[role]
    if (description) item.append(element('p','能力 · '+description[0]),element('p','职责 · '+description[1]))
    else item.append(element('small',role))
    list.append(item)
  }
  area.append(list)
}
function diagram(graph:Graph, signal:AbortSignal, design:boolean) {
  const compact = graph.lead_layout || graph.edges.some(edge=>edge.kind === 'manual_return' && edge.from === 'rsi')
  const toolNode = compact ? graph.nodes.find(node=>node.title === '知识与工具 Agent') : undefined
  if (toolNode) {
    // Keep individual dispatch receipts in the activity feed, using one visible distribution card.
    const hidden = new Set(graph.nodes.filter(node=>node.kind === 'system' && node.title === '派工登记').map(node=>node.id))
    const edges = new Map<string,Edge>()
    for (const edge of graph.edges) {
      const from = hidden.has(edge.from) ? toolNode.id : edge.from
      const to = hidden.has(edge.to) ? toolNode.id : edge.to
      edges.set(JSON.stringify([from,to,edge.kind]),{...edge,from,to})
    }
    graph = {...graph,nodes:graph.nodes.filter(node=>!hidden.has(node.id)),edges:[...edges.values()]}
  }
  const columns = stages(graph)
  const assignment = !!graph.selected_run_id?.startsWith('workflow-task-')
  const supplementGates = new Set(graph.edges.filter(edge=>edge.kind === 'manual_return' && edge.to === 'evidence' && edge.from !== 'rsi').map(edge=>edge.from))
  const titles = new Map(graph.nodes.map(node=>[node.id,node.title]))
  const body = element('div')
  const scroll = element('div',undefined,'run-scroll')
  scroll.tabIndex = 0
  scroll.setAttribute('role','region')
  scroll.setAttribute('aria-label',compact ? '协作闭环流程图' : '横向运行图')
  const board = element('div',undefined,compact ? 'run-board run-board-compact' : 'run-board')
  if (compact && (design || graph.design_available)) board.classList.add('run-board-closed-loop')
  const progress = new Map<string,HTMLElement>()
  const cards = new Map<string,HTMLElement>()
  for (const column of columns) {
    const stack = element('div',undefined,'run-column')
    for (const record of column) {
      const node = record.state === 'waiting_human' && supplementGates.has(record.id) && !record.review_item_id
        ? {...record,state:null,reason:'补证状态待核，缺少关联审核项'} : record
      requireData(node.title && Array.isArray(node.refs) && Array.isArray(node.history)
        && (node.state === null || Object.hasOwn(stateLabels,node.state)))
      const card = element('article',undefined,'run-node')
      card.dataset.nodeId = node.id
      card.dataset.state = node.state ?? 'unknown'
      const assignmentState = node.state && {
        pending:'待开始', running:'正在进行', passed:'已完成', waiting_human:'等待你确认', skipped:'本轮跳过'
      }[node.state]
      const badge = element('span',assignment && assignmentState ? assignmentState : statusLabel(node),'run-state')
      const title = element('h3',node.persona ? (roleNames[node.persona] || node.persona) : node.title)
      if (node.kind === 'gate') {
        const diamond = element('span',supplementGates.has(node.id) ? '◇' : '◆','run-gate')
        diamond.setAttribute('aria-label','人工关口')
        title.prepend(diamond)
      }
      const header = element('div',undefined,'run-node-header')
      header.append(title)
      if (!compact) header.append(badge)
      const detail = assignment && !design ? element('details',undefined,'run-node-details run-delivery') : null
      const face = detail ? element('summary') : card
      if (detail) {
        detail.dataset.stageId = node.id
        detail.append(face)
        card.append(detail)
      }
      face.append(header)
      if (node.execution_kind === 'model') {
        const model = node.actual_model ?? (node.requested_model ? '拟用 · ' + node.requested_model : '模型待绑定')
        face.append(element('p',model,'run-model'))
      }
      if (node.persona) face.append(element('p',node.title,'run-description'))
      if (compact && node.id === toolNode?.id) card.append(element('p','查项目知识，分发所需工具','run-description'))
      if (compact && !design) face.append(badge)
      if (detail) detail.append(element('div',node.delivery ?? node.reason ?? '暂无交付。','run-delivery-body'))
      if (!design && !assignment) {
        const latest = element('p',undefined,'run-node-progress')
        latest.hidden = true
        progress.set(node.id,latest)
        card.append(latest)
        if (node.observed_at) card.append(element('time','最近回执 · '+node.observed_at,'run-observed'))
      }
      if (node.criteria?.length) {
        const score = element('details',undefined,'run-score')
        const known = node.criteria.filter(c=>c.passed !== null)
        const passed = known.filter(c=>c.passed).length
        score.append(element('summary',design ? '验收条件' : known.length
          ? '验收通过 '+passed+'/'+node.criteria.length+(known.length < node.criteria.length ? ' · 部分待核' : '')
          : '工程验收 · 待核'))
        for (const c of node.criteria) score.append(element('p',(design ? '' : c.passed === null ? '待核 · ' : c.passed ? '通过 · ' : '未通过 · ')+c.name))
        if (!design) {
          if (!node.scores?.length) score.append(element('p','题库评分 · 暂无关联记录'))
        }
        card.append(score)
      }
      if (!design) for (const result of node.scores ?? []) {
        const grade = element('details',undefined,'run-score')
        grade.append(element('summary',result.case_id+' · '+result.points+' 分'),
          element('p','评测题库 · '+result.bank),referenceList([result.source]))
        card.append(grade)
      }
      if (!assignment && node.refs.length) {
        const ref = node.refs[0]
        card.append(element('p','来源 · '+ref.source_id+' · '+ref.version,'run-node-source'))
      }
      if (!assignment && (node.refs.length || !design)) card.append(stageDetail(node,cards.size))
      if (supplementGates.has(node.id)) card.append(element('small','补充证据 → '+titles.get('evidence')))
      if (node.reason && node.state === null && node.reason !== 'uncorrelated')
        card.append(element('small',reasonText(node.reason),'run-reason'))
      cards.set(node.id,card)
      stack.append(card)
    }
    board.append(stack)
  }
  scroll.append(board)
  body.append(scroll)
  for (const edge of graph.edges.filter(edge=>edge.kind === 'manual_return')) {
    const note = element('p',edge.label || '补充证据 · 回到取证','sr-only')
    note.append('：'+titles.get(edge.from)+' → '+titles.get(edge.to))
    body.append(note)
  }
  connectEdges(board,cards,graph.edges,signal,compact)
  return {body, showEvents(events:Card[]) {
    const latest = new Map<string,Card>()
    for (const event of events) if ((latest.get(event.node_id)?.seq ?? -1) < event.seq) latest.set(event.node_id,event)
    for (const [nodeId,line] of progress) {
      const event = latest.get(nodeId)
      const title = graph.nodes.find(node=>node.id === nodeId)?.title
      const duplicate = !!event?.summary && (event.summary === title || assignment && nodeId === 'lead' && !!title?.endsWith(event.summary))
      line.hidden = !event || duplicate
      line.textContent = event ? event.title+(event.summary ? ' · '+event.summary : '') : ''
    }
  }}
}

function eventKey(card:Card) {
  return JSON.stringify([card.id,card.node_id,card.at,card.role,card.presentation,card.title,card.summary,
    card.status,card.refs.map(ref=>[ref.source_id,ref.version,ref.sha256,ref.locator])])
}
function sharedFeed(reader:Reader, parent:HTMLElement, run:string, graphSnapshot:string|null, onError:OnError, showEvents?:(events:Card[])=>void, round?:string|null) {
  const disclosure = run.startsWith('workflow-task-') ? element('details',undefined,'run-feed-disclosure') : null
  const label = element('summary','共享事件流')
  if (disclosure) {
    disclosure.append(label)
    parent.append(disclosure)
  }
  const container = section(disclosure ?? parent,'共享事件流')
  const contents = element('div')
  container.append(contents)
  const area = readArea(reader,contents,onError)
  const events = new Map<number,Card>()
  const conflicts = new Set<number>()
  const cursors = new Set<string>()
  let snapshot:string|undefined
  function load(cursor?:string) {
    void area.load(async child=>{
      const page = await readRun(child,'agents/feed',{run_id:run,...(round ? {round_id:round} : {}),...(cursor ? {cursor} : {})})
      requireData(page.run_id === run && Array.isArray(page.items))
      const body = element('div')
      coverNote(body,page.coverage)
      if (page.coverage.status === 'no_source' || page.coverage.status === 'denied') {
        showEvents?.([])
        return body
      }
      requireData(typeof page.snapshot === 'string' && (page.next_cursor === null ||
        typeof page.next_cursor === 'string' && !!page.next_cursor && !cursors.has(page.next_cursor) && page.next_cursor !== cursor))
      if ((graphSnapshot && page.snapshot !== graphSnapshot) || (cursor && page.snapshot !== snapshot))
        throw new ReadError(409,'STALE_READ')
      for (const card of page.items) {
        requireData(card.run_id === run && Number.isSafeInteger(card.seq) && card.seq >= 0 &&
          Array.isArray(card.refs) && ['liaison_message','role_artifact','system_event'].includes(card.presentation))
      }
      snapshot = page.snapshot
      if (cursor) cursors.add(cursor)
      for (const card of page.items) {
        if (conflicts.has(card.seq)) continue
        const previous = events.get(card.seq)
        if (previous && eventKey(previous) !== eventKey(card)) {
          events.delete(card.seq)
          conflicts.add(card.seq)
        } else events.set(card.seq,card)
      }
      for (const seq of conflicts) body.append(element('p','序号 '+seq+' 的事件记录冲突，已隔离。','run-reason'))
      const list = element('ol',undefined,'catalog-list')
      const ordered = [...events.values()].sort((a,b)=>a.seq-b.seq)
      showEvents?.(ordered)
      for (const card of ordered) {
        const item = element('li')
        item.dataset.seq = String(card.seq)
        const type = {liaison_message:'对话',role_artifact:'角色产物',system_event:'系统事件'}[card.presentation]
        item.append(element('span',card.role+' · '+type,'badge'),element('h3',card.title),
          element('small','#'+card.seq+' · '+(card.at ?? '抵达时间待核')))
        if (card.summary) item.append(element('p',card.summary))
        if (card.status !== 'ok') item.append(element('p',card.status === 'failed' ? '事件失败' : '部分记录','run-reason'))
        if (card.refs.length) item.append(sourceCard('工件版本与来源',card.refs.map(ref=>
          ref.source_id+' · '+ref.version+'\n'+ref.locator+'\nSHA-256 '+ref.sha256)))
        list.append(item)
      }
      body.append(list)
      label.textContent = '共享事件流（'+events.size+(page.next_cursor ? '+' : '')+' 条）'
      if (!events.size && !conflicts.size && page.coverage.status === 'ready') body.append(element('p','暂无运行事件。'))
      if (page.next_cursor) body.append(button('更多运行事件',()=>load(page.next_cursor!)))
      return body
    },'运行事件接口未接入。')
  }
  load()
  return () => load()
}

interface WorkflowChoice {id:string; label:string; version:number; stages?:string[][]}
interface WorkflowStage {
  id:string; status:string; requested_model:string|null; actual_model:string|null
  summary:string|null; artifact:{ref:string; sha256:string}|null
  receipt_ref:string|null; native_call_id:string|null; observed_at:string|null
}
interface WorkflowRuntime {
  round_id:string; workflow:string; state:'open'|'closed'; batches:WorkflowStage[][]
}
interface WorkflowCatalog {
  workflows:WorkflowChoice[]
  current?: {workflow_id:string; revision:number; models:Record<string,string>}|null
  task_ref?:string|null
  can_apply:boolean
  can_configure?:boolean
  runtime?:WorkflowRuntime|null
  rsi?:{scheduled:boolean; next_at:string|null; latest_status:string|null}|null
  model_catalog?:Record<string,{seats:{
    seat:string; recommended_route_id:string|null
    routes:{route_id:string; model:string; effort:string}[]
  }[]}>
}

const stageNames:Record<string,string> = {
  lead:'项目负责人 Agent', evidence:'知识与工具 Agent', 'peer-1':'共研 Agent A',
  'peer-2':'共研 Agent B', 'peer-3':'共研 Agent C', synthesis:'汇总分歧与建议', confirmation:'确认方案',
  engineer:'工程 Agent', review:'独立审核 Agent', acceptance:'验收 Agent',
}
const stageActivity:Record<string,string> = {
  lead:'理解委托，确定目标与范围', evidence:'取证并分发工具',
  'peer-1':'独立提出研究方案', 'peer-2':'独立提出研究方案', 'peer-3':'探索新成分并提出可证伪机制', synthesis:'记录分歧和取舍',
  confirmation:'核对批准范围', engineer:'执行已批准任务', review:'核对证据与工程结果',
  acceptance:'交付主报告',
}
function runtimeCards(record:WorkflowRuntime, signal:AbortSignal):HTMLElement {
  const run = element('section',undefined,'workflow-live')
  run.append(element('h3',record.workflow+' · '+(record.state === 'closed' ? '本轮已完成' : '当前轮次')))
  const board = element('div',undefined,'run-board run-board-compact run-board-closed-loop')
  const cards = new Map<string,HTMLElement>()
  const edges:Edge[] = []
  let previous:WorkflowStage[] = []
  const states:Record<string,string> = {
    accepted:'已通过', pending:'待派发', needs_evidence:'待补证', rework:'待返工', reconciling:'等待或对账回执',
  }
  for (const batch of record.batches) {
    const lane = element('div',undefined,'run-column')
    for (const stage of batch) {
      const card = element('article',undefined,'run-node')
      card.dataset.state = stage.status === 'accepted' ? 'passed' :
        stage.status === 'reconciling' ? 'running' : 'unknown'
      card.append(element('h3',stageNames[stage.id] || stage.id),
        element('p',stageActivity[stage.id] || '', 'run-description'))
      card.append(element('span',states[stage.status] || stage.status,'run-state'))
      const model = stage.actual_model || (stage.requested_model && '拟用 · '+stage.requested_model)
      if (model) card.append(element('p',model,'run-model'))
      if (stage.summary) card.append(element('p',stage.summary,'run-node-progress'))
      if (stage.artifact) card.append(element('p','产物 · '+stage.artifact.ref,'run-node-source'))
      if (stage.receipt_ref) card.append(element('p','回执 · '+stage.receipt_ref,'run-node-source'))
      if (stage.native_call_id) card.append(element('p','原生调用 · '+stage.native_call_id,'run-node-source'))
      cards.set(stage.id,card)
      lane.append(card)
      for (const prior of previous) edges.push({from:prior.id,to:stage.id,kind:'forward',label:null})
    }
    previous = batch
    board.append(lane)
  }
  run.append(board)
  connectEdges(board,cards,edges,signal,true)
  return run
}
const rsiStatuses:Record<string,string> = {
  running:'复盘中', no_new_runs:'本期无新增运行', no_candidates:'已复盘 · 无待采纳项',
  candidates_ready:'有建议待审核', failed:'执行失败',
}
function workflowControls(parent:HTMLElement, reader:Reader, create:HTMLButtonElement,
                          workflowLabel:HTMLLabelElement, workflowPicker:HTMLSelectElement, apply:HTMLButtonElement) {
  const panel = element('div',undefined,'workflow-controls')
  const state = element('p',undefined,'workflow-current')
  const feedback = element('p',undefined,'coverage-note')
  feedback.setAttribute('role','status')
  const live = element('div')
  panel.append(state,feedback,live)
  let liveKey = ''
  let liveLifetime:AbortController|undefined
  parent.append(panel)
  let catalog:WorkflowCatalog|undefined
  let controller:AbortController|undefined
  let activeRun:string|null|undefined
  let sent = ''
  let busy = false
  function key(action:string) {
    return JSON.stringify([activeRun,catalog?.task_ref,catalog?.current?.revision,action])
  }
  function enable() {
    const unavailable = busy || !catalog?.can_configure || !activeRun
    workflowPicker.disabled = busy || !workflowPicker.options.length
    apply.disabled = unavailable || !workflowPicker.value || sent === key(workflowPicker.value)
    create.disabled = unavailable || sent === key('design-new')
  }
  async function request(action:string) {
    if (busy || !activeRun || !catalog?.can_configure || sent === key(action)) return
    const submitted = key(action)
    busy = true
    enable()
    try {
      await reader.requestWorkflowConfiguration(activeRun,action)
      if (submitted === key(action)) {
        sent = submitted
        feedback.textContent = action === 'design-new'
          ? '已请主对话引导设计。先说明目标，再一起选择角色和排列步骤。'
          : '配置请求已排入主对话，确认各 Agent 模型后生效。'
      }
    } catch {
      if (!reader.signal.aborted && submitted === key(action))
        feedback.textContent = '尚未收到主对话回执。请核对主对话后再试。'
    } finally { busy = false; enable() }
  }
  workflowPicker.onchange = enable
  apply.onclick = ()=>void request(workflowPicker.value)
  create.onclick = ()=>void request('design-new')
  reader.signal.addEventListener('abort',()=>{controller?.abort(); liveLifetime?.abort()},{once:true})
  return (run:string|null, manual = false)=>{
    if (activeRun === run && !manual && catalog && !catalog.task_ref) return
    if (controller && !controller.signal.aborted && activeRun === run && !manual) return
    if (activeRun !== run) { panel.hidden = true; catalog = undefined; feedback.textContent = ''; enable() }
    activeRun = run
    controller?.abort()
    const request = new AbortController()
    controller = request
    const child = reader.withSignal(request.signal)
    void child.catalog<WorkflowCatalog>('workflows',run ? {run_id:run} : {}).then(data=>{
      active(child.signal)
      requireData(Array.isArray(data.workflows) && typeof data.can_apply === 'boolean')
      if (!data.workflows.length) {
        panel.hidden = create.hidden = workflowLabel.hidden = apply.hidden = true
        workflowPicker.replaceChildren()
        return
      }
      const selected = workflowPicker.value || data.current?.workflow_id
      if (JSON.stringify(data.workflows.map(row=>[row.id,row.label])) !==
          JSON.stringify(Array.from(workflowPicker.options,option=>[option.value,option.text]))) {
        workflowPicker.replaceChildren(...data.workflows.map(row=>new Option(row.label,row.id)))
        if (data.workflows.some(row=>row.id === selected)) workflowPicker.value = selected!
      }
      catalog = data
      const key = JSON.stringify([data.runtime,data.rsi])
      if (key !== liveKey) {
        liveLifetime?.abort()
        liveLifetime = new AbortController()
        liveKey = key
        live.replaceChildren()
        if (data.runtime && !run?.startsWith('workflow-task-')) live.append(runtimeCards(data.runtime,liveLifetime.signal))
        if (data.rsi) live.append(element('p','RSI · '+(data.rsi.scheduled ? '每周计划' : '手动')+
          (data.rsi.latest_status ? ' · '+(rsiStatuses[data.rsi.latest_status] || '待核') : '')+
          (data.rsi.next_at ? ' · 下次 '+data.rsi.next_at : ''),'coverage-note'))
      }
      const current = data.workflows.find(row=>row.id === data.current?.workflow_id)
      const models = Object.entries(data.current?.models ?? {}).map(([role,model])=>(roleNames[role] || role)+' '+model)
      state.textContent = current ? '当前工作流 · '+current.label+(models.length ? ' · '+models.join('、') : '') : ''
      state.hidden = !state.textContent
      create.hidden = workflowLabel.hidden = apply.hidden = panel.hidden = false
      if (!data.can_configure) {
        feedback.textContent = !data.task_ref || !data.can_apply
          ? '当前运行缺少可切换的委托绑定。' : '当前委托尚未连接主对话。'
      }
      enable()
    }).catch(()=>{
      if (!request.signal.aborted) {
        catalog = undefined
        enable()
        feedback.textContent = '无法读取当前委托的工作流。'
        panel.hidden = false
      }
    }).finally(()=>{
      if (controller === request) controller = undefined
    })
  }
}

const RUN_REFRESH_MS = 4500

function runtimeGraph(reader:Reader,panel:HTMLElement,onError:OnError) {
  const root = section(panel,'运行流程')
  root.classList.add('run-flow')
  const controls = element('div',undefined,'catalog-controls')
  const refresh = button('刷新运行',()=>void show(true))
  const create = button('新增工作流',()=>{})
  const workflowLabel = element('label','选择工作流')
  const workflowPicker = element('select')
  workflowLabel.append(workflowPicker)
  const apply = button('应用',()=>{})
  create.hidden = workflowLabel.hidden = apply.hidden = true
  const workflowChoice = element('div',undefined,'workflow-choice')
  workflowChoice.append(workflowLabel,apply)
  const roundPicker = element('select')
  roundPicker.setAttribute('aria-label','研究轮次')
  roundPicker.hidden=true
  roundPicker.onchange=()=>void show(true)
  controls.append(workflowChoice,create,roundPicker,refresh)
  const status = element('p',undefined,'coverage-note')
  status.setAttribute('role','status')
  status.hidden = true
  const content = element('div')
  root.append(controls,status)
  const showWorkflows = workflowControls(root,reader,create,workflowLabel,workflowPicker,apply)
  root.append(content)

  let timer:number|undefined
  let pending:AbortController|undefined
  let rendered: {run:string; key:string; lifetime:AbortController; refreshFeed:()=>void}|undefined

  function notice(message = '') {
    status.textContent = message
    status.hidden = !message
  }
  function discard() {
    rendered?.lifetime.abort()
    rendered = undefined
    content.replaceChildren()
    content.removeAttribute('aria-busy')
    notice()
  }
  reader.signal.addEventListener('abort',()=>{
    window.clearTimeout(timer)
    pending?.abort()
    discard()
  },{once:true})

  async function show(manual = false) {
    if (reader.signal.aborted) return
    window.clearTimeout(timer)
    pending?.abort()
    pending = new AbortController()
    const child = reader.withSignal(pending.signal)
    const previous = rendered
    if (!previous) {
      discard()
      content.setAttribute('aria-busy','true')
      content.textContent = '正在读取…'
    }
    let received = false
    let poll = false
    try {
      const graph = await readRun(child,'agents/graph',{mode:'design',...(roundPicker.value ? {round_id:roundPicker.value} : {})})
      active(child.signal)
      received = true
      requireData(Array.isArray(graph.runs) && Array.isArray(graph.nodes) && Array.isArray(graph.edges))
      poll = graph.coverage.status !== 'denied'
      const body = element('div')
      coverNote(body,graph.coverage)
      if (graph.coverage.status === 'denied' || graph.coverage.status === 'no_source') {
        if (graph.coverage.status === 'no_source') showWorkflows(null,manual)
        discard()
        if (graph.coverage.status === 'no_source') { body.append(element('p','暂无已绑定运行。')); roleDirectory(body,graph.roles) }
        content.replaceChildren(body)
        return
      }

      const selected = graph.selected_run_id
      const ids=graph.round_ids ?? []
      const prior=roundPicker.value
      roundPicker.hidden=!ids.length
      roundPicker.replaceChildren(new Option('最新轮次',''),...ids.map(id=>new Option('第 '+id.slice(6)+' 轮',id)))
      roundPicker.value=ids.includes(prior)?prior:''
      if(graph.discussion_info) body.append(element('p',graph.selected_round+' ｜ '+graph.discussion_info,'coverage-note'))
      showWorkflows(selected,manual)
      const choice = graph.runs.find(row=>row.id === selected)
      requireData(selected === null || choice)
      const key = JSON.stringify([selected,graph.selected_round,graph.discussion_info,graph.roles,graph.runs,graph.coverage,graph.snapshot,graph.nodes,graph.edges])
      if (previous && previous.key === key) {
        notice()
        if (manual) previous.refreshFeed()
        return
      }

      if (!choice) {
        discard()
        if (graph.coverage.status !== 'partial') body.append(element('p','暂无当前运行。'))
        roleDirectory(body,graph.roles)
        content.replaceChildren(body)
        return
      }

      const sameRun = previous?.run === selected
      const feedOpen = sameRun && content.querySelector<HTMLDetailsElement>('.run-feed-disclosure')?.open
      const oldScroll = sameRun && content.querySelector<HTMLElement>('.run-scroll')
      const scrollLeft = oldScroll ? oldScroll.scrollLeft : 0
      const open = sameRun ? Array.from(content.querySelectorAll<HTMLDetailsElement>(
        '.run-node-details[open]'),detail=>detail.dataset.stageId) : []
      const focus = document.activeElement
      const focusedStage = focus instanceof HTMLElement && content.contains(focus)
        ? focus.closest<HTMLElement>('details[data-stage-id]')?.dataset.stageId : undefined
      const lifetime = new AbortController()
      const chart = graph.nodes.length ? diagram(graph,lifetime.signal,false) : undefined
      if (chart) body.append(chart.body)
      else body.append(element('p','本次运行暂无可读节点。'))
      discard()
      const refreshFeed = sharedFeed(reader.withSignal(lifetime.signal),body,choice.id,graph.snapshot,onError,chart?.showEvents,graph.selected_round)
      const feedDetails = body.querySelector<HTMLDetailsElement>('.run-feed-disclosure')
      if (feedDetails) feedDetails.open = !!feedOpen
      roleDirectory(body,graph.roles)
      rendered = {run:choice.id,key,lifetime,refreshFeed}
      content.replaceChildren(body)

      const scroll = content.querySelector<HTMLElement>('.run-scroll')
      if (scroll) {
        scroll.scrollLeft = scrollLeft
        if (focus === oldScroll) scroll.focus({preventScroll:true})
      }
      for (const detail of content.querySelectorAll<HTMLDetailsElement>('.run-node-details')) {
        detail.open = open.includes(detail.dataset.stageId)
        if (focusedStage && focusedStage === detail.dataset.stageId)
          detail.querySelector<HTMLElement>('summary')?.focus({preventScroll:true})
      }
    } catch (err) {
      if (child.signal.aborted) return
      const bindingLost = err instanceof ReadError && (err.status === 401 || err.code === 'BINDING_CHANGED')
      const retryable = !bindingLost && !received && (err instanceof TypeError ||
        err instanceof ReadError && ([409, 429].includes(err.status) || err.status >= 500))
      if (retryable && previous) {
        poll = true
        notice('运行更新暂不可用，保留上次核实状态。')
        return
      }
      discard()
      poll = retryable
      if (bindingLost) {
        onError(err)
        return
      }
      const message = err instanceof ReadError ?
        err.status === 404 ? '运行图接口未接入。' :
        err.status === 403 ? '当前项目无权读取此项。' :
        err.status === 422 ? '返回的数据不完整，暂时无法展示。' :
        '暂时无法读取，请稍后重试。' : '暂时无法读取，请稍后重试。'
      content.replaceChildren(element('p',message),button('重试',()=>void show()))
    } finally {
      if (!child.signal.aborted) {
        content.removeAttribute('aria-busy')
        if (poll || rendered) timer = window.setTimeout(()=>void show(),RUN_REFRESH_MS)
      }
    }
  }
  void show()
}
