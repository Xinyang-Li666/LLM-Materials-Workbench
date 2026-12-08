import './calculation-cards.css'
import methods from './calculation-methods.json'
import { Reader, ReadError, requireData } from './api'
import { readArea, section, type OnError } from './catalog'
import { element, button } from './dom'

interface Card {
  target:string; case_ref:string; version:number; candidate_id:string; reuse_value:string
  [key:string]:unknown
}
interface Review {proposal:Card; original:Card|null}

const fields:Record<string,string> = {
  software:'计算软件', case_ref:'历史实例', reuse_value:'用途', supplements:'补充说明', evidence_digests:'来源与摘要',
  method_version:'方法版本', entry_ref:'执行入口', entry_version:'入口版本', script_sha256:'脚本摘要',
  inputs:'输入', outputs:'输出', parameters:'参数', units:'单位', applicability:'适用条件', verification:'核验依据'
}
function value(v:unknown) {
  return v == null ? '无' : typeof v === 'string' ? v : JSON.stringify(v,null,2)
}
export function calculationCards(reader:Reader, panel:HTMLElement, onError:OnError, review:boolean) {
  if (!review) {
    const list = section(panel,'计算方法')
    list.classList.add('calculation-collection')
    const grid = element('div',undefined,'calculation-grid')
    for (const method of methods) {
      const item = element('article')
      const details = element('details')
      const summary = element('summary',undefined,'calculation-method-summary')
      summary.append(element('strong',method.name),element('small',method.status),
        element('span',method.software,'calculation-software'),element('span',method.purpose))
      details.append(summary,element('p',method.reuse),element('strong','历史依据'),element('p',method.evidence))
      item.append(details)
      grid.append(item)
    }
    list.append(grid)
  }
  const region = section(panel,review ? 'RSI · 计算卡审核' : '计算实例')
  if (!review) region.classList.add('calculation-collection')
  const body = element('div')
  const status = element('p')
  status.setAttribute('role','status')
  const area = readArea(reader,body,onError)
  function refresh() {
    void area.load(async child=>{
      const endpoint = review ? 'card-review' : 'card-instances'
      const data = await child.catalog<{items:(Card|Review)[]}>(endpoint)
      requireData(Array.isArray(data.items))
      const result = element('div')
      if (!review && data.items.length) result.className = 'calculation-grid'
      if (!data.items.length) result.append(element('p',review ? '暂无待人工审核的计算卡。' : '暂无已批准的计算实例。'))
      for (const entry of data.items) {
        const prior = review ? (entry as Review).original : null
        const card = review ? (entry as Review).proposal : entry as Card
        const item = element('article')
        const method = methods.find(row => row.name === card.target)
        const software = Array.isArray(card.software) && card.software.length
          ? '实例软件 · '+card.software.join('、')
          : method ? '方法软件 · '+method.software : '实例软件待核实'
        item.append(element('h3',card.target),element('p',software),element('p',card.reuse_value))
        item.append(element('small',prior ? '原版 v'+prior.version+' → 待审 v'+card.version :
          (review ? '待审' : '已批准')+' v'+card.version))
        const details = element('details')
        details.append(element('summary',prior ? '查看本次变更' : '查看内容和依据'))
        for (const [key,label] of Object.entries(fields)) {
          if (prior && value(card[key]) === value(prior[key])) continue
          details.append(element('strong',label))
          if (prior) details.append(element('pre','原版　'+value(prior[key])))
          details.append(element('pre',value(card[key])))
        }
        details.append(element('p','审核摘要　'+card.candidate_id))
        item.append(details)
        if (!review) {
          const edit = element('details')
          edit.append(element('summary','补充这个实例'))
          const note = element('textarea')
          note.maxLength = 2000
          note.setAttribute('aria-label','补充说明和依据')
          const send = button('提交人工审核',async ()=>{
            if (!note.value.trim()) return
            send.disabled = true
            try {
              const state = await child.supplementCard(card.candidate_id,note.value.trim())
              status.textContent = state === 'pending_human' ? '补充已送审，正式实例仍为原版。' :
                state === 'rejected' ? '这项补充已被拒绝。' : '这项补充已有批准记录。'
            } catch {
              if (!child.signal.aborted) status.textContent = '提交未核实，请刷新原版后重试。'
            } finally { send.disabled = false }
          })
          edit.append(note,send)
          item.append(edit)
        }
        if (review) {
          const actions = element('fieldset')
          for (const outcome of ['approved','rejected'] as const) {
            actions.append(button(outcome === 'approved' ? '批准入库' : '拒绝',async ()=>{
              actions.disabled = true
              try {
                const id = await child.decideCard(card.candidate_id,outcome)
                status.textContent = '已记录决定 · '+id
                refresh()
              } catch(err) {
                if (child.signal.aborted) return
                status.textContent = err instanceof ReadError && err.status === 403
                  ? '未通过本机人工身份验证。' : '决定尚未核实，请刷新队列。'
                actions.disabled = false
              }
            }))
          }
          item.append(actions)
        }
        result.append(item)
      }
      return result
    })
  }
  region.append(button(review ? '刷新审核队列' : '刷新实例',refresh),status,body)
  refresh()
}
