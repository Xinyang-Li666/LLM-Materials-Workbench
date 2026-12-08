import type { DocumentRead } from './api'
import { button, element, numberBlock, readingCard, technicalDetails } from './dom'

const metrics = [
  ['total', '总数'], ['scheduler_success', '调度成功'], ['scientifically_accepted', '科学验收'],
  ['scheduler_failure', '调度失败'], ['active', '进行中'], ['unsubmitted', '待提交'],
  ['needs_attention', '需关注'], ['output_complete', '输出完整']
]

export function results(doc: DocumentRead) {
  const node = element('section', undefined, 'panel')
  node.append(element('h1', '执行结果'))
  const first = doc.pages[0]
  const verified = metrics.flatMap(([key, label]) => {
    const metric = first.metrics?.[key + '_count'] ?? first.metrics?.[key]
    if (!metric || !Number.isSafeInteger(metric.value) || metric.value < 0 ||
        metric.version !== first.server_version || metric.sha256 !== first.digest) return []
    return [{key, label, value: metric.value}]
  })
  const accepted = verified.find(entry => entry.key === 'scientifically_accepted')
  const needsAttention = verified.find(entry => entry.key === 'needs_attention' && entry.value > 0)
  const message = accepted ? (accepted.value === 0 ? '本次执行尚无项目通过科学验收。' :
    '本次执行已有 ' + accepted.value.toLocaleString('zh-CN') + ' 项通过科学验收。') :
    '本次快照记录了' + (verified.length ? verified.length + ' 项执行指标。' : '执行结果，尚无可核验的计数。')
  const details = technicalDetails()
  details.append(element('pre', JSON.stringify({metrics: first.metrics, issues: first.issues}, null, 2)))
  for (const p of doc.pages) for (const item of p.items) {
    details.append(element('h3', '原始 JSON · 第 ' + item.start_line + '–' + item.end_line + ' 行'),
      element('pre', item.text, 'raw'), element('pre', JSON.stringify(item.source_refs, null, 2)))
  }
  details.append(element('pre', first.digest))
  const card = readingCard('执行快照', needsAttention ? '需关注' : first.coverage === 'partial' ? '部分覆盖' : '已读取',
    message, verified.slice(0, 3).map(m => numberBlock(m.label, m.value, '项')), details)
  const fingerprint = element('div', undefined, 'fingerprint')
  const copy = button('复制摘要', () => {
    void navigator.clipboard.writeText(first.digest).then(() => { copy.textContent = '已复制' })
      .catch(() => { details.open = true })
  })
  fingerprint.append(element('code', first.digest.slice(0, 8) + '…'), copy)
  card.insertBefore(fingerprint, details)
  node.append(card)
  return node
}
