import type { Evidence } from './api'
import { element, numberBlock, readingCard, technicalDetails } from './dom'

export function evidence(data: Evidence) {
  const node = element('section', undefined, 'panel')
  node.append(element('h1', '证据摘要'))
  const matched = data.matched_records, returned = data.returned_records
  const count = (n: unknown): n is number => typeof n === 'number' && Number.isSafeInteger(n) && n >= 0
  const numbers: HTMLElement[] = []
  if (count(matched)) numbers.push(numberBlock('匹配记录', matched, '条'))
  if (count(returned)) numbers.push(numberBlock('实际返回', returned, '条'))
  const conclusion = count(matched) && count(returned) ?
    '本次查询匹配 ' + matched + ' 条记录，实际返回 ' + returned + ' 条。' : '本次查询的记录数尚未完整提供。'
  const details = technicalDetails()
  details.append(element('pre', JSON.stringify(data, null, 2)))
  const badge = data.coverage === 'partial' ? '来源覆盖不全' : '可信度待核实'
  node.append(readingCard(count(returned) ? '证据 · ' + returned + ' 条' : '证据', badge, conclusion, numbers, details))
  return node
}
