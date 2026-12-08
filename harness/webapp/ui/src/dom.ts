import type { Coverage, Source } from './api'

export function element<K extends keyof HTMLElementTagNameMap>(tag: K, text?: string, className?: string) {
  const node = document.createElement(tag)
  if (text !== undefined) node.textContent = text
  if (className) node.className = className
  return node
}
export function button(text: string, click: () => void) {
  const node = element('button', text)
  node.onclick = click
  return node
}
export function sourceCard(label: string, refs: Source[] = []) {
  const card = element('details', undefined, 'source')
  card.append(element('summary', label))
  for (const ref of refs) card.append(element('pre', typeof ref === 'string' ? ref : JSON.stringify(ref, null, 2)))
  return card
}
export const coverageMessage: Record<Coverage, string> = {
  ready: '', no_source: '未登记此项来源。', zero_match: '本次查询匹配 0 条记录。',
  partial: '仅覆盖部分来源或字段。', denied: '当前绑定无权读取此项。'
}

export function technicalDetails() {
  return sourceCard('技术详情')
}

export function numberBlock(label: string, value: number, unit: string) {
  const block = element('div', undefined, 'number-block')
  // Discrete counts stay exact. Measurements use two significant digits.
  const formatted = Number.isInteger(value) ? String(value) : String(Number(value.toPrecision(2)))
  block.append(element('dt', label), element('dd', formatted + ' ' + unit))
  return block
}

export function readingCard(title: string, badge: string, conclusion: string, numbers: HTMLElement[], details: HTMLDetailsElement) {
  const card = element('article', undefined, 'reading-card')
  const head = element('div', undefined, 'card-head')
  head.append(element('h2', title), element('span', badge, 'badge'))
  card.append(head, element('p', conclusion))
  if (numbers.length) {
    const metrics = element('dl', undefined, 'metrics')
    metrics.append(...numbers)
    card.append(metrics)
  }
  card.append(details)
  return card
}
