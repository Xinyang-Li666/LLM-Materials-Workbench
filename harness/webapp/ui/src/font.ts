const sizes = [11, 13, 15, 17, 19, 22, 25, 28]
const defaultIndex = 2
const storageKey = 'ui.fontScale'

export function setupFontScale() {
  const select = document.querySelector<HTMLSelectElement>('#font-scale')!
  const smaller = document.querySelector<HTMLButtonElement>('#smaller')!
  const larger = document.querySelector<HTMLButtonElement>('#larger')!
  const announcement = document.querySelector<HTMLElement>('#font-announcement')!
  const levels = sizes.map((_, index) => 's' + (index + 1))
  sizes.forEach((size, index) => select.add(new Option(size + 'px', levels[index])))
  function set(index: number, persist = true) {
    const level = levels[index]
    document.documentElement.dataset.fs = level
    document.documentElement.style.setProperty('--fs-base', sizes[index] + 'px')
    select.value = level
    smaller.disabled = index === 0
    larger.disabled = index === sizes.length - 1
    if (persist) {
      announcement.textContent = '字号 ' + sizes[index] + ' 像素'
      try { localStorage.setItem(storageKey, level) } catch {}
    }
  }
  let index = -1
  try { index = levels.indexOf(localStorage.getItem(storageKey) ?? '') } catch {}
  set(index < 0 ? defaultIndex : index, false)
  smaller.onclick = () => set(select.selectedIndex - 1)
  larger.onclick = () => set(select.selectedIndex + 1)
  select.onchange = () => set(select.selectedIndex)
}
