export type View = 'reports' | 'results' | 'evidence' | 'materials' | 'knowledge' | 'literature' | 'tools' | 'jobs' | 'agents'
export type Coverage = 'ready' | 'no_source' | 'zero_match' | 'partial' | 'denied'
export type Source = string | Record<string, unknown>
export interface Binding { project_id: string; project_binding_id: string; generation: number }
export interface Session extends Binding {
  projects: (string | {project_id: string; name?: string; group?: '实验' | '理论'})[]
  expires_at: string
  csrf_token?: string
}
export interface FigureRef { ordinal: number; relative_ref: string; image_line?: number; caption_line?: number; digest?: string; size_bytes?: number; aid: string; version: number }
export interface PageItem {
  id: string; text: string; page_digest: string; source_refs: Source[]
  offset: number; end_offset: number; start_line: number | null; end_line: number | null
}
export interface Metric { value: number; pointer: string; version: number; sha256: string; unit?: string }
export interface Page {
  server_version: number; ownership_version: number; snapshot_id: string; digest: string
  items: PageItem[]; next_cursor: string | null; coverage: Coverage
  image_map?: FigureRef[]; metrics?: Record<string, Metric>; issues?: Record<string, unknown>
}
export interface Metadata {
  id: string; digest: string; version: number; media_type: string; size_bytes: number; source_refs: Source[]
  image_map?: FigureRef[]
}
export interface DocumentEntry { group?: string; doc_id?: string; path: string; mtime: string | number; too_large?: boolean }
export interface BranchReport {
  doc_id: string | null; label: string; kind: 'main' | 'branch'; branch_id: string | null
  availability: 'readable' | 'missing' | 'unbound'
}
export interface DocumentList {
  items: DocumentEntry[]; default: string | null; truncated?: boolean
  reports?: BranchReport[]; active_branch_id?: string | null; active_target_label?: string | null
}
export interface DocumentAsset { ref_id: string; path: string; size: number }
export interface DocumentLink {
  id: string; kind: 'doc' | 'asset' | 'external' | 'blocked'; text: string
  doc_id?: string; ref_id?: string; line?: number; href?: string
}
export interface DocumentBody {
  path: string; text: string; assets?: DocumentAsset[]; links?: DocumentLink[]
}
export interface Evidence {
  dataset?: string; matched_records?: number; returned_records?: number; native_receipt_ref?: string
  derived_summary_ref?: string; source_refs?: Source[]; coverage: Coverage; operation_status?: string
  native_call_status?: string; checked_at: string; source_time?: string; summary_only?: boolean
}
export class ReadError extends Error {
  constructor(readonly status: number, readonly code: string) { super(code) }
}
export function requireData(condition: unknown): asserts condition {
  if (!condition) throw new ReadError(422, 'INVALID_RESPONSE')
}
export const active = (signal: AbortSignal) => signal.throwIfAborted()
const options: RequestInit = { credentials: 'same-origin', cache: 'no-store', redirect: 'error', mode: 'same-origin' }
const bindingHeaders = (binding: Binding) => ({
  'X-Project-Binding-Id': binding.project_binding_id, 'X-Binding-Generation': String(binding.generation)
})
function matches(headers: Headers, binding: Binding) {
  return headers.get('X-Project-Binding-Id') === binding.project_binding_id &&
    headers.get('X-Binding-Generation') === String(binding.generation)
}
function segment(id: string) {
  requireData(typeof id === 'string' && id && !/[\/\\?#\x00-\x1f]/.test(id) && id !== '.' && id !== '..')
  return encodeURIComponent(id)
}
export async function session(signal: AbortSignal): Promise<Session> {
  const res = await fetch('/v1/session', { ...options, signal })
  active(signal)
  if (!res.ok) throw new ReadError(res.status, 'SESSION')
  const data: Session = await res.json()
  active(signal)
  requireData(data.project_id && data.project_binding_id && Number.isSafeInteger(data.generation) &&
    Array.isArray(data.projects) && matches(res.headers, data))
  return data
}
export async function sessionAction(action: 'project' | 'logout', current: Session, signal: AbortSignal, project?: string) {
  const res = await fetch('/session/' + action, {
    ...options, signal, method: 'POST', headers: { ...bindingHeaders(current),
      'Content-Type': 'application/json', 'X-CSRF-Token': current.csrf_token ?? '' },
    body: JSON.stringify({ project_id: project, expected_generation: current.generation })
  })
  active(signal)
  if (!res.ok) throw new ReadError(res.status, 'SESSION')
}
export async function sha256(bytes: ArrayBuffer) {
  return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)),
    n => n.toString(16).padStart(2, '0')).join('')
}
// Validators and representations live only within the authenticated session.
export type ReadCache = Map<string, {etag: string; data: unknown}>
export class Reader {
  constructor(readonly binding: Binding, readonly signal: AbortSignal, private cache: ReadCache, private materialSource?: string) {}
  private url(path: string, params: Record<string, string> = {}) {
    const query = new URLSearchParams(this.materialSource && path.startsWith('materials/') ?
      {...params, source_project:this.materialSource} : params).toString()
    return '/v1/p/' + segment(this.binding.project_id) + '/' + path + (query ? '?' + query : '')
  }
  materialPdf(params: Record<string, string>, page: number) {
    requireData(Number.isSafeInteger(page) && page > 0)
    return this.url('materials/source-pdf', params) + '#page=' + page
  }
  private async get(path: string, params: Record<string, string> = {}, etag?: string, optionalEndpoint = false) {
    const res = await fetch(this.url(path, params), {
      ...options, signal: this.signal, headers: { ...bindingHeaders(this.binding), ...(etag ? {'If-None-Match': etag} : {}) }
    })
    active(this.signal)
    if (res.status === 401) throw new ReadError(401, 'SESSION')
    // An older server or a gateway can reject an optional route before binding it.
    // Discard that response body. Partial or mismatched binding headers still invalidate the session.
    if (optionalEndpoint && [404, 503, 504].includes(res.status) &&
        !res.headers.has('X-Project-Binding-Id') && !res.headers.has('X-Binding-Generation'))
      throw new ReadError(res.status, 'ENDPOINT_UNAVAILABLE')
    if (!matches(res.headers, this.binding)) throw new ReadError(409, 'BINDING_CHANGED')
    if (res.status === 304 && etag) return res
    if (!res.ok) {
      const error = await res.json().catch(() => ({}))
      active(this.signal)
      throw new ReadError(res.status, error?.code ?? 'READ_FAILED')
    }
    return res
  }
  private async json<T>(path: string, params?: Record<string, string>): Promise<T> {
    const key = JSON.stringify([this.binding.project_binding_id, this.binding.generation, path, params])
    const cached = this.cache.get(key)
    const res = await this.get(path, params, cached?.etag)
    active(this.signal)
    if (res.status === 304) {
      requireData(cached && res.headers.get('ETag') === cached.etag)
      return cached.data as T
    }
    const data = await res.json()
    active(this.signal)
    if (data.project_binding_id !== this.binding.project_binding_id || data.generation !== this.binding.generation)
      throw new ReadError(409, 'BINDING_CHANGED')
    const etag = res.headers.get('ETag')
    this.cache.delete(key)
    if (etag && (!data.coverage || ['ready', 'partial', 'zero_match'].includes(data.coverage))) {
      if (this.cache.size >= 32) this.cache.delete(this.cache.keys().next().value!)
      this.cache.set(key, {etag, data})
    }
    return data
  }
  page(kind: 'reports' | 'results', previous?: Page) {
    return this.json<Page>(kind, previous ? { version: String(previous.server_version),
      snapshot_id: previous.snapshot_id, cursor: previous.next_cursor! } : {})
  }
  async requestWorkflowConfiguration(run:string, workflow:string) {
    const key = JSON.stringify(['workflow-request',this.binding.project_binding_id,this.binding.generation,run,workflow])
    const id = sessionStorage.getItem(key) || crypto.randomUUID()
    sessionStorage.setItem(key,id)
    const res = await fetch('/v1/p/'+segment(this.binding.project_id)+'/workflow-configuration', {
      ...options, signal:this.signal, method:'POST', headers:{...bindingHeaders(this.binding),
        'Content-Type':'application/json','X-Request-Id':id,'X-CSRF-Token':(this.binding as Session).csrf_token ?? ''},
      body:JSON.stringify({run_id:run,workflow_id:workflow})
    })
    if (!res.ok) throw new ReadError(res.status,'CONFIGURATION_FAILED')
    const receipt = await res.json()
    active(this.signal)
    requireData(receipt.status === 'queued' && receipt.workflow_id === workflow && receipt.run_id === run)
    sessionStorage.removeItem(key)
  }
  async requestMaterialIntake() {
    const key = JSON.stringify(['material-intake',this.binding.project_binding_id,this.binding.generation])
    const id = sessionStorage.getItem(key) || crypto.randomUUID()
    sessionStorage.setItem(key,id)
    const res = await fetch('/v1/p/'+segment(this.binding.project_id)+'/material-intake', {
      ...options, signal:this.signal, method:'POST', headers:{...bindingHeaders(this.binding),
        'Content-Type':'application/json','X-Request-Id':id,'X-CSRF-Token':(this.binding as Session).csrf_token ?? ''},
      body:'{}'
    })
    if (!res.ok) throw new ReadError(res.status,'MATERIAL_INTAKE_FAILED')
    const receipt = await res.json()
    active(this.signal)
    requireData(receipt.status === 'queued' && receipt.request_id === id)
    sessionStorage.removeItem(key)
  }
  async supplementCard(digest:string, note:string) {
    const res = await fetch('/v1/p/'+segment(this.binding.project_id)+'/card-supplements', {
      ...options, signal:this.signal, method:'POST', headers:{...bindingHeaders(this.binding),
        'Content-Type':'application/json','X-CSRF-Token':(this.binding as Session).csrf_token ?? ''},
      body:JSON.stringify({digest,note})
    })
    active(this.signal)
    if (!res.ok) throw new ReadError(res.status,'CARD_SUPPLEMENT_FAILED')
    const row = await res.json()
    requireData(row.candidate_id && ['pending_human','rejected','approved'].includes(row.review_state))
    return row.review_state as string
  }
  async decideCard(digest:string, outcome:'approved'|'rejected') {
    const res = await fetch('/v1/p/'+segment(this.binding.project_id)+'/card-review', {
      ...options, signal:this.signal, method:'POST', headers:{...bindingHeaders(this.binding),
        'Content-Type':'application/json','X-CSRF-Token':(this.binding as Session).csrf_token ?? ''},
      body:JSON.stringify({digest,outcome})
    })
    active(this.signal)
    if (!res.ok) throw new ReadError(res.status,'CARD_DECISION_FAILED')
    const receipt = await res.json()
    requireData(receipt.candidate_id === digest && receipt.outcome === outcome && receipt.id)
    return receipt.id as string
  }
  withSignal(signal: AbortSignal) { return new Reader(this.binding, signal, this.cache, this.materialSource) }
  forMaterialSource(project: string) {
    return new Reader(this.binding, this.signal, this.cache, project === this.binding.project_id ? undefined : project)
  }
  async documents() {
    const list = await this.json<DocumentList>('documents')
    requireData(Array.isArray(list.items) && list.items.every(item => typeof item?.path === 'string' &&
      /\.md$/i.test(item.path) && !/[\\:\x00-\x1f]/.test(item.path) &&
      item.path.split('/').every(part => part && part !== '.' && part !== '..')))
    if (list.reports !== undefined) {
      const ids = new Set(list.items.map(item => item.doc_id))
      requireData(Array.isArray(list.reports) && list.reports.every(r => r &&
        typeof r.label === 'string' && (r.kind === 'main' ? r.branch_id === null :
          r.kind === 'branch' && typeof r.branch_id === 'string') &&
        (r.availability === 'readable' ? typeof r.doc_id === 'string' && ids.has(r.doc_id) :
          ['missing','unbound'].includes(r.availability) && r.doc_id === null)))
    }
    return list
  }
  async document(path: string) {
    const resource = 'documents/' + path.split('/').map(encodeURIComponent).join('/')
    const body = await this.json<DocumentBody>(resource)
    requireData(body.path === path && typeof body.text === 'string')
    return body
  }
  // The catalog endpoints identify the binding in the response headers (checked by get).
  // Some projections also carry it in the JSON envelope.
  async catalog<T>(path: 'material-imports' | 'agents/summary' | 'workflows' | 'agents/claims' | 'agents/handoffs' | 'literature' | 'tools' | 'jobs' | 'materials' | 'knowledge/overview' | 'knowledge/items' | 'knowledge/search' | 'knowledge/recall' |
      `knowledge/items/${string}` | 'review' | 'review/history' | 'card-review' | 'card-instances', params?: Record<string,string>): Promise<T> {
    const res = await this.get(path, params, undefined, true)
    const data = await res.json()
    active(this.signal)
    requireData(data && typeof data === 'object' && !Array.isArray(data))
    if (('project_id' in data && data.project_id !== this.binding.project_id) ||
        ('project_binding_id' in data && data.project_binding_id !== this.binding.project_binding_id) ||
        ('generation' in data && data.generation !== this.binding.generation)) throw new ReadError(409, 'BINDING_CHANGED')
    return data
  }
  knowledgeItem<T>(id: string) { return this.catalog<T>(`knowledge/items/${segment(id)}`) }
  evidence() { return this.json<Evidence>('evidence/summary') }
  async metadata(id: string, version: number) {
    const meta = await this.json<Metadata>('artifacts/' + segment(id), {version: String(version)})
    requireData(meta.id === id && meta.version === version && /^[0-9a-f]{64}$/.test(meta.digest) &&
      Number.isSafeInteger(meta.size_bytes) && meta.size_bytes >= 0 && Array.isArray(meta.source_refs))
    return meta
  }
  async image(ref: FigureRef) {
    const meta = await this.metadata(ref.aid, ref.version)
    requireData(meta.media_type === 'image/png' && meta.size_bytes > 0 && meta.size_bytes <= 8 * 1024 * 1024)
    requireData((ref.digest === undefined || ref.digest === meta.digest) &&
      (ref.size_bytes === undefined || ref.size_bytes === meta.size_bytes))
    const res = await this.get('artifacts/' + segment(ref.aid) + '/content', {version: String(ref.version)})
    requireData(res.headers.get('Content-Type')?.split(';')[0] === 'image/png' &&
      res.headers.get('X-Artifact-Version') === String(ref.version) && res.headers.get('X-Artifact-Digest') === meta.digest)
    const bytes = await res.arrayBuffer()
    requireData(bytes.byteLength === meta.size_bytes && await sha256(bytes) === meta.digest)
    active(this.signal)
    return { blob: new Blob([bytes], {type: 'image/png'}), meta }
  }
}
export class DocumentRead {
  readonly pages: Page[] = []
  meta?: Metadata
  text = ''
  constructor(readonly reader: Reader, readonly kind: 'reports' | 'results') {}
  async next() {
    const previous = this.pages.at(-1)
    requireData(!previous || previous.next_cursor)
    const page = await this.reader.page(this.kind, previous)
    requireData(['ready','partial','denied','no_source','zero_match'].includes(page.coverage))
    if (['no_source','zero_match','denied'].includes(page.coverage)) {
      this.pages.length = 0
      this.meta = undefined
      this.text = ''
      this.pages.push({...page, items: [], next_cursor: null})
      return
    }
    if (!previous && Array.isArray(page.items) && page.items.length === 0) {
      requireData(page.next_cursor === null && Number.isSafeInteger(page.server_version) && page.server_version > 0 &&
        page.snapshot_id === page.digest && page.digest === await sha256(new ArrayBuffer(0)))
      active(this.reader.signal)
      this.pages.push(page)
      return
    }
    const item = page.items[0]
    requireData(page.items.length === 1 && item && typeof item.text === 'string' && Array.isArray(item.source_refs) &&
      Number.isSafeInteger(page.server_version) && page.server_version > 0 && page.snapshot_id === page.digest &&
      (page.next_cursor === null || (typeof page.next_cursor === 'string' && page.next_cursor.length > 0)))
    const meta = this.meta ?? await this.reader.metadata(item.id, page.server_version)
    if (meta.digest !== page.digest || meta.version !== page.server_version ||
      (previous && previous.ownership_version !== page.ownership_version)) throw new ReadError(409, 'STALE_READ')
    for (const ref of item.source_refs) {
      requireData(typeof ref === 'string' || (ref && typeof ref === 'object' &&
        (ref.version === undefined || ref.version === meta.version)))
    }
    const bytes = new TextEncoder().encode(item.text)
    requireData(item.id === meta.id && item.offset === (previous?.items[0].end_offset ?? 0) &&
      item.offset + bytes.length === item.end_offset && item.end_offset <= meta.size_bytes &&
      (page.next_cursor ? bytes.length > 0 && item.end_offset < meta.size_bytes : item.end_offset === meta.size_bytes) &&
      await sha256(bytes.buffer) === item.page_digest)
    const joined = this.text + item.text
    if (!page.next_cursor) requireData(await sha256(new TextEncoder().encode(joined).buffer) === meta.digest)
    active(this.reader.signal)
    this.text = joined
    this.meta = meta
    this.pages.push(page)
  }
}
