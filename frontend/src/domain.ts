export type Row = Record<string, unknown>
export const obj = (v: unknown): Row =>
    v !== null && typeof v === 'object' && !Array.isArray(v) ? (v as Row) : {}
export const list = (v: unknown): unknown[] => (Array.isArray(v) ? v : [])
export const rows = (v: unknown): Row[] =>
    list(v)
        .map(obj)
        .filter((x) => Object.keys(x).length > 0)
export const strings = (v: unknown) => list(v).filter((s): s is string => typeof s === 'string')
export const text = (x: unknown, empty = '') =>
    typeof x === 'string' || typeof x === 'number' ? String(x) : empty
export const number = (n: unknown) => (typeof n === 'number' && Number.isFinite(n) ? n : undefined)
export const label = (s: unknown) =>
    text(s)
        .replace(/[_-]/g, ' ')
        .toLowerCase()
        .replace(/\b[a-z]/g, (c) => c.toUpperCase())
export const fmt = (v: unknown) =>
    number(v)?.toLocaleString('en-US', { maximumFractionDigits: 3 }) ?? text(v, '—')
export const pct = (v: unknown) =>
    typeof v === 'number' && Number.isFinite(v) ? (100 * v).toFixed(1) + '%' : '—'
export const date = (d: unknown, time = false) => {
    const v = new Date(text(d).replace(/^(\d{4}-\d\d-\d\d) /, '$1T'))
    return isNaN(v.valueOf())
        ? '—'
        : v.toLocaleString('en-GB', {
              day: '2-digit',
              month: 'short',
              year: 'numeric',
              ...(time ? { hour: '2-digit', minute: '2-digit', second: '2-digit' } : {}),
          })
}
export const id = (v: unknown) => encodeURIComponent(text(v))
export const done = (s: unknown) =>
    [
        'SUCCEEDED',
        'PARTIALLY_SUCCEEDED',
        'FAILED',
        'CANCELLED',
        'REJECTED',
        'COMPLETED',
        'PARTIAL',
        'TIMED_OUT',
    ].includes(text(s))
export type Params = Record<string, string | number | boolean | null | undefined>
export function query(values: Params) {
    const q = new URLSearchParams()
    for (const [key, v] of Object.entries(values))
        if (v !== undefined && v !== null && v !== '') q.set(key, String(v))
    return q.size ? '?' + q.toString() : ''
}
export function destination(path: string) {
    return /^\/[a-zA-Z0-9_-]+(\/[a-zA-Z0-9_:%.-]+)?(\?[^\\\r\n]*)?$/.test(path) &&
        !path.startsWith('/login') &&
        !path.startsWith('/register')
        ? path
        : '/dashboard'
}
export function fileName(name: string, fmt: 'markdown' | 'json' | 'csv') {
    return (
        (name
            .replace(/[^a-zA-Z0-9_-]+/g, '-')
            .slice(0, 65)
            .replace(/^-+|-+$/g, '') || 'scouting-report') +
        '.' +
        (fmt === 'markdown' ? 'md' : fmt)
    )
}
export function safeLink(v: string) {
    try {
        const u = new URL(v)
        return u.protocol === 'https:' && !u.username && !u.password ? u.href : undefined
    } catch {
        return
    }
}
export function validRange(from: string, to: string) {
    return !(from && to && from > to)
}
export function scope(p: URLSearchParams) {
    const team = p.get('team') || '',
        map = p.get('map') || '',
        side = p.get('side') || '',
        period = p.get('last') || ''
    const invalid =
        (side && !['ATTACK', 'DEFENCE'].includes(side)) ||
        (period && !/^(?:[1-9]|[1-9]\d|1\d\d|200)$/.test(period)) ||
        [team, map].some((v) => v && !/^[\w.-]{1,80}$/.test(v))
    return { team, map, side, period, invalid: Boolean(invalid) }
}
export type RunEvent = {
    seq_id: number
    workflow_id: string
    event_type: string
    summary: string
    agent_id?: string
    timestamp?: string
    progress?: Row
}
export function eventsFor(run: string, old: RunEvent[], incoming: unknown[]) {
    const unique = new Map(old.filter((e) => e.workflow_id === run).map((e) => [e.seq_id, e]))
    for (const raw of incoming) {
        const e = obj(raw)
        if (
            e.workflow_id === run &&
            typeof e.seq_id === 'number' &&
            Number.isSafeInteger(e.seq_id) &&
            e.seq_id > 0 &&
            typeof e.event_type === 'string' &&
            typeof e.summary === 'string'
        )
            unique.set(e.seq_id, e as RunEvent)
    }
    return [...unique.values()].sort((a, b) => a.seq_id - b.seq_id)
}
export function splitStream(input: string) {
    const chunks = input.replace(/\r\n/g, '\n').split('\n\n')
    const rest = chunks.pop() ?? ''
    const records = chunks.flatMap((block) => {
        const data = block
            .split('\n')
            .filter((l) => l.startsWith('data:'))
            .map((l) => l.slice(5).trim())
            .join('\n')
        if (!data) return []
        try {
            return [JSON.parse(data) as unknown]
        } catch {
            throw Error('Unreadable workflow event')
        }
    })
    return { records, rest }
}
export type Cell = { x: number; y: number; count: number; raw: Row }
export function cells(input: unknown): Cell[] {
    return rows(input).flatMap((raw) => {
        const center = (a: unknown, b: unknown) =>
            typeof a === 'number' && typeof b === 'number' ? (a + b) / 2 : undefined
        const x = number(raw.center_cm_x) ?? center(raw.x_min_cm, raw.x_max_cm),
            y = number(raw.center_cm_y) ?? center(raw.y_min_cm, raw.y_max_cm),
            count = number(raw.count ?? raw.cast_count ?? raw.observation_count)
        return x === undefined ||
            y === undefined ||
            !Number.isFinite(x) ||
            !Number.isFinite(y) ||
            count === undefined ||
            !Number.isSafeInteger(count) ||
            count < 0
            ? []
            : [{ x, y, count, raw }]
    })
}
export function projection(b: Row) {
    const [l, r, t, bottom] = [b.min_x, b.max_x, b.max_y, b.min_y].map(number)
    if (
        l === undefined ||
        r === undefined ||
        t === undefined ||
        bottom === undefined ||
        l >= r ||
        t <= bottom
    )
        return
    const k = Math.min(620 / (r - l), 390 / (t - bottom))
    return {
        x: (v: number) => 360 + (v - (r + l) / 2) * k,
        y: (v: number) => 230 - (v - (t + bottom) / 2) * k,
        k,
    }
}
export function selectedEvents(events: Row[], mode: string) {
    return mode ? events.filter((x) => x.event_type === mode) : events
}
export function advance(index: number, total: number, step = 1) {
    return Math.max(0, Math.min(total - 1, index + step))
}
export const contextUrl = (path: string, team = '', map = '', extra: Params = {}) =>
    path + query({ team, map, ...extra })
