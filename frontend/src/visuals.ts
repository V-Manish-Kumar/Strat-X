import { number, text, type Row } from './domain.ts'

// Always sort a copy. An unavailable value stays at the end in both directions.
export function orderedRows(data: Row[], field: string, desc = false) {
    return data.slice().sort((a, b) => {
        const x = a[field],
            y = b[field]
        const missing = (v: unknown) =>
            v == null || v === '' || (typeof v === 'number' && !Number.isFinite(v))
        if (missing(x) || missing(y)) return Number(missing(x)) - Number(missing(y))
        return (
            (desc ? -1 : 1) *
            (typeof x === 'number' && typeof y === 'number'
                ? x - y
                : text(x).localeCompare(text(y), 'en', { numeric: true }))
        )
    })
}

export function probability(value: unknown) {
    const n = number(value)
    return n != null && n >= 0 && n <= 1 ? n : undefined
}

export function peak(data: Row[], key: string) {
    return data.reduce((n, d) => Math.max(n, number(d[key]) ?? 0), 0)
}

export function counts(data: Row[], key: string) {
    const groups = new Map<string, number>()
    for (const x of data) {
        const name = text(x[key], 'Unknown')
        groups.set(name, (groups.get(name) ?? 0) + 1)
    }
    return [...groups.entries()].sort((a, b) => b[1] - a[1])
}

export function commonScope(a: Row, b: Row, keys: string[]) {
    return keys.flatMap((k) => {
        const x = number(a[k]),
            y = number(b[k])
        return x === undefined || y === undefined || x < 0 || y < 0
            ? []
            : [{ key: k, x, y, ceiling: Math.max(x, y) }]
    })
}

export function sliceGrid<T extends { count: number }>(points: T[], minimum: number) {
    const kept = points.filter((p) => p.count >= minimum)
    return { kept, total: kept.reduce((n, p) => n + p.count, 0) }
}
