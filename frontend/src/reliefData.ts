import { number, type Cell } from './domain.ts'
import type { performancePoints } from './insights.ts'
import { footprint, type Ground } from './spatial.ts'

export const styles = {
    bubbles: 'Bubbles',
    stems: 'Stems',
    ridges: 'Ridges',
    columns: 'Columns',
} as const
export type Style = keyof typeof styles
export const modes = Object.keys(styles) as Style[]

function byCount(a: Cell, b: Cell) {
    return b.count - a.count || a.x - b.x || a.y - b.y
}

// Each source centre contributes to exactly one bin. Keep the map extent
// stable when the user changes the minimum count or selects a region.
function binGrid(points: Cell[], b: Ground) {
    const f = footprint(points[0])
    const w = b.x1 - b.x0,
        d = b.y1 - b.y0
    // Group whole adjacent grid cells. Splitting a 20-column grid into
    // 16 bins would alternate between one and two source columns, creating
    // a false pattern even when every source count is the same.
    const resolution = (span: number, step: number, cap: number) => {
        const n = Math.max(1, Math.round(span / step))
        if (n <= cap) return n
        for (let bins = cap; bins >= 6; bins--) {
            if (n % bins === 0) return bins
        }
        return Math.min(n, 32)
    }
    const nx = f ? resolution(w, f.x1 - f.x0, 12) : 16
    const ny = f ? resolution(d, f.y1 - f.y0, 20) : 12
    const dx = w / nx,
        dy = d / ny
    const bands = Array.from({ length: ny }, () => Array<Cell | undefined>(nx).fill(undefined))
    for (const p of points) {
        const i = Math.min(nx - 1, Math.floor((p.x - b.x0) / dx))
        const j = Math.min(ny - 1, Math.floor((p.y - b.y0) / dy))
        const x = b.x0 + dx * i,
            y = b.y0 + dy * j
        const bin = (bands[j][i] ??= {
            x: x + dx / 2,
            y: y + dy / 2,
            count: 0,
            raw: {
                aggregation:
                    'Sum of visible cell counts by centre. Upper edges excluded except at the map boundary.',
                x_min_cm: x,
                x_max_cm: x + dx,
                y_min_cm: y,
                y_max_cm: y + dy,
                source_cells: 0,
            },
        })
        bin.count += p.count
        bin.raw.count = bin.count
        bin.raw.source_cells = Number(bin.raw.source_cells) + 1
    }
    return { bands, dx, dy }
}

export function report(points: Cell[], b: Ground, style: Style) {
    const occupied = points.filter(
        (p) => p.count > 0 && p.x >= b.x0 && p.x <= b.x1 && p.y >= b.y0 && p.y <= b.y1,
    )
    if (!occupied.length) return
    const total = occupied.reduce((sum, p) => sum + p.count, 0)
    const bins = style === 'ridges' ? binGrid(occupied, b) : undefined
    const sorted = (bins ? bins.bands.flat().filter((p): p is Cell => !!p) : occupied).sort(byCount)
    const n = style === 'bubbles' ? 5 : style === 'stems' ? 4 : 0
    const sectors = n && sorted.length > n * n ? n : 0
    const used = new Set<number>()
    const marks = sectors
        ? sorted.filter((p) => {
              const col = Math.min(n - 1, Math.floor(((p.x - b.x0) / (b.x1 - b.x0)) * n))
              const row = Math.min(n - 1, Math.floor(((p.y - b.y0) / (b.y1 - b.y0)) * n))
              const key = row * n + col
              if (used.has(key)) return false
              used.add(key)
              return true
          })
        : sorted
    return {
        style,
        total,
        occupied: occupied.length,
        sectors,
        sorted,
        marks,
        peak: sorted[0],
        bins,
        topShare: sorted.slice(0, 3).reduce((sum, p) => sum + p.count, 0) / total,
    }
}
export type Report = NonNullable<ReturnType<typeof report>>

export type DepthSeries = Pick<Report, 'marks' | 'style' | 'peak'> & {
    bins?: Report['bins']
    axes?: { X: string; Y: string }
}

// Use the same games in both views. Missing assists are never treated as zero.
export function gameSeries(points: ReturnType<typeof performancePoints>) {
    if (points.length < 2) return
    const marks: Cell[] = []
    let max = 1
    for (const { game, kills, deaths } of points) {
        const assists = number(game.assists)
        if (assists == null || ![assists, kills, deaths].every((n) => Number.isSafeInteger(n) && n >= 0))
            return
        max = Math.max(max, deaths, assists)
        marks.push({ x: deaths, y: assists, count: kills, raw: game })
    }
    const peak = marks.reduce((a, p) => (p.count > a.count ? p : a))
    if (!peak.count) return
    const extent = Math.ceil(max / 5) * 5
    const b = { x0: 0, y0: 0, x1: extent, y1: extent, cx: extent / 2, cy: extent / 2 }
    const data: DepthSeries = { marks, peak, style: 'bubbles', axes: { X: 'Deaths', Y: 'Assists' } }
    return { b, data }
}
