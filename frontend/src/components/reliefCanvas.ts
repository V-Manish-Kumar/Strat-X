import type { Theme } from '../theme'
import type { Cell } from '../domain'
import type { Report, DepthSeries } from '../reliefData'
import { footprint, viewPlane, type Ground, type XY } from '../spatial'

export const width = 440,
    height = 326
const frame = { x: 232, y: 222, width: 367, depth: 141 }
const plotHeight = 127
type Context = CanvasRenderingContext2D
type Project = ReturnType<typeof viewPlane>
export type Pick = { path: Path2D; cell: Cell; ridge?: { x: number; cell: Cell }[] }
const compact = new Intl.NumberFormat('en', { notation: 'compact', maximumFractionDigits: 1 })
const tick = (n: number) => (Math.abs(n) >= 10000 ? compact.format(n) : String(Math.round(n)))
function line(points: XY[], close = false) {
    const path = new Path2D()
    for (const [i, p] of points.entries()) {
        if (i === 0) path.moveTo(...p)
        else path.lineTo(...p)
    }
    if (close) path.closePath()
    return path
}
function face(ctx: CanvasRenderingContext2D, points: XY[], color: string, edge: string) {
    const shape = line(points, true)
    ctx.fillStyle = color
    ctx.fill(shape)
    ctx.strokeStyle = edge
    ctx.stroke(shape)
    return shape
}

function dot(x: number, y: number, r: number) {
    const p = new Path2D()
    p.arc(x, y, r, 0, 2 * Math.PI)
    return p
}

function glow(ctx: Context, x: number, y: number, r: number, color: string, alpha = '40') {
    const haze = ctx.createRadialGradient(x, y, 0, x, y, r)
    haze.addColorStop(0, color + alpha)
    haze.addColorStop(1, color + '00')
    ctx.fillStyle = haze
    ctx.fillRect(x - r, y - r, 2 * r, 2 * r)
}

function axes(
    ctx: Context,
    b: Ground,
    project: Project,
    peak: number,
    theme: Theme,
    labels: DepthSeries['axes'],
) {
    const contrast = theme === 'contrast',
        light = theme === 'light'
    const [nearX, farX] = project(b.x0, b.cy)[1] > project(b.x1, b.cy)[1] ? [b.x0, b.x1] : [b.x1, b.x0]
    const [nearY, farY] = project(b.cx, b.y0)[1] > project(b.cx, b.y1)[1] ? [b.y0, b.y1] : [b.y1, b.y0]
    const corner = project(nearX, nearY)
    const left = [project(nearX, farY), project(farX, nearY)].sort((a, b) => a[0] - b[0])[0]
    const grid = new Path2D()
    const ticks = Math.min(peak, 4)
    ctx.textAlign = 'right'
    ctx.textBaseline = 'middle'
    ctx.fillStyle = light ? '#192f49' : contrast ? '#fff' : '#d4dbe4'
    ctx.font = '600 14px Consolas, monospace'
    for (let i = 0; i <= ticks; i++) {
        const n = Math.round((i * peak) / ticks)
        const z = (plotHeight * n) / peak
        grid.addPath(line([project(nearX, farY, z), project(farX, farY, z), project(farX, nearY, z)]))
        ctx.fillText(tick(n), left[0] - 7, left[1] - z, Math.max(28, left[0] - 8))
    }
    for (let i = 0; i <= 5; i++) {
        const x = nearX + ((farX - nearX) * i) / 5,
            y = nearY + ((farY - nearY) * i) / 5
        grid.addPath(line([project(x, nearY), project(x, farY), project(x, farY, plotHeight)]))
        grid.addPath(line([project(nearX, y), project(farX, y), project(farX, y, plotHeight)]))
    }
    ctx.lineWidth = contrast ? 1.35 : 0.95
    ctx.strokeStyle = light ? '#738aa577' : contrast ? '#94abba' : '#afc1c74d'
    ctx.stroke(grid)
    ctx.textAlign = 'center'
    for (const axis of ['X', 'Y'] as const) {
        for (const t of [0.2, 0.5, 0.8]) {
            const x = axis === 'X' ? nearX + (farX - nearX) * t : nearX
            const y = axis === 'Y' ? nearY + (farY - nearY) * t : nearY
            const p = project(x, y)
            const space = Math.abs(corner[0] - p[0]) / t
            if (space < 117 && t !== 0.5) continue
            if (space < 40) continue
            const isTitle = t === 0.5
            ctx.fillStyle = light
                ? isTitle
                    ? '#10223a'
                    : '#334961'
                : isTitle
                  ? '#ffffff'
                  : contrast
                    ? '#f4fbff'
                    : '#c5cfdb'
            ctx.fillText(
                isTitle ? (labels?.[axis] ?? axis + ' cm') : tick(axis === 'X' ? x : y),
                p[0] + (p[0] > corner[0] ? 7 : -7),
                p[1] + (isTitle ? 24 : 15),
                Math.max(35, space * (isTitle ? 0.43 : 0.31)),
            )
        }
    }
}

// Radius varies with the square root of count so projected disc area
// is proportional to observations. Colour follows the same count scale.
const daylight = ['#087fbb', '#5842bf', '#a22bb4', '#3a842a', '#d0144b', '#d75d09']
const spectrum = ['#78d9ff', '#9254ff', '#d558ff', '#7ed961', '#ff375f', '#ff9237']
function orb(ctx: Context, x: number, y: number, r: number, color: string, contrast: boolean) {
    const path = dot(x, y, r)
    if (!contrast) glow(ctx, x, y, 2.2 * r, color, '46')
    const fill = ctx.createRadialGradient(x - r * 0.38, y - r * 0.55, r * 0.03, x, y, r * 1.1)
    fill.addColorStop(0, '#ffffff')
    fill.addColorStop(0.17, color)
    fill.addColorStop(0.58, color + 'd4')
    fill.addColorStop(0.94, color + 'a4')
    fill.addColorStop(1, '#ffffffa0')
    ctx.fillStyle = fill
    ctx.fill(path)
    const shade = ctx.createLinearGradient(x, y - r, x, y + r)
    shade.addColorStop(0, '#ffffff35')
    shade.addColorStop(0.45, '#00000b00')
    shade.addColorStop(0.85, '#08001064')
    shade.addColorStop(1, color + '35')
    ctx.fillStyle = shade
    ctx.fill(path)
    ctx.strokeStyle = contrast ? '#fff' : color
    ctx.lineWidth = 1.3
    ctx.stroke(path)
    return path
}

function spike(ctx: Context, x: number, y: number, h: number, theme: Theme) {
    const contrast = theme === 'contrast'
    const mint = theme === 'light' ? '#007854' : contrast ? '#86ffde' : '#0bffab'
    if (theme === 'light') glow(ctx, x, y, 30, mint, '36')
    else if (!contrast) {
        glow(ctx, x, y + h * 0.4, 84, '#00ff87', '11')
        glow(ctx, x, y, 28, '#00ff90', '79')
    }
    ctx.strokeStyle = mint
    ctx.lineWidth = contrast ? 2 : 1.45
    ctx.stroke(
        line([
            [x, y + h],
            [x, y],
        ]),
    )
    ctx.fillStyle = mint
    ctx.fill(dot(x, y, 7.5))
    ctx.fill(dot(x, y + h, 2))
    if (contrast) {
        ctx.strokeStyle = '#fff'
        ctx.stroke(dot(x, y, 8))
    }
    const path = dot(x, y, 11)
    path.rect(x - 4, y, 8, h)
    return path
}

function drawRidges(
    ctx: Context,
    b: Ground,
    project: Project,
    bins: NonNullable<Report['bins']>,
    heightOf: (n: number) => number,
    contrast: boolean,
) {
    const { bands, dx, dy } = bins
    const hits: Pick[] = []
    const order = bands
        .map((row, j) => ({ row, y: b.y0 + (j + 0.5) * dy, j }))
        .sort((a, z) => project(b.cx, a.y)[1] - project(b.cx, z.y)[1])
    for (const { row, y, j } of order) {
        const ridge: { x: number; cell: Cell }[] = []
        const path = new Path2D()
        const start = project(b.x0, y)
        path.moveTo(...start)
        // Monotone Hermite slopes flatten at peaks and troughs. Only
        // the contour is interpolated, inspection uses measured bins.
        const zAt = (i: number) => heightOf(row[i]?.count ?? 0)
        const tangent = (i: number) => {
            if (!row[i]) return 0
            const before = zAt(i) - zAt(i - 1),
                after = zAt(i + 1) - zAt(i)
            return before * after <= 0 ? 0 : (2 * before * after) / (before + after) / dx
        }
        let prevX = b.x0,
            prevZ = 0
        for (let i = 0; i <= row.length; i++) {
            const cell = row[i]
            const x = i === row.length ? b.x1 : b.x0 + (i + 0.5) * dx
            const z = cell ? heightOf(cell.count) : 0
            const handle = (x - prevX) / 3
            const end = project(x, y, z)
            // Do not leave heavy baseline strokes across unoccupied stretches.
            if (!cell && !row[i - 1]) path.moveTo(...end)
            else
                path.bezierCurveTo(
                    ...project(prevX + handle, y, prevZ + tangent(i - 1) * handle),
                    ...project(x - handle, y, z - tangent(i) * handle),
                    ...end,
                )
            if (cell) ridge.push({ x: end[0], cell })
            prevX = x
            prevZ = z
        }
        if (!ridge.length) continue
        const hue = 258 - (75 * j) / Math.max(bands.length - 1, 1)
        const center = project(b.cx, y)
        const fill = ctx.createLinearGradient(0, center[1] - plotHeight, 0, center[1] + 5)
        fill.addColorStop(0, '#28ff99')
        fill.addColorStop(0.38, '#12e1bc')
        fill.addColorStop(0.7, 'hsl(' + (hue - 16) + ' 95% 56%)')
        fill.addColorStop(1, 'hsl(' + hue + ' 94% 42%)')
        ctx.fillStyle = fill
        ctx.fill(path)
        ctx.strokeStyle = contrast ? '#fff' : '#00070d'
        ctx.lineJoin = 'round'
        ctx.lineWidth = contrast ? 1.5 : 1.9
        ctx.stroke(path)
        hits.push({ path, cell: ridge[0].cell, ridge })
    }
    return hits
}

function columns(
    ctx: Context,
    project: Project,
    order: Cell[],
    heightOf: (count: number) => number,
    peak: Cell,
    selected: Cell | undefined,
    contrast: boolean,
) {
    const hits: Pick[] = []
    ctx.lineWidth = contrast ? 0.92 : 0.58
    for (const cell of order) {
        const f = footprint(cell),
            h = heightOf(cell.count),
            hot = cell.count === peak.count
        const outline = contrast ? '#030508' : '#0a1823'
        const bright = hot ? '#ff5d72' : contrast ? '#63f5ff' : '#46e5ed'
        const left = hot ? '#923148' : '#13657c',
            right = hot ? '#cf405b' : '#179eaf'
        if (!f) {
            // A measured centre without edges gets a stem, never an invented cell footprint.
            const [x, y] = project(cell.x, cell.y, h)
            const path = new Path2D()
            path.arc(x, y, 3, 0, Math.PI * 2)
            ctx.fillStyle = bright
            ctx.strokeStyle = bright
            ctx.stroke(
                line([
                    [x, y],
                    [x, y + h],
                ]),
            )
            ctx.fill(path)
            hits.push({ path, cell })
            continue
        }
        const corners = [project(f.x0, f.y0), project(f.x1, f.y0), project(f.x1, f.y1), project(f.x0, f.y1)]
        const top = corners.map(([x, y]): XY => [x, y - h])
        const shape = new Path2D()
        for (let j = 0; j < 4; j++) {
            const k = (j + 1) % 4
            if (corners[j][0] >= corners[k][0]) continue
            const side = corners[j][1] > corners[k][1] ? left : right
            shape.addPath(face(ctx, [top[j], top[k], corners[k], corners[j]], side, outline))
        }
        shape.addPath(face(ctx, top, bright, cell === selected ? '#fff' : outline))
        hits.push({ path: shape, cell })
    }
    return hits
}

export function paint(
    ctx: Context,
    b: Ground,
    data: DepthSeries,
    angle: number,
    rise: number,
    selected: Cell | undefined,
    theme: Theme,
) {
    const contrast = theme === 'contrast',
        light = theme === 'light'
    const project = viewPlane(b, angle, frame)
    const { marks, bins, style, peak } = data
    const heightOf = (n: number) => (n / peak.count) * plotHeight * rise
    ctx.clearRect(0, 0, width, height)
    if (theme === 'dark' && style !== 'columns')
        glow(
            ctx,
            232,
            152,
            188,
            style === 'bubbles' ? '#7734ff' : '#00ff84',
            style === 'ridges' ? '27' : '13',
        )
    axes(ctx, b, project, peak.count, theme, data.axes)
    const order = marks.slice().sort((a, z) => project(a.x, a.y)[1] - project(z.x, z.y)[1])
    let hits: Pick[] = []
    if (bins) hits = drawRidges(ctx, b, project, bins, heightOf, contrast)
    else if (style === 'columns') hits = columns(ctx, project, order, heightOf, peak, selected, contrast)
    else {
        for (const cell of order) {
            const ratio = cell.count / peak.count
            const h = heightOf(cell.count)
            const [x, y] = project(cell.x, cell.y, h)
            const path =
                style === 'stems'
                    ? spike(ctx, x, y, h, theme)
                    : orb(
                          ctx,
                          x,
                          y,
                          Math.max(3, Math.sqrt(ratio) * 32),
                          (light ? daylight : spectrum)[Math.min(5, Math.floor(6 * Math.sqrt(ratio)))],
                          contrast,
                      )
            hits.push({ path, cell })
        }
    }
    if (selected) {
        const [x, y] = project(selected.x, selected.y, heightOf(selected.count))
        ctx.lineWidth = 2
        ctx.strokeStyle = light ? '#10213a' : '#fff'
        ctx.stroke(
            dot(
                x,
                y,
                style === 'bubbles' ? Math.max(5, Math.sqrt(selected.count / peak.count) * 32) + 3 : 11,
            ),
        )
        ctx.fillStyle = light ? '#10213a' : '#ffffff'
        ctx.fill(dot(x, y, 3))
    }
    return hits
}

export function pick(ctx: Context, hits: Pick[], x: number, y: number) {
    for (let i = hits.length - 1; i >= 0; i--) {
        const { path, cell, ridge } = hits[i]
        if (!ctx.isPointInPath(path, x, y)) continue
        if (!ridge) return cell
        return ridge.reduce((a, c) => (Math.abs(c.x - x) < Math.abs(a.x - x) ? c : a)).cell
    }
}
