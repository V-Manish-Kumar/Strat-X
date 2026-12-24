import { number, type Cell, type Row } from './domain.ts'

// Keep the measured aspect ratio on the ground plane. Screen depth increases
// towards the viewer. Height has a separate linear scale in observations.
export function ground(bounds: Row) {
    const x0 = number(bounds.min_x),
        x1 = number(bounds.max_x),
        y0 = number(bounds.min_y),
        y1 = number(bounds.max_y)
    if (x0 == null || x1 == null || y0 == null || y1 == null || x1 <= x0 || y1 <= y0) return
    return { x0, x1, y0, y1, cx: (x0 + x1) / 2, cy: (y0 + y1) / 2 }
}
export type Ground = NonNullable<ReturnType<typeof ground>>
export type XY = [number, number]
export function viewPlane(b: Ground, angle: number, frame = { x: 270, y: 149, width: 492, depth: 161 }) {
    const s = Math.sin(angle),
        c = Math.cos(angle),
        w = b.x1 - b.x0,
        d = b.y1 - b.y0
    const span = w * Math.abs(c) + d * Math.abs(s)
    const depth = w * Math.abs(s) + d * Math.abs(c)
    const scale = Math.min(frame.width / span, frame.depth / (0.37 * depth))
    return (x: number, y: number, z = 0): XY => [
        frame.x + ((x - b.cx) * c + (y - b.cy) * s) * scale,
        frame.y + ((x - b.cx) * s - (y - b.cy) * c) * scale * 0.37 - z,
    ]
}
export function footprint(p: Cell) {
    const x0 = number(p.raw.x_min_cm),
        y0 = number(p.raw.y_min_cm),
        x1 = number(p.raw.x_max_cm),
        y1 = number(p.raw.y_max_cm)
    if (x0 == null || x1 == null || y0 == null || y1 == null || x1 <= x0 || y1 <= y0) return
    return { x0, x1, y0, y1 }
}

export function shares(counts: number[]) {
    const total = counts.reduce((t, n) => t + n, 0)
    let sum = 0
    return counts.map((n) => {
        const start = total ? sum / total : 0
        sum += n
        return { start, end: total ? sum / total : 0, fraction: total ? n / total : undefined }
    })
}
