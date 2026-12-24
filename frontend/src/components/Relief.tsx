import { useTheme } from '../theme'
import { useLayoutEffect, useMemo, useRef, useState } from 'react'
import { Crosshair, Diamond, RotateCw, ScanSearch } from 'lucide-react'
import { fmt, obj, pct, type Cell, type Row } from '../domain'
import { ground, type Ground } from '../spatial'
import { report, styles, type DepthSeries, type Style } from '../reliefData'
import { Notice, Table } from '../core'
import { width, height, paint, pick, type Pick } from './reliefCanvas'
import './relief.css'

const pitch = Math.PI * 0.218
function coordinates(cell: Cell) {
    return 'X ' + fmt(cell.x) + '  Y ' + fmt(cell.y) + ' cm'
}

export function DepthPlot({
    b,
    data,
    label,
    selected,
    onPick,
    onHover,
    describe,
}: {
    b: Ground
    data: DepthSeries
    label: string
    selected?: Cell
    onPick: (p: Cell) => void
    onHover?: (p: Cell | undefined) => void
    describe: (p: Cell) => string
}) {
    const theme = useTheme()
    const canvas = useRef<HTMLCanvasElement>(null)
    const hits = useRef<Pick[]>([])
    const camera = useRef({ angle: pitch, rise: 0 })
    const [turn, rotate] = useState(0)
    const [over, setOver] = useState<Cell>()
    const highlight = over && data.marks.includes(over) ? over : selected
    function hover(p: Cell | undefined) {
        setOver(p)
        onHover?.(p)
    }
    useLayoutEffect(() => {
        const el = canvas.current,
            ctx = el?.getContext('2d')
        if (!el || !ctx) return
        const root = document.documentElement,
            media = matchMedia('(prefers-reduced-motion: reduce)')
        const to = pitch + (turn * Math.PI) / 2
        const start = camera.current
        const begin = performance.now()
        let raf = 0
        const frame = (fraction: number) => {
            const t = 1 - (1 - fraction) ** 3
            const angle = start.angle + (to - start.angle) * t,
                rise = start.rise + (1 - start.rise) * t
            camera.current = { angle, rise }
            ctx.setTransform(2, 0, 0, 2, 0, 0)
            hits.current = paint(ctx, b, data, angle, rise, highlight, theme)
            ctx.resetTransform()
        }
        const finish = () => {
            cancelAnimationFrame(raf)
            frame(1)
        }
        const tick = (time: number) => {
            const progress = Math.min(1, Math.max(0, (time - begin) / (start.rise < 1 ? 440 : 300)))
            frame(progress)
            if (progress < 1) raf = requestAnimationFrame(tick)
        }
        if (
            (start.angle === to && start.rise === 1) ||
            media.matches ||
            root.dataset.motion === 'yes' ||
            root.dataset.input === 'keyboard' ||
            data.marks.length > 700
        )
            finish()
        else {
            raf = requestAnimationFrame(tick)
            media.addEventListener('change', finish)
            document.addEventListener('keydown', finish, { once: true })
        }
        return () => {
            cancelAnimationFrame(raf)
            media.removeEventListener('change', finish)
            document.removeEventListener('keydown', finish)
        }
    }, [turn, b, data, highlight, theme])
    const hit = (e: React.PointerEvent<HTMLCanvasElement> | React.MouseEvent<HTMLCanvasElement>) => {
        const target = e.currentTarget,
            rect = target.getBoundingClientRect(),
            ctx = target.getContext('2d')
        if (ctx)
            return pick(
                ctx,
                hits.current,
                ((e.clientX - rect.left) * width) / rect.width,
                ((e.clientY - rect.top) * height) / rect.height,
            )
    }
    return (
        <div className="relief-plane">
            <canvas
                width={width * 2}
                height={height * 2}
                ref={canvas}
                role="img"
                aria-label={label}
                onPointerMove={(e) => {
                    if (e.pointerType === 'mouse' && camera.current.rise === 1) hover(hit(e))
                }}
                onPointerLeave={() => hover(undefined)}
                onClick={(e) => {
                    const p = hit(e)
                    if (p) onPick(p)
                }}
            />
            <button
                type="button"
                className="turn icon"
                title="Rotate grid 90 degrees"
                aria-label="Rotate grid 90 degrees"
                onClick={() => rotate((n) => n + 1)}
            >
                <RotateCw />
            </button>
            {over && highlight && (
                <div className="relief-tip" aria-hidden="true">
                    {describe(highlight)}
                </div>
            )}
        </div>
    )
}
export function Relief({
    grid,
    points,
    kind,
    inspect,
    style,
    summary,
}: {
    grid: Row
    points: Cell[]
    kind: string
    inspect: (p: Cell) => void
    style: Style
    summary?: string
}) {
    const [choice, select] = useState<Cell>()
    const [over, hover] = useState<Cell>()
    const [table, showTable] = useState(false)
    const b = useMemo(() => ground(obj(grid.bounds_cm)), [grid.bounds_cm])
    const data = useMemo(() => b && report(points, b, style), [points, b, style])
    const focus = over ?? choice
    const highlight = focus && data?.marks.includes(focus) ? focus : undefined
    if (!b || !data) return <Notice>No positive counts with coordinate bounds for this selection.</Notice>
    const { peak, marks, bins, sorted, occupied, total, topShare } = data
    const active = highlight ?? peak
    const unit = bins ? 'bin' : 'cell'
    const count = fmt(occupied) + (occupied === 1 ? ' occupied cell' : ' occupied cells')
    const sample = bins
        ? bins.bands[0].length + ' × ' + bins.bands.length + ' bins'
        : data.sectors
          ? data.sectors + ' × ' + data.sectors + ' sector peaks'
          : count
    const describe =
        style === 'bubbles'
            ? 'Height and area show count.'
            : bins
              ? 'Height sums cells by centre within each bin.'
              : 'Height shows count.'
    const open = (p: Cell) => {
        select(p)
        inspect(p)
    }
    return (
        <div className="relief" data-style={style}>
            <DepthPlot
                b={b}
                data={data}
                selected={highlight}
                onHover={hover}
                onPick={open}
                describe={(p) => coordinates(p) + ' · ' + fmt(p.count)}
                label={
                    kind +
                    '. ' +
                    styles[style] +
                    '. ' +
                    describe +
                    ' ' +
                    sample +
                    '. Peak ' +
                    fmt(peak.count) +
                    ' at ' +
                    coordinates(peak) +
                    '. ' +
                    (summary ? 'Open the grid for all values.' : 'Data table follows.')
                }
            />
            {summary ? (
                <>
                    <div className="relief-summary">
                        <div>
                            <span>
                                <Diamond />
                                {bins ? 'Top 3 share' : summary}
                            </span>
                            <strong>{bins ? pct(topShare) : fmt(total)}</strong>
                            <small>{sample}</small>
                        </div>
                        <div>
                            <span>
                                <Crosshair />
                                Peak {unit}
                            </span>
                            <strong>{fmt(peak.count)}</strong>
                            <small>
                                <b>{pct(peak.count / total)}</b> of total
                            </small>
                        </div>
                    </div>
                    <table className="relief-ranks">
                        <caption className="sr">
                            {kind} · highest {unit} counts by centre in cm
                            {data.sectors ? ' · one peak per occupied sector' : ''}
                        </caption>
                        <tbody>
                            {marks.slice(0, 3).map((p, i) => (
                                <tr key={i} data-active={highlight === p || undefined}>
                                    <th scope="row">
                                        <button
                                            type="button"
                                            onMouseEnter={() => hover(p)}
                                            onMouseLeave={() => hover(undefined)}
                                            onFocus={() => select(p)}
                                            onBlur={() => select(undefined)}
                                            onClick={() => open(p)}
                                            aria-label={
                                                'Inspect ' +
                                                unit +
                                                ' ' +
                                                (i + 1) +
                                                ' at ' +
                                                coordinates(p) +
                                                ', ' +
                                                fmt(p.count) +
                                                ' observations'
                                            }
                                        >
                                            <span>0{i + 1}</span>
                                            {coordinates(p)}
                                        </button>
                                    </th>
                                    <td>{fmt(p.count)}</td>
                                </tr>
                            ))}
                        </tbody>
                    </table>
                </>
            ) : null}
            {!summary && marks.length > 1 && (
                <label className="relief-scrub">
                    <span>
                        {bins ? 'Bin' : 'Cell'} {marks.indexOf(active) + 1} of {marks.length}
                    </span>
                    <input
                        type="range"
                        aria-label="Inspect plotted marks"
                        min={0}
                        max={marks.length - 1}
                        value={marks.indexOf(active)}
                        aria-valuetext={coordinates(active) + ' · ' + fmt(active.count) + ' observations'}
                        onChange={(e) => {
                            hover(undefined)
                            select(marks[Number(e.target.value)])
                        }}
                    />
                </label>
            )}
            <div className="relief-caption">
                <span>
                    {summary
                        ? bins
                            ? 'Grouped by centre'
                            : style === 'bubbles'
                              ? 'Height and size show count'
                              : 'Height shows count'
                        : highlight
                          ? coordinates(highlight)
                          : sample}
                </span>
                <button type="button" onClick={() => open(active)}>
                    <ScanSearch />
                    {active === peak ? 'Peak' : bins ? 'Bin' : 'Cell'} · {fmt(active.count)}
                </button>
            </div>
            {!summary && data.sectors > 0 && (
                <small>Showing the busiest cell in each occupied sector. Totals include all cells.</small>
            )}
            {!summary && bins && (
                <details onToggle={(e) => showTable(e.currentTarget.open)}>
                    <summary>
                        Grouped counts · {fmt(sorted.length)} occupied {sorted.length === 1 ? 'bin' : 'bins'}
                    </summary>
                    <p>
                        Each bin sums visible observations by cell centre. Curves connect counts for
                        readability. Empty bins contain no selected observations.
                    </p>
                    {table && (
                        <Table
                            caption={kind + ' · grouped counts'}
                            data={sorted.map((p) => ({ ...p.raw, x: p.x, y: p.y }))}
                            cols={[
                                ['X (cm)', 'x'],
                                ['Y (cm)', 'y'],
                                ['Source cells', 'source_cells'],
                                ['Count', 'count'],
                            ]}
                            sort={{ 'X (cm)': 'x', 'Y (cm)': 'y', Count: 'count' }}
                        />
                    )}
                </details>
            )}
        </div>
    )
}
