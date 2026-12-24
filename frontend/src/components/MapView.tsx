import { resolveAsset } from '../media/catalog'
import { gridMatrix } from '../media/registry'
import { useMemo, useRef, useState } from 'react'
import { Maximize2, Minus, Plus, RotateCcw, Move, SquareDashed, Box, Map as FlatMap } from 'lucide-react'
import { cells, fmt, number, obj, projection, text, type Row, type Cell } from '../domain'
import { Dialog, Inspect, Notice, Table, useApp } from '../core'
import { sliceGrid } from '../visuals'
import { Relief } from './Relief'
import { modes, styles, type Style } from '../reliefData'
import './grid.css'
const palette = [
    'var(--heat-low,#20556b)',
    'var(--heat-mid,#147e93)',
    'var(--heat-high,#1cacc5)',
    'var(--plot-a)',
    'var(--heat-hot,#ffad67)',
    'var(--plot-b)',
]
export default function MapView({
    grid,
    kind,
    large = false,
    initialStyle = 'bubbles',
    startIn3D = false,
}: {
    grid: Row
    kind: string
    large?: boolean
    initialStyle?: Style
    startIn3D?: boolean
}) {
    const { inspect } = useApp()
    const [failed, fail] = useState('')
    const [hideBase, toggleBase] = useState(false)
    const minimap = resolveAsset({
        kind: 'minimap',
        id: grid.map_id,
        patch: grid.patch,
        source: grid.source_label,
        at: grid.observed_at,
    })
    const [full, open] = useState(false)
    const trigger = useRef<HTMLButtonElement>(null)
    function exit() {
        open(false)
        requestAnimationFrame(() => trigger.current?.focus({ preventScroll: true }))
    }
    const [relief, showRelief] = useState(startIn3D)
    const [style, setStyle] = useState(initialStyle)
    const [zoom, scale] = useState(1),
        [offset, move] = useState([0, 0]),
        [alpha, opacity] = useState(92),
        [minimum, setMinimum] = useState(0),
        [expanded, expand] = useState(false),
        [visible, toggle] = useState(true),
        [select, mode] = useState(false),
        [rect, box] = useState<number[]>(),
        [hover, point] = useState<Cell>(),
        [selected, focus] = useState<Cell>()
    const drag = useRef<number[] | undefined>(undefined)
    const bounds = obj(grid.bounds_cm),
        project = projection(bounds),
        all = useMemo(() => cells(grid.cells), [grid.cells]),
        max = useMemo(() => all.reduce((peak, p) => Math.max(peak, p.count), 0), [all])
    const { kept: points, total } = useMemo(() => sliceGrid(all, Math.min(minimum, max)), [all, max, minimum])
    if (!project || !all.length)
        return (
            <Notice>
                {text(grid.unavailable_reason) || 'No bounded observations available in this scope.'}
            </Notice>
        )
    const sx = project.x,
        sy = project.y,
        k = project.k
    const inspectRow = (p: Cell) => ({
        ...p.raw,
        map_id: grid.map_id,
        observation_category: kind,
        dataset_version: grid.dataset_commit_sha,
        source_label: grid.source_label,
        evidence_series_ids: grid.evidence_series_ids,
        effective_filters: grid.effective_filters,
        limitations: grid.limitations,
    })
    const filtered = rect
        ? points.filter(
              (p) =>
                  sx(p.x) >= rect[0] &&
                  sx(p.x) <= rect[0] + rect[2] &&
                  sy(p.y) >= rect[1] &&
                  sy(p.y) <= rect[1] + rect[3],
          )
        : points
    const active = hover ?? selected
    const selectedCount = rect ? filtered.reduce((n, p) => n + p.count, 0) : total
    const peak = filtered.reduce<Cell | undefined>(
        (best, x) => (!best || x.count > best.count ? x : best),
        undefined,
    )
    function reset() {
        showRelief(false)
        setStyle(initialStyle)
        scale(1)
        move([0, 0])
        box(undefined)
        focus(undefined)
        point(undefined)
        setMinimum(0)
        mode(false)
    }
    function adjust(n: number) {
        scale((z) => Math.min(5, Math.max(1, z + n)))
    }
    const xy = (e: React.PointerEvent<SVGSVGElement>) => {
        const ctm = e.currentTarget.getScreenCTM()
        if (!ctm) return [0, 0]
        const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(ctm.inverse())
        return [p.x, p.y]
    }
    const translate = (x: number, y: number) => [
        (x - 360 - offset[0]) / zoom + 360,
        (y - 230 - offset[1]) / zoom + 230,
    ]
    const transform =
        minimap?.calibration && minimap.url !== failed ? gridMatrix(minimap.calibration, project) : undefined
    const content = (
        <div className={'map-view' + (large || full ? ' full' : '') + (full ? ' grid-focus' : '')}>
            <div className="row tools">
                <button
                    type="button"
                    aria-pressed={relief}
                    onClick={() => {
                        showRelief(!relief)
                        mode(false)
                        point(undefined)
                    }}
                >
                    {relief ? <FlatMap /> : <Box />}
                    {relief ? '2D grid' : '3D counts'}
                </button>
                {!relief && (
                    <>
                        <button aria-label="Zoom in" disabled={zoom >= 5} onClick={() => adjust(0.5)}>
                            <Plus />
                        </button>
                        <button aria-label="Zoom out" disabled={zoom <= 1} onClick={() => adjust(-0.5)}>
                            <Minus />
                        </button>
                        <button title="Fit to bounds" onClick={reset}>
                            <RotateCcw /> Reset
                        </button>
                        <button
                            aria-pressed={select}
                            onClick={() => {
                                mode(!select)
                                box(undefined)
                            }}
                        >
                            {select ? <Move /> : <SquareDashed />}
                            {select ? 'Pan' : 'Select region'}
                        </button>
                        <small>{zoom}×</small>
                        <button
                            disabled={!peak || !visible}
                            onClick={() => {
                                if (!peak) return
                                focus(peak)
                                move([(360 - sx(peak.x)) * zoom, (230 - sy(peak.y)) * zoom])
                            }}
                        >
                            Center peak
                        </button>
                    </>
                )}
                {relief && (
                    <>
                        <div className="style-switch" role="group" aria-label="3D plot style">
                            {modes.map((m) => (
                                <button
                                    key={m}
                                    type="button"
                                    aria-pressed={style === m}
                                    onClick={() => {
                                        setStyle(m)
                                        focus(undefined)
                                    }}
                                >
                                    {styles[m]}
                                </button>
                            ))}
                        </div>
                        <button onClick={reset}>
                            <RotateCcw /> Reset
                        </button>
                    </>
                )}
                {!full && (
                    <button
                        ref={trigger}
                        className="icon grid-expand"
                        title="Expand grid"
                        aria-label="Expand grid"
                        onClick={() => open(true)}
                    >
                        <Maximize2 />
                    </button>
                )}
            </div>
            {relief ? (
                visible ? (
                    <Relief
                        key={style}
                        style={style}
                        kind={kind}
                        grid={grid}
                        points={filtered}
                        inspect={(p) => {
                            if (style !== 'ridges') focus(p)
                            inspect(kind + (style === 'ridges' ? ' · grouped bin' : ''), inspectRow(p))
                        }}
                    />
                ) : (
                    <Notice>Layer hidden.</Notice>
                )
            ) : (
                <svg
                    viewBox="0 0 720 460"
                    role="img"
                    aria-label={
                        kind +
                        ' density, X right, Y up. Arrow keys pan. ' +
                        (full ? 'Escape closes the grid.' : 'Escape resets.') +
                        ' Table follows.'
                    }
                    className={select ? 'selecting' : ''}
                    tabIndex={0}
                    onKeyDown={(e) => {
                        const delta: Record<string, number[]> = {
                            ArrowLeft: [20, 0],
                            ArrowUp: [0, 20],
                            ArrowRight: [-20, 0],
                            ArrowDown: [0, -20],
                        }
                        if (delta[e.key]) {
                            e.preventDefault()
                            move(offset.map((n, i) => n + delta[e.key][i]))
                        }
                        if (e.key === 'Escape' && !full) reset()
                    }}
                    onPointerDown={(e) => {
                        const [x, y] = xy(e)
                        drag.current = [x, y, ...offset]
                        e.currentTarget.setPointerCapture(e.pointerId)
                    }}
                    onPointerMove={(e) => {
                        if (!drag.current) return
                        const [ox, oy, u, v] = drag.current,
                            [x, y] = xy(e)
                        if (select) {
                            const [a, b] = translate(ox, oy),
                                [c, d] = translate(x, y)
                            box([Math.min(a, c), Math.min(b, d), Math.abs(c - a), Math.abs(d - b)])
                        } else move([u + x - ox, v + y - oy])
                    }}
                    onPointerCancel={() => {
                        drag.current = undefined
                    }}
                    onPointerUp={(e) => {
                        const [x, y] = xy(e),
                            start = drag.current
                        drag.current = undefined
                        if (!start || !visible || select || Math.hypot(x - start[0], y - start[1]) > 5) return
                        const [a, b] = translate(x, y),
                            nearest = points.reduce((p, t) =>
                                Math.hypot(a - sx(p.x), b - sy(p.y)) < Math.hypot(a - sx(t.x), b - sy(t.y))
                                    ? p
                                    : t,
                            )
                        if (Math.hypot(a - sx(nearest.x), b - sy(nearest.y)) < 20) {
                            focus(nearest)
                            inspect(kind, inspectRow(nearest))
                        }
                    }}
                >
                    <g
                        transform={`translate(${360 + offset[0]} ${230 + offset[1]}) scale(${zoom}) translate(-360 -230)`}
                    >
                        {transform && !hideBase && (
                            <image
                                href={minimap?.url}
                                width="1"
                                height="1"
                                preserveAspectRatio="none"
                                transform={'matrix(' + transform.join(' ') + ')'}
                                opacity=".72"
                                pointerEvents="none"
                                onError={() => fail(minimap?.url ?? '')}
                            />
                        )}
                        {Array.from({ length: 11 }, (_, i) => (
                            <path
                                key={i}
                                d={`M${50 + 62 * i} 35v390 M50 ${35 + 39 * i}h620`}
                                stroke="var(--map-grid,#1c3144)"
                                strokeWidth=".8"
                            />
                        ))}
                        {visible && (
                            <g opacity={alpha / 100}>
                                {points.map((p, i) => {
                                    const w = (Number(p.raw.x_max_cm) - Number(p.raw.x_min_cm)) * k,
                                        h = (Number(p.raw.y_max_cm) - Number(p.raw.y_min_cm)) * k
                                    const c = {
                                        fill: palette[
                                            Math.min(5, Math.floor(Math.sqrt(p.count / (max || 1)) * 6))
                                        ],
                                        stroke: active === p ? 'var(--ink)' : 'var(--plot-bg)',
                                        strokeWidth: active === p ? 2 : 0.8,
                                        onPointerEnter: () => point(p),
                                        onPointerLeave: () => point(undefined),
                                    }
                                    return (
                                        <g key={i} transform={`translate(${sx(p.x)} ${sy(p.y)})`}>
                                            <title>
                                                {p.count} observations at {fmt(p.x)}, {fmt(p.y)} cm
                                            </title>
                                            {w && h ? (
                                                <rect {...c} width={w} height={h} x={-w / 2} y={-h / 2} />
                                            ) : (
                                                <circle {...c} r={3 + 6 * Math.sqrt(p.count / (max || 1))} />
                                            )}
                                        </g>
                                    )
                                })}
                            </g>
                        )}
                        {active && visible && (
                            <path
                                className="crosshair"
                                d={'M50 ' + sy(active.y) + 'H670 M' + sx(active.x) + ' 35V425'}
                                stroke="var(--ink)"
                                strokeDasharray="3 5"
                                opacity=".7"
                                vectorEffect="non-scaling-stroke"
                                pointerEvents="none"
                            />
                        )}
                        {rect && (
                            <rect
                                x={rect[0]}
                                y={rect[1]}
                                width={rect[2]}
                                height={rect[3]}
                                fill="var(--plot-band)"
                                stroke="var(--ink)"
                            />
                        )}
                    </g>
                    {visible && hover && !drag.current && (
                        <g
                            className="grid-tip"
                            pointerEvents="none"
                            aria-hidden="true"
                            transform={
                                'translate(' +
                                ((sx(hover.x) - 360) * zoom + 360 + offset[0] < 360 ? 440 : 40) +
                                ' 28)'
                            }
                        >
                            <rect width="240" height="60" rx="3" stroke="var(--plot-a)" fill="var(--panel)" />
                            <text x="12" y="24" fill="var(--ink)" fontSize="17" fontWeight="600">
                                {fmt(hover.count)} observations
                            </text>
                            <text x="12" y="47" fill="var(--muted)" fontSize="15">
                                X {fmt(hover.x)} / Y {fmt(hover.y)} cm
                            </text>
                        </g>
                    )}
                    <g fill="var(--muted)" fontSize="14">
                        <text x="10" y="20">
                            +Y ↑
                        </text>
                        <text x="606" y="450">
                            +X → cm
                        </text>
                    </g>
                </svg>
            )}
            <div className="legend">
                <label>
                    <input
                        type="checkbox"
                        checked={visible}
                        onChange={(e) => {
                            point(undefined)
                            toggle(e.target.checked)
                        }}
                    />
                    {kind}
                </label>
                {max > 0 && (
                    <label>
                        Minimum · {fmt(minimum)}
                        <input
                            aria-label="Minimum observations per cell"
                            type="range"
                            min={0}
                            max={max}
                            step={1}
                            value={minimum}
                            onChange={(e) => {
                                point(undefined)
                                focus(undefined)
                                setMinimum(+e.target.value)
                            }}
                        />
                    </label>
                )}
                {!relief && (
                    <label>
                        Opacity
                        <input
                            aria-label="Layer opacity"
                            type="range"
                            min="10"
                            max="100"
                            value={alpha}
                            onChange={(e) => opacity(+e.target.value)}
                        />
                    </label>
                )}
            </div>
            <div className="legend">
                {relief ? (
                    <span>
                        {style === 'columns'
                            ? 'Coral marks the highest count'
                            : style === 'ridges'
                              ? 'Height sums counts by cell centre'
                              : style === 'bubbles'
                                ? 'Height and bubble area show count'
                                : 'Height shows count'}
                    </span>
                ) : (
                    <span>
                        Low{' '}
                        {palette.map((color, i) => (
                            <i
                                key={color}
                                title={
                                    'From ' +
                                    fmt(Math.ceil(max * (i / palette.length) ** 2)) +
                                    ' observations'
                                }
                                style={{ background: color }}
                            />
                        ))}{' '}
                        {max} peak
                    </span>
                )}
                <small>
                    {rect ? 'In selection · ' : ''}
                    {fmt(selectedCount)} observations · {filtered.length} cells
                </small>
            </div>
            <p className="coordinate">
                {active && visible && filtered.includes(active)
                    ? `X ${fmt(active.x)} / Y ${fmt(active.y)} cm · ${active.count} observations`
                    : transform && !hideBase
                      ? 'Empty cells indicate missing observations.'
                      : 'Coordinate grid only. Empty cells indicate missing observations.'}
            </p>
            {!relief &&
                (transform ? (
                    <label>
                        <input
                            type="checkbox"
                            checked={!hideBase}
                            onChange={(e) => toggleBase(!e.target.checked)}
                        />{' '}
                        Verified layout · {minimap?.attribution} · {text(grid.patch)}
                    </label>
                ) : (
                    <small>
                        No verified map calibration for this scope. Positions are shown in centimetres.
                    </small>
                ))}
            <details open={expanded} onToggle={(event) => expand(event.currentTarget.open)}>
                <summary>
                    {relief
                        ? 'Cell data · original counts'
                        : 'Cell data · raw counts, square-root color scale'}
                </summary>
                {expanded && (
                    <Table
                        key={minimum}
                        caption={kind}
                        sort={{ 'X (cm)': 'x', 'Y (cm)': 'y', Count: 'count' }}
                        data={filtered.map((p) => ({ ...inspectRow(p), x: p.x, y: p.y, count: p.count }))}
                        cols={[
                            ['X (cm)', 'x'],
                            ['Y (cm)', 'y'],
                            ['Count', 'count'],
                            ['Evidence', (x) => <Inspect row={x} />],
                        ]}
                    />
                )}
            </details>
            {grid.grid_size != null && (
                <small>
                    {fmt(grid.grid_size)} × {fmt(grid.grid_size)} grid ·{' '}
                </small>
            )}
            <small>
                {number(grid.out_of_bounds_excluded) != null
                    ? fmt(grid.out_of_bounds_excluded) + ' outside bounds · '
                    : ''}
                X {fmt(bounds.min_x)} to {fmt(bounds.max_x)} · Y {fmt(bounds.min_y)} to {fmt(bounds.max_y)} cm
            </small>
            {(number(grid.low_rate_1hz_count ?? grid.low_rate_1hz_included) ?? 0) > 0 && (
                <p>
                    {fmt(grid.low_rate_1hz_count ?? grid.low_rate_1hz_included)} low-rate observations (1 Hz).
                    Interpret positions with care.
                </p>
            )}
        </div>
    )
    return full ? (
        <Dialog title={kind + ' · observation grid'} close={exit}>
            {content}
        </Dialog>
    ) : (
        content
    )
}
