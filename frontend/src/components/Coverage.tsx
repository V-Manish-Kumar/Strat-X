import { MapThumbnail } from './EntityAvatar'
import { useTheme } from '../theme'
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { ArrowUpRight, Maximize2 } from 'lucide-react'
import { Link, Loading, Notice, Panel, State, useApp, useData } from '../core'
import { cells, contextUrl, fmt, label, obj, pct, text, type Row } from '../domain'
import { shares } from '../spatial'
import Chart from './Chart'
import { Relief } from './Relief'
import './coverage.css'

const colors = [
    '#53eaf1',
    '#4eafcd',
    '#577da8',
    '#85739e',
    '#bc607b',
    '#ff5668',
    '#e89564',
    '#f3c07a',
    '#9bb984',
    '#67cca8',
    '#62a499',
    '#8191d7',
]
const dayColors = [
    '#007b87',
    '#186196',
    '#335585',
    '#68518f',
    '#9c4168',
    '#c72341',
    '#b4511b',
    '#996213',
    '#517836',
    '#167554',
    '#357579',
    '#555cbb',
]
const circle = Math.PI * 2
type Segment = ReturnType<typeof shares>[number]
function Dial({
    slices,
    index,
    select,
    children,
}: {
    slices: Segment[]
    index: number
    select: (n: number) => void
    children: React.ReactNode
}) {
    const theme = useTheme()
    const palette = theme === 'light' ? dayColors : colors
    const canvas = useRef<HTMLCanvasElement>(null)
    const [hover, setHover] = useState(-1)
    const focus = hover < 0 ? index : hover
    const pointer = (e: React.PointerEvent<HTMLCanvasElement> | React.MouseEvent<HTMLCanvasElement>) => {
        const rect = e.currentTarget.getBoundingClientRect()
        const x = (e.clientX - rect.left) / rect.width - 0.5,
            y = (e.clientY - rect.top) / rect.height - 0.5
        const r = Math.hypot(x, y)
        if (r < 0.26 || r > 0.48) return -1
        const position = (Math.atan2(x, -y) / circle + 1) % 1
        return slices.findIndex((s) => s.start <= position && position < s.end)
    }
    useLayoutEffect(() => {
        const ctx = canvas.current?.getContext('2d')
        if (!ctx) return
        ctx.setTransform(2.5, 0, 0, 2.5, 275, 275)
        ctx.clearRect(-110, -110, 220, 220)
        const arc = (r: number, start: number, end: number, stroke: string, width: number) => {
            ctx.lineWidth = width
            ctx.strokeStyle = stroke
            ctx.beginPath()
            ctx.arc(0, 0, r, (start - 0.25) * circle, (end - 0.25) * circle)
            ctx.stroke()
        }
        const contrast = theme === 'contrast'
        const line = contrast ? '#b6bfce' : theme === 'light' ? '#91a5ba' : '#405163'
        for (let i = 0; i < 100; i++) {
            const t = (i * circle) / 100,
                l = i % 5 === 0 ? 105 : 101
            ctx.strokeStyle = i % 5 === 0 ? (theme === 'light' ? '#506981' : '#95a2b1') : line
            ctx.beginPath()
            ctx.lineWidth = 1
            ctx.moveTo(Math.sin(t) * 97, -Math.cos(t) * 97)
            ctx.lineTo(Math.sin(t) * l, -Math.cos(t) * l)
            ctx.stroke()
        }
        arc(79, 0, 1, theme === 'light' ? '#dae3ec' : '#253344', 16)
        arc(60, 0, 1, line, 0.6)
        slices.forEach(({ start, end }, i) => {
            if (start === end) return
            const pad = slices.length === 1 ? 0 : Math.min(0.003, (end - start) / 5)
            arc(
                79,
                start + pad,
                end - pad,
                palette[i % palette.length],
                i === index ? 26 : i === focus ? 22 : 17,
            )
            if (i === index) arc(56, start, end, contrast ? '#fff' : palette[i % palette.length], 2)
            if (i === focus && hover >= 0) arc(94, start, end, theme === 'light' ? '#152a40' : 'white', 1.5)
        })
    }, [focus, index, slices, hover, theme, palette])
    return (
        <div className="chart coverage-dial">
            <canvas
                ref={canvas}
                aria-hidden="true"
                width="550"
                height="550"
                onPointerMove={(e) => setHover(pointer(e))}
                onPointerLeave={() => setHover(-1)}
                onClick={(e) => {
                    const n = pointer(e)
                    if (n >= 0) select(n)
                }}
            />
            {children}
        </div>
    )
}

function useGrid(map: string, settled: string, layer: 'utility' | 'operator') {
    const { caps } = useApp()
    const casts = layer === 'utility'
    const blocked = [
        'historical_data',
        'spatial_visualization',
        casts ? 'utility_intelligence' : 'operator_profiling',
    ]
        .map((k) => obj(caps[k]))
        .find((v) => /^(BLOCKED|UNAVAILABLE|REQUIRES_CONFIGURATION|DISABLED)/.test(text(v.status)))
    const q = useData(
        map && !blocked && map === settled ? (casts ? '/utility/heatmap' : '/operator/heatmap') : undefined,
        {
            map_id: map,
            cell_size_cm: 500,
        },
    )
    const grid = obj(q.data.grid_response)
    const points = useMemo(() => cells(grid.cells), [grid.cells])
    const mismatch =
        [q.data.map_id, grid.map_id].some((id) => id != null && text(id) !== map) ||
        q.data.observation_category !== (casts ? 'ACTIVATION_ORIGIN' : 'FREEZE_TIME_POSSESSION')
    return { q, grid, points, mismatch, blocked }
}

function Activity({ map, name }: { map: string; name: string }) {
    const { inspect } = useApp()
    // Avoid triggering two spatial queries for every intermediate slider position.
    const [settled, setSettled] = useState(map)
    useEffect(() => {
        if (settled === map) return
        const timer = window.setTimeout(() => setSettled(map), 160)
        return () => window.clearTimeout(timer)
    }, [settled, map])
    const utility = useGrid(map, settled, 'utility')
    const equipment = useGrid(map, settled, 'operator')
    if (!map) return <Notice>Choose a map with recorded games to inspect positions.</Notice>
    const cards = [
        {
            style: 'bubbles',
            title: 'Activation origins',
            context: 'Ability casts',
            link: 'Open grid',
            evidence: 'Activation origin',
            summary: 'Activations',
        },
        {
            style: 'stems',
            title: 'Freeze-time positions',
            context: 'All equipment',
            link: 'Open freeze-time grid',
            evidence: 'Freeze-time possession',
            summary: 'Possessions',
        },
        {
            style: 'ridges',
            title: 'Cast density',
            context: 'Grouped activations',
            link: 'Open grouped grid',
            evidence: 'Activation bin',
            summary: 'Activations',
        },
    ] as const
    return (
        <div
            className="spatial-reports"
            role="region"
            aria-label={'Spatial reports for ' + name + ' across all teams'}
        >
            {cards.map(({ style, title, context, link, evidence, summary }) => {
                const stems = style === 'stems'
                const { q, grid, points, mismatch, blocked } = stems ? equipment : utility
                const path = contextUrl(
                    '/maps',
                    '',
                    map,
                    stems ? { layer: 'operator' } : style === 'ridges' ? { view: 'ridges' } : {},
                )
                return (
                    <section
                        className={'spatial-card ' + (style === 'bubbles' ? 'activity-field' : '')}
                        key={style}
                    >
                        <header>
                            <div>
                                <h2>{title}</h2>
                                <span>
                                    {name} · {context}
                                </span>
                            </div>
                            <Link to={path} aria-label={link} title={link}>
                                <ArrowUpRight />
                                <span className="sr">{link}</span>
                            </Link>
                        </header>
                        {blocked ? (
                            <Notice>{text(blocked.reason, 'Spatial data unavailable.')}</Notice>
                        ) : settled !== map || q.loading ? (
                            <Loading chart />
                        ) : (
                            <State q={q}>
                                {mismatch ? (
                                    <Notice>
                                        No matching{' '}
                                        {stems ? 'possession' : style === 'ridges' ? 'density' : 'activation'}{' '}
                                        grid for {name}.
                                    </Notice>
                                ) : !points.length ? (
                                    <Notice>
                                        {text(grid.unavailable_reason, 'No observations for this map.')}
                                    </Notice>
                                ) : (
                                    <Relief
                                        key={map}
                                        grid={grid}
                                        points={points}
                                        kind={title + ' on ' + name}
                                        style={style}
                                        summary={summary}
                                        inspect={(cell) =>
                                            inspect(evidence, {
                                                ...cell.raw,
                                                map_id: map,
                                                observation_category: q.data.observation_category,
                                                source_label: grid.source_label,
                                                dataset_version:
                                                    grid.dataset_commit_sha ?? grid.dataset_version,
                                                effective_filters: grid.effective_filters,
                                                evidence_series_ids: grid.evidence_series_ids,
                                                limitations: grid.limitations,
                                            })
                                        }
                                    />
                                )}
                            </State>
                        )}
                    </section>
                )
            })}
        </div>
    )
}

export default function Coverage({ maps }: { maps: Row[] }) {
    const palette = useTheme() === 'light' ? dayColors : colors
    const [index, select] = useState(0)
    const names = maps.map((m) => label(m.name) || text(m.map_id))
    const counts = maps.map((m) => Number(m.games_played))
    const total = counts.reduce((sum, n) => sum + n, 0)
    const slices = shares(counts)
    const active = Math.min(index, maps.length - 1)
    const map = text(maps[active]?.map_id)
    const entries = useRef<HTMLDivElement>(null)
    useEffect(() => {
        const parent = entries.current
        const target = parent?.querySelectorAll('tr')[active]
        if (!parent || !target) return
        if (target.offsetTop < parent.scrollTop) parent.scrollTop = target.offsetTop
        else if (target.offsetTop + target.offsetHeight > parent.scrollTop + parent.clientHeight)
            parent.scrollTop = target.offsetTop + target.offsetHeight - parent.clientHeight
    }, [active])
    return (
        <div className="coverage-layout">
            <Panel
                className="coverage-panel"
                title="Map coverage"
                action={
                    <Link to="/maps">
                        Explore maps <ArrowUpRight />
                    </Link>
                }
            >
                <Chart
                    unit="Games played"
                    values={names.map((name, i) => [name, counts[i]])}
                    links={maps.map((m) => contextUrl('/maps', '', text(m.map_id)))}
                    preview={{
                        index: active,
                        select,
                        render: (expand) => (
                            <div className="plot coverage">
                                <div className="plot-context">Games played by map · All teams</div>
                                <div className="coverage-body">
                                    <Dial slices={slices} index={active} select={select}>
                                        <div className="dial-core" aria-live="polite">
                                            <strong>{pct(slices[active].fraction)}</strong>
                                            <span>{names[active]}</span>
                                        </div>
                                    </Dial>
                                    <div className="map-choices" ref={entries}>
                                        <table aria-label="Games played by map">
                                            <tbody>
                                                {names.map((name, i) => (
                                                    <tr key={text(maps[i].map_id) || name}>
                                                        <th scope="row">
                                                            <button
                                                                type="button"
                                                                aria-pressed={active === i}
                                                                onClick={() => select(i)}
                                                            >
                                                                <i
                                                                    style={{
                                                                        backgroundColor:
                                                                            palette[i % palette.length],
                                                                    }}
                                                                />
                                                                <MapThumbnail
                                                                    id={maps[i].map_id}
                                                                    name={name}
                                                                />
                                                                <span>{name}</span>
                                                            </button>
                                                        </th>
                                                        <td>{fmt(counts[i])}</td>
                                                    </tr>
                                                ))}
                                            </tbody>
                                        </table>
                                    </div>
                                </div>
                                <div className="coverage-footer">
                                    <span>
                                        {fmt(counts[active])} of {fmt(total)} games
                                    </span>
                                    {maps.length > 1 && (
                                        <input
                                            type="range"
                                            className="cursor"
                                            aria-label="Inspect Games played"
                                            aria-valuetext={names[active]}
                                            value={active}
                                            min={0}
                                            max={maps.length - 1}
                                            onChange={(e) => select(Number(e.target.value))}
                                        />
                                    )}
                                    <button type="button" title="Expand chart" onClick={expand}>
                                        <Maximize2 />
                                        Bar chart
                                    </button>
                                </div>
                            </div>
                        ),
                    }}
                />
            </Panel>
            <Activity map={map} name={names[active]} />
        </div>
    )
}
