import { useTheme } from '../theme'
import { useEffect, useLayoutEffect, useRef, useState, useId, useMemo } from 'react'
import {
    Chart as Plot,
    BarController,
    BarElement,
    LinearScale,
    CategoryScale,
    LineController,
    LineElement,
    PointElement,
    Filler,
    type Plugin,
} from 'chart.js'
import { useAnimate } from 'framer-motion/mini'
import { ArrowUpRight, ChevronLeft, ChevronRight, Maximize2, ZoomIn, ZoomOut } from 'lucide-react'
import { fmt } from '../domain'
import { Dialog, Link, TableRegion } from '../core'
import './charts.css'

Plot.register(
    BarController,
    BarElement,
    LinearScale,
    CategoryScale,
    LineController,
    LineElement,
    PointElement,
    Filler,
)
type Value = number | null
type Series = [string, Value][]
type Props = {
    values: Series
    unit: string
    second?: { label: string; values: Value[] }
    line?: boolean
    percent?: boolean
    links?: string[]
    preview?: {
        index: number
        select: (next: number) => void
        render: (expand: () => void) => React.ReactNode
    }
}

function render(v: Value, percent: boolean) {
    return v == null ? '—' : percent ? v.toFixed(1) + '%' : fmt(v)
}

export default function Chart(props: Props) {
    const [full, expand] = useState(false)
    const [hidden, hide] = useState(-1)
    const [local, setLocal] = useState(0)
    const cursor = props.preview?.index ?? local,
        setCursor = props.preview?.select ?? setLocal
    const [zoom, zoomTo] = useState(false)
    const controls = { hidden, hide, cursor, setCursor, zoom, zoomTo }
    if (!props.values.some(([, n], i) => n != null || props.second?.values[i] != null))
        return <p role="status">No measurements for this scope.</p>
    return (
        <>
            {props.preview ? (
                props.preview.render(() => expand(true))
            ) : (
                <PlotView {...props} {...controls} expand={() => expand(true)} />
            )}
            {full && (
                <Dialog
                    title={props.unit + (props.second ? ' / ' + props.second.label : '')}
                    close={() => expand(false)}
                >
                    <PlotView {...props} {...controls} />
                </Dialog>
            )}
        </>
    )
}

function PlotView({
    values,
    unit,
    second,
    percent = false,
    line = false,
    links,
    expand,
    cursor,
    setCursor,
    hidden,
    hide,
    zoom,
    zoomTo,
}: Props & {
    expand?: () => void
    cursor: number
    setCursor: (v: number) => void
    hidden: number
    hide: (v: number) => void
    zoom: boolean
    zoomTo: (v: boolean) => void
}) {
    const theme = useTheme()
    const canvas = useRef<HTMLCanvasElement>(null)
    const [scope, animate] = useAnimate<HTMLDivElement>()
    const instance = useRef<Plot<'bar' | 'line', Value[]> | null>(null)
    const horizontal = percent && values.length === 1
    const [hover, setHover] = useState<number>()
    const index = Math.min(cursor, values.length - 1)
    const windowed = zoom && values.length > 6
    const start = windowed ? Math.min(values.length - 6, Math.max(0, index - 2)) : 0
    const end = windowed ? start + 5 : values.length - 1
    const active = Math.max(0, Math.min(hover ?? index, values.length - 1))
    const focus = useRef(0)
    const hint = useId()
    // API records are bounded categories. Keep the canvas alive across unrelated shell renders.
    const key = JSON.stringify({ values, second })
    const stable = useMemo(() => JSON.parse(key) as Pick<Props, 'values' | 'second'>, [key])
    useLayoutEffect(() => {
        const el = canvas.current!
        const style = getComputedStyle(el)
        const token = (s: string) => style.getPropertyValue('--' + s).trim()
        const [a, b, muted, grid, band] = ['plot-a', 'plot-b', 'muted', 'plot-grid', 'plot-band'].map(token)
        const { values, second } = stable
        const ink = token('ink')
        const font = { family: token('mono'), size: parseInt(token('tick')) }
        const guide: Plugin<'bar' | 'line'> = {
            id: 'categoryGuide',
            beforeDatasetsDraw({ ctx, scales, chartArea: area }) {
                if (horizontal) return
                const x = scales.x.getPixelForValue(focus.current),
                    width = area.width / (scales.x.max - scales.x.min + 1)
                if (!Number.isFinite(x)) return
                ctx.save()
                ctx.fillStyle = band
                ctx.fillRect(x - width / 2, area.top, width, area.height)
                ctx.setLineDash([3, 4])
                ctx.strokeStyle = muted
                ctx.beginPath()
                ctx.moveTo(x, area.top)
                ctx.lineTo(x, area.bottom)
                ctx.stroke()
                ctx.restore()
            },
            afterDatasetsDraw(chart) {
                // Only draw permanent labels when they fit in their category.
                const { min, max } = chart.scales.x
                const step = chart.chartArea.width / (max - min + 1)
                if (horizontal || line || second || step < 52) return
                const { ctx } = chart
                ctx.save()
                ctx.textAlign = 'center'
                ctx.font = font.size + 'px ' + font.family
                chart.getDatasetMeta(0).data.forEach((mark, i) => {
                    const value = render(values[i][1], percent)
                    if (i < min || i > max || ctx.measureText(value).width > step - 6) return
                    ctx.fillStyle = ink
                    ctx.fillText(value, mark.x, mark.y - 8)
                })
                ctx.restore()
            },
        }
        // Each trace reuses a gradient until the chart area changes. Keep
        // high contrast mode solid and align every fill with the value axis.
        const colorRamp = (color: string, alternate: boolean) => {
            if (theme === 'contrast') return line ? 'transparent' : color
            let fill: CanvasGradient | undefined,
                lastSize = ''
            return ({ chart }: { chart: Plot }) => {
                const area = chart.chartArea
                if (!area) return color
                const { top, bottom, left, right } = area
                const size = [left, top, right, bottom, chart.currentDevicePixelRatio].join('/')
                if (!fill || lastSize !== size) {
                    lastSize = size
                    fill = horizontal
                        ? chart.ctx.createLinearGradient(right, 0, left, 0)
                        : chart.ctx.createLinearGradient(0, top, 0, bottom)
                    if (line) {
                        fill.addColorStop(0, color + '65')
                        fill.addColorStop(1, color + '03')
                    } else {
                        fill.addColorStop(
                            0,
                            theme === 'light'
                                ? alternate
                                    ? '#cb365a'
                                    : '#008574'
                                : alternate
                                  ? '#ff9681'
                                  : '#40ffba',
                        )
                        fill.addColorStop(0.42, color)
                        fill.addColorStop(
                            1,
                            theme === 'light'
                                ? alternate
                                    ? '#922459'
                                    : '#2859aa'
                                : alternate
                                  ? '#a04072'
                                  : '#4769c9',
                        )
                    }
                }
                return fill
            }
        }
        const series = (label: string, data: Value[], color: string, alternate = false) => ({
            label,
            data,
            borderColor: color,
            backgroundColor: line && alternate ? color : colorRamp(color, alternate),
            fill: line && !alternate ? ('origin' as const) : false,
            pointBackgroundColor: color,
            pointBorderColor: token('plot-bg'),
            pointBorderWidth: 1.5,
            hoverBorderColor: ink,
            hoverBorderWidth: 2,
            borderWidth: line ? 2.5 : 0,
            pointRadius: 4,
            pointHoverRadius: 6,
            pointStyle: alternate ? ('rectRot' as const) : ('circle' as const),
            borderDash: alternate && line ? [5, 4] : undefined,
            borderRadius: 5,
            categoryPercentage: 0.72,
            maxBarThickness: 44,
            spanGaps: false,
        })
        const chart = new Plot<'bar' | 'line', Value[]>(el, {
            type: line ? 'line' : 'bar',
            plugins: [guide],
            data: {
                labels: values.map(([name]) => name),
                datasets: [
                    series(
                        unit,
                        values.map(([, v]) => v),
                        a,
                    ),
                    ...(second ? [series(second.label, second.values, b, true)] : []),
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                animation: false,
                indexAxis: horizontal ? 'y' : 'x',
                layout: { padding: { top: horizontal ? 0 : 18, right: 6 } },
                interaction: { mode: 'index', intersect: false, axis: 'x' },
                events: horizontal ? [] : ['mousemove', 'mouseout', 'click', 'touchstart'],
                onHover: (e) => {
                    if (e.type === 'mousemove' && e.x != null) setHover(chart.scales.x.getValueForPixel(e.x))
                },
                onClick: (e) => {
                    if (e.x != null) {
                        setCursor(Math.max(0, chart.scales.x.getValueForPixel(e.x) ?? 0))
                        setHover(undefined)
                    }
                },
                scales: horizontal
                    ? {
                          x: {
                              min: 0,
                              max: 100,
                              ticks: { font, color: muted, maxTicksLimit: 6, callback: (n) => n + '%' },
                              grid: { color: grid, drawTicks: false },
                              border: { display: false },
                          },
                          y: { display: false },
                      }
                    : {
                          x: {
                              offset: true,
                              ticks: {
                                  font,
                                  color: muted,
                                  maxRotation: 35,
                                  autoSkip: true,
                                  autoSkipPadding: 10,
                              },
                              grid: { display: false },
                              border: { display: false },
                          },
                          y: {
                              beginAtZero: true,
                              max: percent ? 100 : undefined,
                              ticks: {
                                  precision: 0,
                                  font,
                                  color: muted,
                                  maxTicksLimit: 6,
                                  callback: (v) => fmt(v) + (percent ? '%' : ''),
                              },
                              grid: { color: grid, drawTicks: false },
                              border: { display: false },
                          },
                      },
            },
        })
        instance.current = chart
        return () => {
            chart.destroy()
            instance.current = null
        }
    }, [theme, stable, line, percent, unit, horizontal, setCursor])
    useLayoutEffect(() => {
        const plot = instance.current
        if (!plot) return
        if (!horizontal && plot.options.scales?.x) {
            plot.options.scales.x.min = start
            plot.options.scales.x.max = end
        }
        plot.data.datasets.forEach((_, i) => plot.setDatasetVisibility(i, i !== hidden))
        plot.update('none')
    }, [theme, hidden, stable, percent, line, unit, horizontal, start, end, setCursor])
    useEffect(() => {
        focus.current = active
        instance.current?.draw()
    }, [active])
    useEffect(() => {
        const media = matchMedia('(prefers-reduced-motion: reduce)')
        const root = document.documentElement
        if (media.matches || root.dataset.motion === 'yes' || root.dataset.input === 'keyboard') return
        const motion = animate(
            scope.current,
            { clipPath: [line || horizontal ? 'inset(0 100% 0 0)' : 'inset(92% 0 0 0)', 'inset(0% 0% 0 0)'] },
            { duration: line ? 0.32 : 0.26, ease: [0.23, 1, 0.32, 1] },
        )
        const stop = () => motion.complete()
        media.addEventListener('change', stop)
        document.addEventListener('keydown', stop, { once: true })
        return () => {
            media.removeEventListener('change', stop)
            document.removeEventListener('keydown', stop)
            motion.stop()
        }
    }, [animate, scope, stable, line, horizontal])
    const step = (n: number) => {
        setHover(undefined)
        setCursor(Math.min(values.length - 1, Math.max(0, n)))
    }
    const heading = unit + (second ? ' / ' + second.label : '')
    const summary = (name: string, series: Value[], ordinal: number) => {
        if (hidden === ordinal) return null
        const range = series.slice(start, end + 1).filter((v): v is number => v != null)
        return (
            <section className="trace-summary">
                <strong>{name}</strong>
                <b>{render(series[active], percent)}</b>
                <small>
                    {range.length
                        ? 'Low ' +
                          render(Math.min(...range), percent) +
                          ' · High ' +
                          render(Math.max(...range), percent)
                        : 'No measurements in view'}
                </small>
            </section>
        )
    }
    return (
        <div className={'plot' + (!expand ? ' plot-expanded' : '')} data-single={horizontal || undefined}>
            <div className="plot-toolbar">
                <div className="series-keys">
                    {second ? (
                        [unit, second.label].map((name, i) => (
                            <button
                                type="button"
                                key={name}
                                aria-pressed={hidden !== i}
                                onClick={() => hide(hidden === i ? -1 : i)}
                            >
                                <i />
                                {name}
                            </button>
                        ))
                    ) : (
                        <span>
                            <i />
                            {unit}
                        </span>
                    )}
                </div>
                {values.length > 6 && (
                    <button
                        className="icon plot-zoom"
                        aria-pressed={windowed}
                        aria-label="Focus on six categories"
                        title={windowed ? 'Show all categories' : 'Focus on six categories'}
                        onClick={() => zoomTo(!zoom)}
                    >
                        {windowed ? <ZoomOut /> : <ZoomIn />}
                    </button>
                )}
                {expand && (
                    <button
                        type="button"
                        className="icon"
                        aria-label={'Expand chart · ' + heading}
                        title="Expand chart"
                        onClick={expand}
                    >
                        <Maximize2 />
                    </button>
                )}
            </div>
            {windowed && (
                <small role="status">
                    Showing {start + 1}–{end + 1} of {values.length}. Move the slider to pan.
                </small>
            )}
            {!expand && (
                <aside className="trace-side">
                    <label>
                        Inspect category
                        <select value={index} onChange={(e) => step(+e.target.value)}>
                            {values.map(([key], i) => (
                                <option key={i} value={i}>
                                    {key}
                                </option>
                            ))}
                        </select>
                    </label>
                    <p>{values[active][0]}</p>
                    {summary(
                        unit,
                        values.map(([, v]) => v),
                        0,
                    )}
                    {second && summary(second.label, second.values, 1)}
                    <small>
                        Range across {end - start + 1} visible {end === start ? 'category' : 'categories'}.
                        Missing values are excluded.
                    </small>
                </aside>
            )}
            <div className="chart" ref={scope}>
                <canvas
                    ref={canvas}
                    role="img"
                    aria-label={
                        heading + ' by category. ' + values.length + ' categories. Data table follows.'
                    }
                    onPointerLeave={() => setHover(undefined)}
                />
                {hover != null && !horizontal && (
                    <div
                        className="trace-tip"
                        aria-hidden="true"
                        style={active - start > (end - start) / 2 ? { left: '5%' } : { right: '4%' }}
                    >
                        <strong>{values[active][0]}</strong>
                        {hidden !== 0 && (
                            <span>
                                {unit} <b>{render(values[active][1], percent)}</b>
                            </span>
                        )}
                        {second && hidden !== 1 && (
                            <span className="trace-alt">
                                {second.label} <b>{render(second.values[active], percent)}</b>
                            </span>
                        )}
                    </div>
                )}
            </div>
            <div className="plot-readout">
                {values.length > 1 && (
                    <div className="scrub">
                        <button
                            aria-label="Previous category"
                            disabled={!index}
                            onClick={() => step(index - 1)}
                        >
                            <ChevronLeft />
                        </button>
                        <button
                            aria-label="Next category"
                            disabled={index === values.length - 1}
                            onClick={() => step(index + 1)}
                        >
                            <ChevronRight />
                        </button>
                    </div>
                )}
                <div className="read-values" aria-live={hover == null ? 'polite' : 'off'} aria-atomic="true">
                    <strong>{values[active][0]}</strong>
                    {hidden !== 0 && (
                        <span>
                            <span className="series-name">{unit} </span>
                            {render(values[active][1], percent)}
                        </span>
                    )}
                    {second && hidden !== 1 && (
                        <span className="alternate">
                            <span className="series-name">{second.label} </span>
                            {render(second.values[active], percent)}
                        </span>
                    )}
                </div>
                {links?.[index] && (
                    <Link
                        to={links[index]}
                        aria-label={'Open ' + values[index][0]}
                        title={'Open ' + values[index][0]}
                    >
                        <ArrowUpRight />
                    </Link>
                )}
            </div>
            {values.length > 1 && (
                <input
                    className="cursor"
                    type="range"
                    min="0"
                    max={values.length - 1}
                    value={index}
                    aria-label={'Inspect ' + heading}
                    aria-valuetext={values[index][0]}
                    aria-describedby={hint}
                    onChange={(e) => step(+e.target.value)}
                />
            )}
            <span className="sr" id={hint}>
                Use arrow keys to inspect a category. Select a series to hide or show it.
            </span>
            <details open={!expand || localStorage.getItem('sx-tables') === 'yes'}>
                <summary>Chart data · {heading}</summary>
                <TableRegion caption={unit}>
                    <table>
                        <caption className="sr">{heading}</caption>
                        <thead>
                            <tr>
                                <th scope="col">Group</th>
                                <th scope="col">{unit}</th>
                                {second && <th scope="col">{second.label}</th>}
                            </tr>
                        </thead>
                        <tbody>
                            {values.map(([name, v], i) => (
                                <tr key={i} data-current={index === i || undefined}>
                                    <th scope="row">
                                        {links?.[i] ? <Link to={links[i]}>{name}</Link> : name}
                                    </th>
                                    <td>{render(v, percent)}</td>
                                    {second && <td>{render(second.values[i], percent)}</td>}
                                </tr>
                            ))}
                        </tbody>
                    </table>
                </TableRegion>
            </details>
        </div>
    )
}
