import { useMemo, useState } from 'react'
import { gameSeries } from '../reliefData'
import { DepthPlot } from './Relief'
import { ArrowUpRight, Maximize2 } from 'lucide-react'
import { Dialog, Link, Notice, Panel } from '../core'
import { fmt, id, label, pct, rows, strings, text, type Row } from '../domain'
import { leadSeries, performancePoints, rateRange, taskLinks } from '../insights'
import { probability } from '../visuals'
import './analytics.css'

export function PlayerRadar({ data }: { data: Row }) {
    const axes = [
        ['Attack', probability(data.attack_round_win_rate)],
        ['Defence', probability(data.defence_round_win_rate)],
        ['Opening duels', probability(data.opening_duel_win_rate)],
    ] as const
    const [current, pick] = useState(0)
    const [full, expand] = useState(false)
    const roles = rows(data.top_agents).slice(0, 3)
    const missing = axes.some(([, v]) => v == null)
    const xy = (i: number, r: number) => [
        160 + Math.sin((i * Math.PI * 2) / 3) * 90 * r,
        144 - Math.cos((i * Math.PI * 2) / 3) * 90 * r,
    ]
    const shape = (v: number[]) => v.map((r, i) => xy(i, r).join(',')).join(' ')
    const figure = (
        <figure className="radar-figure">
            <svg
                viewBox="0 0 320 236"
                role="img"
                aria-label="Win rates on a shared zero to 100 percent scale"
            >
                {[1, 0.75, 0.5, 0.25].map((r) => (
                    <polygon key={r} points={shape([r, r, r])} fill="none" stroke="var(--plot-grid)" />
                ))}
                {axes.map(([name], i) => (
                    <line
                        key={name}
                        x1="160"
                        y1="144"
                        x2={xy(i, 1)[0]}
                        y2={xy(i, 1)[1]}
                        stroke="var(--plot-grid)"
                    />
                ))}
                <polygon
                    className="radar-shape"
                    points={shape(axes.map(([, v]) => v!))}
                    stroke="var(--plot-a)"
                    strokeWidth="2"
                    fill="var(--plot-a)"
                    fillOpacity=".18"
                />
                {axes.map(([name, v], i) => (
                    <g key={name} onPointerEnter={() => pick(i)}>
                        <circle
                            cx={xy(i, v!)[0]}
                            cy={xy(i, v!)[1]}
                            fill={i === current ? 'var(--ink)' : 'var(--plot-a)'}
                            r={i === current ? 6 : 4}
                            stroke="var(--plot-bg)"
                        />
                        <text
                            textAnchor="middle"
                            x={[160, 259, 61][i]}
                            y={i === 0 ? 18 : 211}
                            fill="var(--muted)"
                            fontSize="13"
                        >
                            {name}
                        </text>
                        <text
                            textAnchor="middle"
                            x={[160, 259, 61][i]}
                            y={i === 0 ? 38 : 230}
                            fontWeight="700"
                            fill={i === current ? 'var(--plot-a)' : 'var(--ink)'}
                            fontSize="16"
                        >
                            {pct(v)}
                        </text>
                    </g>
                ))}
            </svg>
            <figcaption>Win rate · rings every 25 percentage points</figcaption>
            <div className="radar-controls">
                {axes.map(([name, v], i) => (
                    <button key={name} aria-pressed={i === current} onClick={() => pick(i)}>
                        {name}
                        <strong>{pct(v)}</strong>
                    </button>
                ))}
            </div>
            <small>
                {current === 2
                    ? fmt(data.opening_kills) +
                      ' opening kills · ' +
                      fmt(data.opening_deaths) +
                      ' opening deaths'
                    : axes[current][0] +
                      ' rounds won as a share of recorded ' +
                      axes[current][0].toLowerCase() +
                      ' rounds'}
            </small>
        </figure>
    )
    return (
        <Panel
            title="Win profile"
            className="rate-profile"
            action={
                !missing && (
                    <button className="icon" aria-label="Expand win profile" onClick={() => expand(true)}>
                        <Maximize2 />
                    </button>
                )
            }
        >
            {missing ? (
                <Notice>
                    Three recorded win rates are needed for this profile. Check the individual measures in
                    Round results.
                </Notice>
            ) : (
                figure
            )}
            {roles.length > 0 && (
                <small>Recorded agents · {roles.map((x) => label(x.agent_id)).join(' / ')}</small>
            )}
            {full && !missing && (
                <Dialog title="Win profile" close={() => expand(false)}>
                    {figure}
                </Dialog>
            )}
        </Panel>
    )
}

export function Momentum({ rounds, series }: { rounds: Row[]; series: Row }) {
    const data = leadSeries(rounds, series)
    const [cursor, choose] = useState<number>()
    if (!data.length) return null
    const peak = Math.max(1, ...data.map((x) => Math.abs(x.difference)))
    const current = data[Math.min(cursor ?? data.length - 1, data.length - 1)]
    const delta = current.difference
    return (
        <figure className="lead-chart">
            <figcaption>
                Round lead{' '}
                <span>
                    After round {fmt(current.round)} · {current.a} – {current.b}
                </span>
            </figcaption>
            <div className="lead-bars" style={{ minWidth: 0 }}>
                {data.map((r, i) => (
                    <button
                        key={i}
                        aria-label={'Round ' + r.round + ' · ' + r.a + ' to ' + r.b}
                        title={'Round ' + r.round + ' · ' + r.a + ' to ' + r.b}
                        aria-pressed={current === r}
                        onPointerEnter={() => choose(i)}
                        onClick={() => choose(i)}
                        onFocus={() => choose(i)}
                    >
                        <i
                            style={{
                                height: r.difference ? (Math.abs(r.difference) / peak) * 47 + '%' : '2px',
                                bottom: r.difference >= 0 ? '50%' : 'auto',
                                top: r.difference < 0 ? '50%' : 'auto',
                                background:
                                    r.difference > 0
                                        ? 'var(--plot-a)'
                                        : r.difference < 0
                                          ? 'var(--plot-b)'
                                          : 'var(--muted)',
                            }}
                        />
                    </button>
                ))}
            </div>
            <div className="lead-caption">
                <small>
                    {delta
                        ? text(delta > 0 ? series.team1_name : series.team2_name) + ' +' + Math.abs(delta)
                        : 'Level'}{' '}
                    · largest gap {Math.max(...data.map((x) => Math.abs(x.difference)))} rounds
                </small>
                {current.key && (
                    <Link to={'/replay/' + id(current.key)}>
                        Replay round {fmt(current.round)} <ArrowUpRight />
                    </Link>
                )}
            </div>
            <small>
                Above zero · {text(series.team1_name)}. Below zero · {text(series.team2_name)}.{' '}
                {data.at(-1)?.unknown ? fmt(data.at(-1)?.unknown) + ' unidentified winners excluded.' : ''}
            </small>
        </figure>
    )
}

export function ConfidenceBand({ score, bounds }: { score: unknown; bounds: unknown }) {
    const r = rateRange(score, bounds)
    if (!r) return null
    return (
        <figure className="interval">
            <figcaption>
                95% Wilson interval · {pct(r.low)} to {pct(r.high)}
            </figcaption>
            <div aria-hidden="true">
                <i style={{ left: r.low * 100 + '%', width: (r.high - r.low) * 100 + '%' }} />
                <b style={{ left: r.score * 100 + '%' }} />
            </div>
            <small>
                0% <strong>{pct(r.score)} observed</strong> 100%
            </small>
        </figure>
    )
}

export function GameScatter({ games }: { games: Row[] }) {
    const points = useMemo(() => performancePoints(games), [games])
    const series = useMemo(() => gameSeries(points), [points])
    const [flat, setFlat] = useState(false)
    const depth = flat ? undefined : series
    const [cursor, pick] = useState(0)
    const active = points[Math.min(cursor, points.length - 1)]
    if (points.length < 2) return null
    const top = Math.max(1, ...points.map((p) => Math.max(p.deaths, p.kills)))
    const x = (v: number) => 42 + (v / top) * 360,
        y = (v: number) => 212 - (v / top) * 184
    const description =
        label(active.game.map_id) +
        ' · ' +
        active.kills +
        ' kills · ' +
        active.deaths +
        ' deaths' +
        (depth ? ' · ' + fmt(active.game.assists) + ' assists' : '')
    return (
        <figure className="scatter">
            <figcaption>
                <strong>
                    {depth ? 'Kills, deaths and assists' : 'Kills versus deaths'} · {points.length} games
                </strong>
                {series && (
                    <button type="button" onClick={() => setFlat(!flat)}>
                        {depth ? '2D scatter' : '3D bubbles'}
                    </button>
                )}
            </figcaption>
            {depth ? (
                <div className="relief">
                    <DepthPlot
                        b={depth.b}
                        data={depth.data}
                        label="One bubble per game. Height and size show kills. The base axes show deaths and assists. The game table follows."
                        selected={depth.data.marks[points.indexOf(active)]}
                        onPick={(cell) => pick(depth.data.marks.indexOf(cell))}
                        describe={(cell) =>
                            label(cell.raw.map_id) +
                            ' · ' +
                            cell.count +
                            ' K / ' +
                            cell.x +
                            ' D / ' +
                            cell.y +
                            ' A'
                        }
                    />
                </div>
            ) : (
                <svg
                    viewBox="0 0 440 250"
                    role="img"
                    aria-label="Kills on the vertical axis and deaths on the horizontal axis. The dashed line marks equal counts."
                >
                    {[0, Math.round(top / 2), top]
                        .filter((v, i, a) => a.indexOf(v) === i)
                        .map((t) => (
                            <g key={t}>
                                <path
                                    d={'M42 ' + y(t) + 'H402 M' + x(t) + ' 28V212'}
                                    stroke="var(--plot-grid)"
                                    fill="none"
                                />
                                <text x="30" y={y(t) + 5} textAnchor="end">
                                    {t}
                                </text>
                                <text x={x(t)} y="230" textAnchor="middle">
                                    {t}
                                </text>
                            </g>
                        ))}
                    <text x="42" y="16">
                        Kills
                    </text>
                    <text x="222" y="243" textAnchor="middle">
                        Deaths
                    </text>
                    <path d="M42 212L402 28" stroke="var(--muted)" strokeDasharray="4 6" />
                    {points.map((p, i) => (
                        <circle
                            key={p.index}
                            cx={x(p.deaths)}
                            cy={y(p.kills)}
                            r={active === p ? 8 : 6}
                            stroke="var(--plot-bg)"
                            fill={active === p ? 'var(--ink)' : 'var(--plot-a)'}
                            onPointerEnter={() => pick(i)}
                            onClick={() => pick(i)}
                        >
                            <title>
                                {label(p.game.map_id)} · {p.kills} kills · {p.deaths} deaths
                            </title>
                        </circle>
                    ))}
                </svg>
            )}
            <div className="lead-caption">
                <span>{description}</span>
                {active.game.series_id != null && (
                    <Link to={'/matches/' + id(active.game.series_id) + '?game=' + id(active.game.game_id)}>
                        Open series <ArrowUpRight />
                    </Link>
                )}
            </div>
            <input
                type="range"
                aria-label="Inspect game counts"
                aria-valuetext={description}
                min={0}
                max={points.length - 1}
                value={points.indexOf(active)}
                onChange={(e) => pick(Number(e.target.value))}
            />
            <small>
                {depth ? 'Height and size show kills.' : 'Dashed line · equal counts.'} Use the slider to
                inspect overlapping games.
            </small>
        </figure>
    )
}

export function TaskGraph({ tasks, failed }: { tasks: Row[]; failed: string[] }) {
    const [selected, set] = useState(0)
    const current = tasks[selected] ?? tasks[0]
    const links = taskLinks(tasks)
    if (!current) return null
    const spacing = 168,
        wide = spacing * tasks.length
    return (
        <figure className="task-flow">
            <figcaption>
                Planned tasks · {tasks.length}
                <small>
                    {links.length ? links.length + ' recorded dependencies' : 'No dependencies reported'}
                </small>
            </figcaption>
            <div className="task-scroll">
                <div style={{ width: wide }}>
                    {links.length > 0 && (
                        <svg width={wide} height="46" aria-hidden="true" viewBox={'0 0 ' + wide + ' 46'}>
                            {links.map(({ from, to }) => {
                                const a = from * spacing + 84,
                                    b = to * spacing + 84,
                                    h = Math.max(3, 34 - 8 * Math.abs(from - to))
                                return (
                                    <path
                                        key={from + '-' + to}
                                        d={'M' + a + ' 45V' + h + 'H' + b + 'V43m-5 -6l5 6 5 -6'}
                                        stroke={
                                            from === selected || to === selected
                                                ? 'var(--cyan)'
                                                : 'var(--field-border)'
                                        }
                                        fill="none"
                                        strokeWidth="2"
                                    />
                                )
                            })}
                        </svg>
                    )}
                    {tasks.map((t, i) => (
                        <button
                            key={i}
                            aria-pressed={i === selected}
                            onClick={() => set(i)}
                            data-failed={failed.includes(text(t.task_id)) || undefined}
                        >
                            <small>
                                Task {String(i + 1).padStart(2, '0')}
                                {failed.includes(text(t.task_id)) ? ' · Failed' : ''}
                            </small>
                            {label(t.assigned_agent) || text(t.task_id)}
                        </button>
                    ))}
                </div>
            </div>
            <p>{text(current.objective)}</p>
            {strings(current.dependencies).length > 0 && (
                <small>Requires {strings(current.dependencies).join(', ')}</small>
            )}
        </figure>
    )
}
