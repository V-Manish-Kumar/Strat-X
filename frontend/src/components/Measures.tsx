import { useState } from 'react'
import { fmt, label, number, pct, rows, text, type Row } from '../domain'
import { commonScope, counts, probability } from '../visuals'
import { Inspect } from '../core'
import {EntityAvatar, EntityName} from './EntityAvatar'
import './measures.css'

export function Measure({
    value,
    max,
    rate = false,
    alternate = false,
}: {
    value: unknown
    max: number
    rate?: boolean
    alternate?: boolean
}) {
    const n = rate ? probability(value) : number(value)
    if (n == null || n < 0 || n > max)
        return (
            <span className="unknown" aria-label="Not available">
                —
            </span>
        )
    return (
        <span className={'measure' + (alternate ? ' alternate' : '')}>
            {rate ? pct(n) : fmt(n)}
            <span aria-hidden="true">
                <i style={{ transform: 'scaleX(' + (max ? n / max : 0) + ')' }} />
            </span>
        </span>
    )
}

export function Distribution({ entries, unit }: { entries: [string, unknown][]; unit: string }) {
    const list = entries.flatMap(([name, value]) => {
        const n = number(value)
        return n != null && n >= 0 ? [{ name, n }] : []
    })
    const max = Math.max(0, ...list.map((x) => x.n))
    if (!list.length) return null
    return (
        <figure className="distribution">
            <figcaption>{unit}</figcaption>
            <dl>
                {list.map(({ name, n }, i) => (
                    <div key={i}>
                        <dt>{name}</dt>
                        <dd>
                            <Measure value={n} max={max} />
                        </dd>
                    </div>
                ))}
            </dl>
        </figure>
    )
}

// Each row has its own unit. Never normalize unlike measures onto a shared radar axis.
export function Pair({ a, b, fields, suffixes }: { a: Row; b: Row; fields: string[]; suffixes?:string[] }) {
    const pairs = commonScope(a, b, fields)
    if (!pairs.length) return null
    return (
        <figure className="duel">
            <figcaption>
<strong><EntityAvatar kind={a.player_id!=null?'player':'team'} id={a.player_id??a.team_id} name={a.player_name??a.team_name} source={a.source_label}/><span>A · {text(a.player_name ?? a.team_name,'First')} {suffixes && <small>{suffixes[0]}</small>}</span></strong>
<em>VS</em>
<strong><EntityAvatar kind={b.player_id!=null?'player':'team'} id={b.player_id??b.team_id} name={b.player_name??b.team_name} source={b.source_label}/><span>B · {text(b.player_name ?? b.team_name,'Second')} {suffixes && <small>{suffixes[1]}</small>}</span></strong>
            </figcaption>
            {pairs.map(({ x, y, key, ceiling }) => {
                const rate = key.endsWith('_rate')
                return (
                    <div className="pair" key={key}>
                        <Measure value={x} max={rate ? 1 : ceiling} rate={rate} />
                        <span>{label(key)}</span>
                        <Measure value={y} max={rate ? 1 : ceiling} rate={rate} alternate />
                    </div>
                )
            })}
            <small>Each count scales to the larger value in its row. Rates use a 0–100% scale.</small>
        </figure>
    )
}

export function ClassScores({ data }: { data: Row }) {
    const scores = Object.entries(data)
    return scores.length ? (
        <figure className="scores">
            <figcaption>Class probabilities</figcaption>
            {scores.map(([k, v], i) => (
                <div key={k}>
<span className="class-mark">{probability(v)!=null&&<span className="class-ring" aria-hidden="true" style={{background:`conic-gradient(var(--plot-${i%2?'b':'a'}) ${probability(v)!*100}%, var(--plot-grid) 0)`}}><b>{pct(v)}</b></span>}Class {k}</span>
                    <Measure value={v} max={1} rate alternate={!!(i % 2)} />
                    <code>{probability(v) == null ? 'Unavailable' : text(v)}</code>
                </div>
            ))}
        </figure>
    ) : null
}

export function Contributions({ data }: { data: Row[] }) {
    const supported = data.filter((x) => number(x.contribution) != null)
    if (!supported.length) return null
    const max = Math.max(...supported.map((x) => Math.abs(Number(x.contribution))))
    const top = supported
        .sort((a, b) => Math.abs(Number(b.contribution)) - Math.abs(Number(a.contribution)))
        .slice(0, 8)
    return (
        <figure className="impact">
            <figcaption>
                Largest contributions · {top.length} of {supported.length}
            </figcaption>
            {top.map(({ feature_label, contribution }, i) => {
                const n = Number(contribution)
                return (
                    <div key={i}>
                        <span>{text(feature_label, 'Feature')}</span>
                        <span className="axis" aria-hidden="true">
                            <i
                                style={{
                                    transform: 'scaleX(' + (max ? n / max : 0) + ')',
                                    background: n < 0 ? 'var(--plot-b)' : 'var(--plot-a)',
                                }}
                            />
                        </span>
                        <code>
                            {n > 0 ? '+' : ''}
                            {text(n)}
                        </code>
                    </div>
                )
            })}
            <small>Zero is at the center. The sign shows the direction of the contribution.</small>
        </figure>
    )
}

export function Rounds({ data, first, second }: { data: Row[]; first: Row; second: Row }) {
    if (!data.length) return null
    const who = (r: Row) =>
        r.winner_team_id == null
            ? '?'
            : r.winner_team_id === first.team1_id
              ? '1'
              : r.winner_team_id === first.team2_id
                ? '2'
                : '?'
    return (
        <figure className="outcomes">
            <figcaption>Round winners</figcaption>
            <div
                className="round-track"
                role="img"
                aria-label="Round winners in recorded order. Full results in the round table."
            >
                {data.map((r, i) => (
                    <i key={i} data-team={who(r)}>
                        {who(r)}
                    </i>
                ))}
            </div>
            <div className="row">
                <span>
                    1 · {text(first.team1_name)} ({data.filter((r) => who(r) === '1').length})
                </span>
                <span>
                    2 · {text(first.team2_name)} ({data.filter((r) => who(r) === '2').length})
                </span>
                {data.some((x) => who(x) === '?') && <span>? · Unknown</span>}
            </div>
            <Distribution
                entries={counts(data, 'end_condition').map(([n, v]) => [label(n), v])}
                unit={'Round endings · ' + label(second.map_id)}
            />
        </figure>
    )
}

export function EventStrip({
    events,
    at,
    seek,
}: {
    events: Row[]
    at: number
    seek: (index: number) => void
}) {
    if (!events.length) return null
    const kinds = counts(events, 'event_type')
    const tracks = kinds.slice(0, 3).map(([k]) => k)
    const ix = (r: Row) => tracks.indexOf(text(r.event_type, 'Unknown'))
    return (
        <figure className="event-strip">
            <figcaption>Event order · {fmt(events.length)} observations</figcaption>
            <svg
                aria-hidden="true"
                viewBox={'0 0 ' + events.length + ' 4'}
                preserveAspectRatio="none"
                onClick={(e) => {
                    const rect = e.currentTarget.getBoundingClientRect()
                    seek(
                        Math.max(
                            0,
                            Math.min(
                                events.length - 1,
                                Math.floor((events.length * (e.clientX - rect.left)) / rect.width),
                            ),
                        ),
                    )
                }}
            >
                {events.map((x, i) => (
                    <rect
                        key={i}
                        x={i}
                        width={0.94}
                        y={ix(x) < 0 ? 3 : ix(x)}
                        height=".85"
                        className={'event-' + ix(x)}
                    />
                ))}
                <line
                    x1={0}
                    x2={0}
                    style={{ transform: 'translateX(' + (100 * (at + 0.5)) / events.length + '%)' }}
                    y1={0}
                    y2={4}
                    stroke="currentColor"
                    strokeWidth="3"
                    vectorEffect="non-scaling-stroke"
                />
            </svg>
            <div className="row">
                {kinds.slice(0, 3).map(([k, n], i) => (
                    <small key={k}>
                        {i + 1} · {label(k)} ({n})
                    </small>
                ))}
                {kinds.length > 3 && (
                    <small>4 · Other ({kinds.slice(3).reduce((s, [, n]) => s + n, 0)})</small>
                )}
            </div>
        </figure>
    )
}

export function Opponents({ data }: { data: Row }) {
    const [view, setView] = useState('Opponents')
    const opponents = rows(data.opponent_breakdown),
        comps = rows(data.top_compositions)
    if (!opponents.length && !comps.length) return null
    const vs = (view === 'Opponents' && opponents.length > 0) || !comps.length
    const list = vs ? opponents : comps,
        key = vs ? 'series' : 'games'
    return (
        <div className="matchups">
            <div className="tabs">
                {['Opponents', 'Compositions'].map((k, i) => (
                    <button
                        key={k}
                        disabled={!(i ? comps : opponents).length}
                        aria-pressed={i ? !vs : !!vs}
                        onClick={() => setView(k)}
                    >
                        {k}
                    </button>
                ))}
            </div>
            <small>
                {vs ? 'Series won / played by opponent' : 'Games won / played by agent composition'}
            </small>
            {list.slice(0, 8).map((x, i) => (
                <div key={i} className="matchup">
<b>{vs?<EntityName kind="team" id={x.opponent_team_id??x.opponent_id} name={x.opponent_name}/>:text(x.composition_key)}</b>
                    <span>
                        {fmt(x[key + '_won'])} / {fmt(x[key + '_played'])}
                    </span>
                    <Measure rate max={1} value={x[vs ? 'series_win_rate' : 'game_win_rate']} />
                    <Inspect
                        row={{
                            ...x,
                            team_id: data.team_id,
                            dataset_version: data.dataset_commit_sha,
                            effective_filters: data.effective_filters,
                        }}
                    />
                </div>
            ))}
            {list.length > 8 && <small>Showing the first 8 of {list.length} returned records.</small>}
        </div>
    )
}
