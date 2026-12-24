import { lazy, Suspense, useState, useEffect } from 'react'
import { Pause, Play, SkipBack, SkipForward, Search } from 'lucide-react'
import { LayoutGrid, List, ArrowUpRight } from 'lucide-react'
import {EntityAvatar,EntityName,TeamLogo,PlayerPortrait, TournamentLogo,MapThumbnail} from '../components/EntityAvatar'
import { FormStrip, MatchLine, ReportPreview } from '../components/Records'
import {PlayerRadar, Momentum, GameScatter} from '../components/Analytics'
import { Distribution, Measure, Rounds, EventStrip } from '../components/Measures'
import { counts, peak } from '../visuals'
import {
    advance,
    contextUrl,
    date,
    fmt,
    id,
    label,
    number,
    obj,
    rows,
    selectedEvents,
    text,
    validRange,
} from '../domain'
import {
    Facts,
    Inspect,
    Limits,
    Link,
    Loading,
    Metrics,
    Notice,
    Pager,
    Panel,
    Picker,
    ScopeNotice,
    State,
    Table,
    Title,
    update,
    useApp,
    useData,
    useDebounce,
    type Col,
    type Row,
} from '../core'
import { matchCols, TeamResults } from './Analysis'
const Chart = lazy(() => import('../components/Chart'))
function Directory() {
    const { page, p } = useApp(),
        teams = page === 'teams',
        matches = page === 'matches',
        size = 20,
at = Math.max(0, Number(p.get('pg')) || 0)
const [gallery,showGallery]=useState(true)
    const [term, set] = useState(p.get('q') || ''),
        search = useDebounce(term),
        from = p.get('from') || '',
        to = p.get('to') || '',
        tournaments = useData(matches ? '/tournaments' : undefined, { limit: 100 })
    const valid = !matches || validRange(from, to)
    const q = useData(!valid ? undefined : teams ? '/teams' : matches ? '/matches' : '/players', {
        offset: at * size,
        limit: size,
        ...(matches
            ? {
                  team_id: p.get('team'),
                  tournament_id: p.get('tournament'),
                  starts_after: from && from + 'T00:00:00Z',
                  starts_before: to && to + 'T23:59:59Z',
              }
            : { q: search }),
    })
    const records = rows(q.data.items),
        maxSeries = peak(records, 'series_count')
    const cols: Col[] = matches
        ? matchCols
        : [
              [
                  teams ? 'Team' : 'Player',
                  (x) => (
                      <Link className="identity" to={'/' + page + '/' + id(teams ? x.team_id : x.player_id)}>
                          <EntityAvatar
                              id={teams ? x.team_id : x.player_id}
                              kind={teams ? 'team' : 'player'}
                              name={x.name}
                              large={gallery}
                              source={x.source_label}
                              hideWhenMissing={!teams}
                          />
                          <span>{text(x.name)}</span>
                      </Link>
                  ),
              ],
              ['Series', (r) => <Measure value={r.series_count} max={maxSeries} />],
              [
                  teams ? 'Tournament history' : 'Last recorded team',
                  (x) =>
                      teams
                          ? text(x.events).split(';').slice(0, 2).join(' · ')
: x.latest_team_name?<EntityName kind="team" id={x.latest_team_id} name={x.latest_team_name} source={x.source_label}/>: 'Unknown',
              ],
              ['Evidence', (x) => <Inspect row={x} />],
          ]
    return (
        <>
            <Title
                title={matches ? 'Match Intelligence' : label(page)}
                detail={fmt(q.data.total) + ' records · Historical archive'}
            />
<Panel title={matches ? 'Series archive' : teams?'Team directory':'Player directory'} className={matches?'competition':'directory'} action={!matches?<div className="switcher"><button title="Card view" aria-label="Card view" aria-pressed={gallery} onClick={()=>showGallery(true)}><LayoutGrid/></button><button title="Table view" aria-label="Table view" aria-pressed={!gallery} onClick={()=>showGallery(false)}><List/></button></div>:undefined}>
                {matches ? (
                    <div className="filters">
                        <Picker
                            kind="teams"
                            title="Team"
                            value={p.get('team') || ''}
                            choose={(team) => update({ team, pg: '' })}
                        />
                        <label>
{p.get('tournament')&&<TournamentLogo id={p.get('tournament')}/>}Tournament
                            <select
                                value={p.get('tournament') || ''}
                                onChange={(e) => update({ tournament: e.target.value, pg: '' })}
                            >
                                <option value="">All tournaments</option>
                                {rows(tournaments.data.items).map((t) => (
                                    <option key={text(t.tournament_id)} value={text(t.tournament_id)}>
                                        {text(t.tournament_name ?? t.name)}
                                    </option>
                                ))}
                            </select>
                        </label>
                        <label>
                            From (UTC)
                            <input
                                type="date"
                                value={from}
                                onChange={(e) => update({ from: e.target.value, pg: '' })}
                            />
                        </label>
                        <label>
                            To (UTC)
                            <input
                                type="date"
                                value={to}
                                onChange={(e) => update({ to: e.target.value, pg: '' })}
                            />
                        </label>
                        <Link to="/matches">Clear filters</Link>
                    </div>
                ) : (
                    <div className="find-record">
                        <Search aria-hidden="true" />
                        <input
                            type="search"
                            aria-label={'Search ' + page}
                            placeholder={'Search ' + page}
                            value={term}
                            onChange={(e) => {
                                set(e.target.value)
                                update({ pg: '', q: e.target.value }, true)
                            }}
                        />
                    </div>
                )}
                {!valid ? (
                    <Notice alert>End date must follow the start date.</Notice>
                ) : (
                    <State q={q}>
                        {matches && records.length > 0 && (
                            <details className="page-distribution">
                                <summary>Tournaments on this page · {records.length} series</summary>
                                <Distribution
                                    entries={counts(records, 'tournament_name')}
                                    unit="Series by tournament on this page"
                                />
                            </details>
                        )}
<div className={!matches&&gallery?'directory-grid':''}>
<Table data={records} caption="Historical records" cols={cols} limit={size} none={matches?'No series match this period. Try clearing the tournament or date filters.':'No records match this search. Try a shorter name.'} />
</div>
                        {Number(q.data.total) > size && (
                            <Pager
                                at={at}
                                total={Number(q.data.total)}
                                size={size}
                                onChange={(n) => update({ pg: n })}
                            />
                        )}
                    </State>
                )}
            </Panel>
        </>
    )
}
function Team({ k }: { k: string }) {
    const { p, can } = useApp(),
        tab = p.get('view') || 'overview',
        q = useData(`/teams/${id(k)}`),
        roster = useData(`/teams/${id(k)}/roster`),
        matches = useData(tab === 'matches' ? '/matches' : undefined, { team_id: k }),
        reports = useData(tab === 'reports' && can('reports:create') ? '/reports' : undefined)
const overview=useData(tab==='overview'?`/teams/${id(k)}/overview`:undefined)
const summary=overview.data.team_overview?obj(overview.data.team_overview):overview.data
    return (
        <State q={q}>
            <Title title={text(q.data.name)} detail={fmt(q.data.series_count) + ' historical series'}>
                <Link className="primary" to={contextUrl('/scouting', k)}>
                    Scout team
                </Link>
                <Link className="btn" to={contextUrl('/compare', k)}>
                    Compare
                </Link>
            </Title>
            <div className="tabs">
                {[
                    'overview',
                    'roster',
                    'maps',
                    'attack',
                    'defence',
                    'utility',
                    'operator',
                    'matches',
                    ...(can('reports:create') ? ['reports'] : []),
                ].map((name) => (
                    <Link
                        key={name}
                        aria-current={tab === name ? 'page' : undefined}
                        to={
                            ['attack', 'defence'].includes(name)
                                ? contextUrl('/scouting', k, '', { side: name.toUpperCase() })
                                : ['utility', 'operator'].includes(name)
                                  ? contextUrl('/' + name, k)
                                  : '/teams/' + id(k) + '?view=' + name
                        }
                    >
                        {label(name)}
                    </Link>
                ))}
            </div>
{tab==='overview'&&<State q={overview}>
 {Object.keys(summary).length>0&&<><Metrics source={summary} items={[[ 'Games',summary.games_played],['Games won',summary.games_won],['Rounds',summary.rounds_played],['Rounds won',summary.rounds_won]]}/>
 <Panel title="Series form" action={<Link to={'/matches?team='+id(k)}>Match archive <ArrowUpRight/></Link>}><FormStrip results={rows(summary.recent_series)}/><Limits row={summary}/></Panel></>}
 </State>}
{tab === 'overview' && (
                <Panel title="Tournament history">
                    {text(q.data.events) ? (
                        <ul className="tournaments">
                            {text(q.data.events)
                                .split(';')
                                .filter(Boolean)
                                .map((event, i) => (
                                    <li key={i}>{event.trim()}</li>
                                ))}
                        </ul>
                    ) : (
                        <p>No tournament names recorded.</p>
                    )}
                    <Link to={'/matches?team=' + id(k)}>Browse series by tournament</Link>
                </Panel>
            )}
            {['overview', 'roster'].includes(tab) && (
                <Panel title="Historical roster">
                    <State q={roster}>
{rows(roster.data.players).length>0&&<div className="lineup">{rows(roster.data.players).slice(0,10).map(r=><Link key={text(r.player_id)} to={'/players/'+id(r.player_id)}>
 <PlayerPortrait id={r.player_id} name={r.player_name} source={r.source_label}/><b>{text(r.player_name)}</b><small>{fmt(r.games_played)} games</small>{r.agents_played!=null&&<small>{text(r.agents_played)}</small>}</Link>)}</div>}
<Table
                            caption="Historical roster"
                            sort={{ Player: 'player_name', Series: 'series_played', Games: 'games_played' }}
                            data={rows(roster.data.players)}
                            cols={[
                                [
                                    'Player',
                                    (r) => (
                                        <Link to={'/players/' + id(r.player_id)}><EntityName kind="player" id={r.player_id} name={r.player_name}/></Link>
                                    ),
                                ],
                                ['Series', 'series_played'],
                                [
                                    'Games',
                                    (r) => (
                                        <Measure
                                            value={r.games_played}
                                            max={peak(rows(roster.data.players), 'games_played')}
                                        />
                                    ),
                                ],
                                ['Agents', 'agents_played'],
                            ]}
                        />
                    </State>
                </Panel>
            )}
            {['overview', 'maps'].includes(tab) && (
                <Panel title="Map results">
                    <TeamResults team={k} />
                </Panel>
            )}
            {tab === 'matches' && (
                <Panel title="Recent series" action={<Link to={'/matches?team=' + id(k)}>All matches</Link>}>
                    <State q={matches}>
                        <Table caption="Team matches" data={rows(matches.data.items)} cols={matchCols} />
                    </State>
                </Panel>
            )}
            {tab === 'reports' && can('reports:create') && (
                <State q={reports}>
<Panel title="Team reports">{rows(reports.data.items).filter(x=>x.team_id===k).length?rows(reports.data.items).filter(x=>x.team_id===k).map(x=><ReportPreview key={text(x.report_id)} row={x}/>):<Notice>No saved reports for this team. <Link to={contextUrl('/reports',k)}>Create a report</Link></Notice>}</Panel>
                </State>
            )}
        </State>
    )
}
function Player({ k }: { k: string }) {
    const q = useData(`/players/${id(k)}/overview`),
        x = q.data
    const recent = rows(x.recent_games).reverse()
    return (
        <State q={q}>
<Title title={text(x.player_name)} detail={['Historical player profile',text(x.role_name||x.player_role)].filter(Boolean).join(' · ')}>
                <Link className="primary" to={'/operator/' + id(k)}>
                    Operator profile
                </Link>
                <Link to={'/compare?kind=players&a=' + id(k)}>Compare</Link>
            </Title>
            <ScopeNotice data={x} />
{x.latest_team_name!=null&&<p>Last recorded team · <EntityName kind="team" id={x.latest_team_id} name={x.latest_team_name}/></p>}
            <Metrics
                source={x}
                items={[
                    ['Series', x.series_played],
                    ['Rounds', x.rounds_played],
                    ['K / D', x.kd_ratio],
                    ['Opening kills', x.opening_kills],
                    ['Utility casts', x.total_ability_casts],
                ]}
            />
<div className="player-overview">{recent.length > 0 && (
                <Panel title="Recent performance" className="performance">
                    <p>
                        Oldest to newest across {recent.length} recorded games. Select a game to open the
                        series.
                    </p>
                    <Suspense fallback={<Loading chart />}>
                        <Chart
                            line
                            unit="Kills"
                            values={recent.map((r, i) => [
                                i + 1 + ' · ' + label(r.map_id),
                                number(r.kills) ?? null,
                            ])}
                            second={{ label: 'Deaths', values: recent.map((r) => number(r.deaths) ?? null) }}
                            links={recent.map(
                                (r) => '/matches/' + id(r.series_id) + '?game=' + id(r.game_id),
                            )}
                        />
                    </Suspense>
                </Panel>
            )}
<PlayerRadar data={x}/></div><div className="split wide">
                <Panel title="Historical teams">
                    <Table
                        data={rows(x.historical_stints)}
                        caption="Team history"
                        sort={{ From: 'first_seen', To: 'last_seen', Series: 'series_count' }}
                        cols={[
['Team',r=><Link className="team-chip" to={'/teams/'+id(r.team_id)}><TeamLogo id={r.team_id} at={r.first_seen} name={r.team_name}/>{text(r.team_name)}</Link>],
                            ['Series', 'series_count'],
                            ['From', (r) => date(r.first_seen)],
                            ['To', (r) => date(r.last_seen)],
                        ]}
                    />
                </Panel>
                <Panel title="Round results">
                    <dl className="rates">
                        {['attack_round_win_rate', 'defence_round_win_rate', 'opening_duel_win_rate'].map(
                            (field, i) => (
                                <div key={field}>
                                    <dt>{['Attack', 'Defence', 'Opening duels'][i]}</dt>
                                    <dd>
                                        <Measure rate value={x[field]} max={1} alternate={i === 1} />
                                    </dd>
                                </div>
                            ),
                        )}
                    </dl>
                    <small>
                        Opening duels · {fmt(x.opening_kills)} kills / {fmt(x.opening_deaths)} deaths
                    </small>
                </Panel>
            </div>
            <div className="split">
                {['top_agents', 'top_maps', 'top_confirmed_weapons'].map((v, i) => (
                    <Panel key={v} title={label(v)}>
                        <Table
                            data={rows(x[v])}
                            caption={label(v)}
                            sort={{
                                Kills: 'kills',
                                [i === 2 ? 'Observations' : 'Games']:
                                    i === 2 ? 'possessions' : 'games_played',
                            }}
                            cols={[
['Name',r=><EntityName kind={i===0?'agent':i===1?'map':'weapon'} id={r[['agent_id','map_id','weapon_id'][i]]}/>],
                                ['Kills', (r) => <Measure value={r.kills} max={peak(rows(x[v]), 'kills')} />],
                                i === 2 ? ['Observations', 'possessions'] : ['Games', 'games_played'],
                            ]}
                        />
                    </Panel>
                ))}
                <Panel title="Recent games">
<GameScatter games={recent}/>
                    <Table
                        data={rows(x.recent_games)}
                        caption="Recent games"
                        cols={[
                            ['Map', (r) => <Link to={'/matches/' + id(r.series_id)}><EntityName kind="map" id={r.map_id}/></Link>],
                            ['Agent',r=><EntityName kind='agent' id={r.agent_id}/>],
                            ['Kills', 'kills'],
                            ['Deaths', 'deaths'],
                            ['Assists', 'assists'],
                        ]}
                    />
                </Panel>
            </div>
            <Limits row={x} />
        </State>
    )
}
function Match({ k }: { k: string }) {
    const { p } = useApp(),
        q = useData(`/matches/${id(k)}`),
        games = useData(`/matches/${id(k)}/games`),
        g = rows(games.data.games),
        selected = g.find((x) => x.game_id === p.get('game')) || g[0],
        r = useData(selected ? `/games/${id(selected.game_id)}/rounds` : undefined),
        m = q.data
    const team = (x: Row) =>
        text(
            x.winner_team_id != null && x.winner_team_id === m.team1_id
                ? m.team1_name
                : x.winner_team_id != null && x.winner_team_id === m.team2_id
                  ? m.team2_name
                  : null,
            'Unknown',
        )
    return (
        <State q={q}>
            <Title
                title={text(m.team1_name) + ' vs ' + text(m.team2_name)}
                detail={text(m.tournament_name) + ' · ' + date(m.scheduled_start, true)}
            >
{m.tournament_id!=null&&<TournamentLogo id={m.tournament_id} name={m.tournament_name} at={m.scheduled_start}/>}
                <Link to={'/predictions?target=' + id(k)}>Prediction context</Link>
            </Title>
            <Panel title={'Series winner · ' + team(m)} action={m.winner_team_id!=null&&<TeamLogo id={m.winner_team_id} name={team(m)} at={m.scheduled_start}/>}>
                <State q={games}>
{selected&&<MatchLine match={m} game={selected}/>}
{!g.length&&<Notice>No game scores returned for this series.</Notice>}
                    <div className="tabs">
                        {g.map((x) => (
                            <button
                                key={text(x.game_id)}
                                aria-pressed={x === selected}
                                onClick={() => update({ game: text(x.game_id) })}
                            >
<MapThumbnail id={x.map_id}/>                                {label(x.map_id)} · {fmt(x.team1_score)} – {fmt(x.team2_score)}
                            </button>
                        ))}
                    </div>
                </State>
                <State q={r}>
{selected&&<><Momentum rounds={rows(r.data.rounds)} series={m}/><Rounds data={rows(r.data.rounds)} first={m} second={selected}/></>}
                    <Table
                        caption="Select a round"
                        data={rows(r.data.rounds)}
                        cols={[
                            [
                                'Round',
                                (x) => (
                                    <Link to={'/replay/' + id(x.round_id)}>Round {fmt(x.round_number)}</Link>
                                ),
                            ],
['Winner', x=><EntityName kind="team" id={x.winner_team_id} name={team(x)} at={m.scheduled_start}/>],
                            ['Outcome', (x) => label(x.end_condition)],
                            ['Start', (x) => date(x.started_at, true)],
                            ['Evidence', (x) => <Inspect row={x} />],
                        ]}
                    />
                </State>
            </Panel>
        </State>
    )
}
function Replay({ k }: { k: string }) {
    const q = useData(k ? `/rounds/${id(k)}/replay` : undefined, { limit: 500 }),
        [playing, play] = useState(false),
        [at, set] = useState(0),
        [speed, rate] = useState(1),
        [mode, filter] = useState('')
    const r = obj(q.data.round),
        events = rows(q.data.events),
        subset = selectedEvents(events, mode),
        event = subset[at]
    useEffect(() => {
        if (!playing) return
        if (at >= subset.length - 1) {
            play(false)
            return
        }
        const t = setTimeout(() => set(advance(at, subset.length)), 1000 / speed)
        return () => clearTimeout(t)
    }, [at, playing, speed, subset.length])
if(!k)return <><Title title="Round replay"/><Notice>Choose a series, then select a recorded round to replay. <Link to="/matches">Open match archive</Link></Notice></>
    return (
        <State q={q}>
            <Title
                title={'Round ' + fmt(r.round_number) + ' · ' + label(r.map_id)}
detail="Playback advances one recorded event at a time."
            >
                <Link to={'/matches/' + id(r.series_id) + '?game=' + id(r.game_id)}>All rounds</Link>
            </Title>
            <Notice>
                {events.length} of {fmt(q.data.total_events)} recorded events loaded. Intervals between
                records are unknown. No movement is interpolated.
            </Notice>
<Panel title="Historical round replay" className="playback" action={<span className="replay-index">{subset.length?at+1:0} / {subset.length}</span>}>
                <div className="row">
                    <button
                        aria-label="Previous event"
                        disabled={!at}
                        onClick={() => set(advance(at, subset.length, -1))}
                    >
                        <SkipBack />
                    </button>
                    <button
                        aria-label={playing ? 'Pause' : 'Play'}
                        className="primary"
                        disabled={!event}
                        onClick={() => {
                            if (at === subset.length - 1) set(0)
                            play(!playing)
                        }}
                    >
                        {playing ? <Pause /> : <Play />}
                    </button>
                    <button
                        aria-label="Next event"
                        disabled={at >= subset.length - 1}
                        onClick={() => set(advance(at, subset.length))}
                    >
                        <SkipForward />
                    </button>
                    <select aria-label="Speed" value={speed} onChange={(e) => rate(+e.target.value)}>
                        {[0.5, 1, 2, 4].map((n) => (
                            <option key={n} value={n}>
                                {n}×
                            </option>
                        ))}
                    </select>
                    <select
                        aria-label="Event category"
                        value={mode}
                        onChange={(e) => {
                            set(0)
                            filter(e.target.value)
                            play(false)
                        }}
                    >
                        <option value="">All observations</option>
                        {[...new Set(events.map((e) => text(e.event_type)))].map((x) => (
                            <option value={x} key={x}>
                                {label(x)}
                            </option>
                        ))}
                    </select>
                </div>
                <EventStrip
                    events={subset}
                    at={at}
                    seek={(next) => {
                        play(false)
                        set(next)
                    }}
                />
                <input
                    aria-label="Timeline"
                    aria-valuetext={
                        event ? at + 1 + ' of ' + subset.length + ', ' + label(event.event_type) : 'No events'
                    }
                    disabled={!event}
                    type="range"
                    min="0"
                    max={Math.max(0, subset.length - 1)}
                    value={at}
                    onChange={(e) => {
                        play(false)
                        set(+e.target.value)
                    }}
                />
                {event && (
                    <>
<h2 className="event-heading">
                            {at + 1} / {subset.length} · {label(event.event_type)}
                        </h2>
                        <p>
                            {date(event.occurred_at, true)} ·{' '}
                            {number(event.pos_x) != null && number(event.pos_y) != null
                                ? fmt(event.pos_x) + ', ' + fmt(event.pos_y) + ' cm'
                                : 'No position sample'}
                        </p>
                        <Facts row={event} />
                    </>
                )}
                <Table
                    caption="Recorded events"
                    data={subset}
                    cols={[
                        [
                            'Event',
                            (x, i) => (
                                <button
                                    className="link"
                                    aria-current={i === at ? 'step' : undefined}
                                    onClick={() => {
                                        set(i)
                                        play(false)
                                    }}
                                >
                                    {label(x.event_type)}
                                </button>
                            ),
                        ],
                        ['Time', (x) => date(x.occurred_at, true)],
                        ['Player ID', 'player_id'],
                        ['Record', (x) => <Inspect row={x} />],
                    ]}
                />
            </Panel>
        </State>
    )
}
export default function Library() {
    const { page, keyId: k } = useApp()
    return page === 'replay' ? (
        <Replay k={k} />
    ) : !k ? (
        <Directory />
    ) : page === 'teams' ? (
        <Team k={k} />
    ) : page === 'players' ? (
        <Player k={k} />
    ) : (
        <Match k={k} />
    )
}
