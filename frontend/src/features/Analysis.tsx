import { lazy, Suspense, useEffect, useState } from 'react'
import {EntityAvatar, EntityName,TeamLogo,MapThumbnail,AgentPortrait,AbilityIcon,WeaponIcon} from '../components/EntityAvatar'
import { CoverageList, FormStrip, MatchLine, ReportPreview, SquadSelect } from '../components/Records'
import { Layers3, Swords } from 'lucide-react'
import { ConfidenceBand } from '../components/Analytics'
import { Measure, Opponents, Pair, Distribution } from '../components/Measures'
import { peak, probability } from '../visuals'
import { CommandTitle } from '../components/CommandTitle'
import './command.css'
import {
    ArrowRight,
    ArrowUpRight,
    ChartNoAxesCombined,
    Map,
    MessageSquare,
    ScanSearch,
    FileChartColumn,
    Target,
    Waypoints,
} from 'lucide-react'
import {
    Filters,
    Inspect,
    Limits,
    Link,
    Loading,
    Metrics,
    Notice,
    Panel,
    Picker,
    ScopeNotice,
    State,
    Status,
    Table,
    Title,
    go,
    update,
    useApp,
    useData,
    type Row,
} from '../core'
import { contextUrl, date, fmt, id, label, number, obj, pct, query, rows, text } from '../domain'
const Chart = lazy(() => import('../components/Chart')),
    Coverage = lazy(() => import('../components/Coverage')),
    MapView = lazy(() => import('../components/MapView'))
const quick = [
    ['scouting', 'Scout an opponent', ScanSearch],
    ['maps', 'Analyze a map', Map],
    ['compare', 'Compare teams', ChartNoAxesCombined],
    ['utility', 'Investigate utility', Waypoints],
    ['operator', 'Profile an Operator player', Target],
    ['coach', 'Ask AI Coach', MessageSquare],
    ['reports', 'Generate a report', FileChartColumn],
] as const
const plurals = new Intl.PluralRules('en-US')
function serviceCount(value: unknown, name: string) {
    const n = number(value)
    return fmt(value) + ' ' + name + (n != null && plurals.select(n) === 'one' ? '' : 's')
}
function Dashboard() {
    const { can, caps } = useApp(),
        q = useData('/dashboard/overview'),
        maps = useData('/maps'),
        first = useData('/matches', { limit: 1, sort_order: 'asc' }),
        last = useData('/matches', { limit: 5 }),
        c = obj(q.data.corpus)
    const [team, choose] = useState(localStorage.getItem('sx-team') || '')
    const recent = rows(last.data.items)
    const start = date(rows(first.data.items)[0]?.scheduled_start)
    const end = date(recent[0]?.scheduled_start)
    const lines = rows(maps.data.items).filter((m) => (number(m.games_played) ?? -1) >= 0)
    return (
        <>
            <header className="command-art">
                <div className="pilot" aria-hidden="true" />
                <CommandTitle />
                <div className="archive">
                    {!q.loading && !q.error && c.corpus_available !== false && <ScopeNotice data={c} />}
                    {start !== '—' && end !== '—' && (
                        <small title="Scheduled series">{start === end ? start : start + ' – ' + end}</small>
                    )}
                </div>
                <Link to="/scouting" className="primary">
                    <ScanSearch />
                    Scout opponent
                </Link>
            </header>
            <State q={q}>
                {c.corpus_available === false ? (
                    <Notice alert>
                        {text(obj(caps.historical_data).reason, 'Historical data is unavailable.')}
                    </Notice>
                ) : (
                    <>
                        <Metrics
                            source={c}
                            items={[
                                ['Series', c.series_count],
                                ['Games', c.games_count],
                                ['Rounds', c.rounds_count],
                                ['Teams', c.teams_count],
                                ['Players', c.players_count],
                                ['Tournaments', c.tournaments_count],
                            ]}
                        />
                        <State q={maps}>
                            <Suspense fallback={<Loading chart />}>
                                <Coverage maps={lines} />
                            </Suspense>
                        </State>
<details className="command-links" open>
                            <summary>Quick actions</summary>
                            <div>
                                {quick
                                    .filter(([k]) =>
                                        k === 'coach'
                                            ? can('conversations:manage')
                                            : k !== 'reports' || can('reports:create'),
                                    )
                                    .map(([k, t, I]) => (
<Link to={team && ['scouting','utility','maps','compare','reports','coach','operator'].includes(k)?contextUrl('/'+k,team):'/'+k} key={k} className="item compact">
                                            <I />
                                            {t}
                                            <ArrowRight />
                                        </Link>
                                    ))}
                            </div>
                        </details>
                        <Panel
                            title="Latest historical matches"
                            action={
                                <Link to="/matches">
                                    Match archive <ArrowUpRight />
                                </Link>
                            }
                        >
                            <State q={last}>
                                <Table
                                    caption="Last five series"
                                    data={recent}
                                    cols={matchCols}
                                    none="No historical matches to display. Open Match archive to check coverage."
                                />
                            </State>
                        </Panel>
                        <Panel
                            title="Team performance"
                            action={<Picker kind="teams" value={team} choose={choose} />}
                        >
                            {team ? (
                                <TeamResults team={team} />
                            ) : (
<SquadSelect compact select={choose}/>
                            )}
                        </Panel>
                    </>
                )}
                <div className="split">
                    <Panel title="Recent reports">
                        {rows(q.data.recent_reports).length ? (
                            rows(q.data.recent_reports).map((r) => (
<ReportPreview key={text(r.report_id)} row={r}/>
                            ))
                        ) : (
                            <p>
                                No reports yet.{' '}
                                {can('reports:create') && <Link to="/reports">Generate a report</Link>}
                            </p>
                        )}
                        {rows(q.data.active_workflows).map((r) => (
                            <Link
                                className="item"
                                key={text(r.workflow_id)}
                                to={'/workflows/' + id(r.workflow_id)}
                            >
                                {label(r.workflow_type)}
                                <Status value={r.status} />
                            </Link>
                        ))}
                    </Panel>
                    <Panel title="Service coverage" action={<Link to="/settings">Details</Link>}>
                        <p>
                            {serviceCount(q.data.approved_ml_models, 'approved model')} ·{' '}
                            {serviceCount(rows(q.data.active_workflows).length, 'active workflow')}
                        </p>
<CoverageList services={obj(q.data.capabilities_summary)}/>
                    </Panel>
                </div>
            </State>
        </>
    )
}
export const matchCols: import('../core').Col[] = [
['Match',r=><MatchLine match={r}/>],
    ['Tournament', 'tournament_name'],
    ['Stage', 'stage'],
    ['Scheduled', (r) => date(r.scheduled_start)],
    [
        'Winner',
        (r) =>
            r.winner_team_id != null && r.winner_team_id === r.team1_id
                ? <EntityName kind="team" id={r.team1_id} name={r.team1_name} at={r.scheduled_start} source={r.source_label}/>
                : r.winner_team_id != null && r.winner_team_id === r.team2_id
                  ? <EntityName kind="team" id={r.team2_id} name={r.team2_name} at={r.scheduled_start} source={r.source_label}/>
                  : '—',
    ],
]
export function TeamResults({ team }: { team: string }) {
    const q = useData(`/teams/${id(team)}/map-performance`)
    return (
        <State q={q}>
            <MapRates data={q.data} />
        </State>
    )
}
function MapRates({ data }: { data: Row }) {
    const maps = rows(data.map_breakdown),
        both = maps.filter(
            (r) => probability(r.attack_win_rate) != null || probability(r.defence_win_rate) != null,
        )
    const rate = (v: unknown) => (probability(v) == null ? null : Number(v) * 100)
    return (
        <>
            {both.length > 0 && (
                <Suspense fallback={<Loading chart />}>
                    <Chart
                        unit="Attack win %"
                        percent
                        values={both.map((x) => [label(x.map_id), rate(x.attack_win_rate)])}
                        second={{
                            label: 'Defence win %',
                            values: both.map((x) => rate(x.defence_win_rate)),
                        }}
                    />
                </Suspense>
            )}
            <Table
                caption="Historical map performance"
                data={maps}
                sort={{
                    Map: 'map_id',
                    Games: 'games_played',
                    Rounds: 'rounds_played',
                    Attack: 'attack_win_rate',
                    Defence: 'defence_win_rate',
                    'Game wins': 'game_win_rate',
                }}
                cols={[
                    ['Map', (r) => <EntityName kind="map" id={r.map_id}/>],
                    ['Games', 'games_played'],
                    ['Rounds', 'rounds_played'],
                    ['Attack', (r) => pct(r.attack_win_rate) + ' / ' + fmt(r.attack_rounds) + ' rds'],
                    ['Defence', (r) => pct(r.defence_win_rate) + ' / ' + fmt(r.defence_rounds) + ' rds'],
                    ['Game wins', (r) => <Measure rate value={r.game_win_rate} max={1} />],
                    [
                        'Source',
                        (r) => (
                            <Inspect
                                row={{
                                    ...r,
                                    dataset_version: data.dataset_commit_sha,
                                    team_id: data.team_id,
                                }}
                            />
                        ),
                    ],
                ]}
            />
        </>
    )
}
function Scout({ team }: { team: string }) {
    const { s } = useApp(),
        q = useData(`/tactical/teams/${id(team)}/overview`, {
            map_id: s.map,
            side: s.side,
            last_series: s.period,
        }),
        r = q.data,
        t = obj(r.team_overview),
        post = obj(r.post_plant_analysis)
    return (
        <State q={q}>
            <ScopeNotice data={r} />
<div className="squad-heading"><TeamLogo id={team} name={t.team_name} source={t.source_label}/><div><small>Opponent dossier</small><h2>{text(t.team_name)} · {label(s.map) || 'All maps'}</h2></div><Link to={'/teams/'+id(team)+'?view=roster'}>Historical roster <ArrowUpRight/></Link>
 <Link to={contextUrl('/compare',team,s.map)}>Compare <Swords/></Link></div>
            <Metrics
                source={{
                    team_id: team,
                    dataset_version: r.dataset_commit_sha,
                    effective_filters: t.effective_filters,
                    limitations: t.limitations,
                }}
                items={[
                    ['Games played', t.games_played],
                    ['Games won', t.games_won],
                    ['Rounds played', t.rounds_played],
                    ['Rounds won', t.rounds_won],
                    ['Post-plant win rate', pct(post.attack_post_plant_win_rate)],
                ]}
            />
<div className="split scout-readout"><Panel title="Observed patterns"><Patterns data={rows(r.patterns)}/></Panel>
 <Panel title="Areas to investigate"><Patterns data={rows(r.weaknesses)}/></Panel></div>
 <Panel title="Performance by map">
                <MapRates data={t} />
                <Limits row={t} />
            </Panel>
            {(rows(t.opponent_breakdown).length > 0 || rows(t.top_compositions).length > 0) && (
                <Panel title="Matchup history">
                    <Opponents data={t} />
                </Panel>
            )}
            <Panel title="Evidence behind the numbers">
                <p>
                    Series measures count whole series. Map and side filters apply to the eligible games and
                    rounds within them.
                </p>
                <Table
                    caption="Metric definitions"
                    data={rows(t.metrics)}
                    cols={[
                        ['Metric', (x) => label(x.name)],
                        ['Value', (x) => (/rate|share/.test(text(x.name)) ? pct(x.value) : fmt(x.value))],
                        ['Sample', 'sample_size'],
                        ['Reliability', (x) => <Status value={x.reliability} />],
                        [
                            'Evidence',
                            (x) => (
                                <Inspect
                                    title={label(x.name)}
                                    row={{
                                        ...x,
                                        effective_filters: t.effective_filters,
                                        dataset_version: r.dataset_commit_sha,
                                    }}
                                />
                            ),
                        ],
                    ]}
                />
            </Panel>
            <Panel title="Historical series results">
<FormStrip results={rows(t.recent_series)}/>
                <Limits row={r} />
            </Panel>
            {rows(r.unavailable_capabilities).map((x) => (
                <Notice key={text(x.capability)}>
                    {label(x.capability)} · {text(x.reason)}
                </Notice>
            ))}
        </State>
    )
}
function Patterns({ data }: { data: Row[] }) {
    return data.length ? (
        data.slice(0, 6).map((x, i) => (
<div className="item pattern" key={i}>
                <div>
{x.player_id!=null&&<EntityName kind="player" id={x.player_id} name={x.player_name}/>} 
                    {text(x.title) || text(x.description) || label(x.metric_name)}
                    <small>
                        {label(x.classification)} · n = {fmt(x.sample_size)} · Observed{' '}
                        {fmt(x.observed_value)} / baseline {fmt(x.baseline_value)}
                    </small>
                </div>
{text(x.recommendation)&&<p>{text(x.recommendation)}</p>}<Inspect row={x}/>
            </div>
        ))
    ) : (
        <Notice>Insufficient evidence for this scope.</Notice>
    )
}
function CastTiming({ data }: { data: Row }) {
    const lo = number(data.p25_seconds_from_round_start)
    const mid = number(data.median_seconds_from_round_start)
    const hi = number(data.p75_seconds_from_round_start)
    if (lo == null || mid == null || hi == null || lo < 0 || lo > mid || mid > hi) return null
    const pos = (v: number) => (hi === 0 ? 0 : (100 * v) / hi)
    return (
        <figure className="timing-detail">
            <figcaption>Time from round start</figcaption>
            <dl className="quartiles">
                <div>
                    <dt>25th percentile</dt>
                    <dd>{fmt(lo)} s</dd>
                </div>
                <div>
                    <dt>Median</dt>
                    <dd>{fmt(mid)} s</dd>
                </div>
                <div>
                    <dt>75th percentile</dt>
                    <dd>{fmt(hi)} s</dd>
                </div>
            </dl>
            <svg aria-hidden="true" viewBox="-1 0 102 28" className="spread" preserveAspectRatio="none">
                <line x1="0" x2="100" y1="14" y2="14" vectorEffect="non-scaling-stroke" />
                <rect x={pos(lo)} y="5" height="18" width={pos(hi) - pos(lo)} />
                <path d={'M' + pos(mid) + ' 1v26'} />
            </svg>
            <small>
                Middle 50% of timed activations · {fmt(data.timestamped_casts)} timed ·{' '}
                {fmt(data.missing_or_negative_offset_casts)} missing or negative offsets
            </small>
        </figure>
    )
}
function Utility({ team }: { team: string }) {
    const { s, p } = useApp(),
        ability = p.get('ability') || '',
        agent = p.get('agent') || ''
    const q = useData(`/utility/teams/${id(team)}/overview`, {
            map_id: s.map,
            side: s.side,
            agent_id: agent,
        }),
        u = q.data,
        c = obj(u.dataset_coverage),
        t = obj(u.timing_analysis)
    const usage = rows(u.agent_ability_overview),
        maxCasts = peak(usage, 'cast_count')
    const outcomes = obj(u.outcome_analysis),
        associations = rows(outcomes.pattern_associations)
    const refs = useData(s.map ? '/utility/placements' : undefined, {
        map_id: s.map,
        team_id: team,
        side: s.side,
        ability_id: ability,
    })
    return (
        <>
            <div className="row">
                {agent && <button onClick={() => update({ agent: '' })}>Agent · {label(agent)} ×</button>}
                {ability && (
                    <button onClick={() => update({ ability: '' })}>Ability · {label(ability)} ×</button>
                )}
            </div>
            {ability && (
                <Notice>
                    Ability selection filters the usage table and recurring origins only. Other totals cover
                    all abilities for the selected agent scope.
                </Notice>
            )}
            <State q={q}>
                <ScopeNotice data={u} />
{usage.length>0&& <div className="usage-select">
 <label>{agent&&<AgentPortrait id={agent}/>}Agent<select value={agent} onChange={e=>update({agent:e.target.value,ability:''})}>
 <option value="">All agents</option>{[...new globalThis.Map(usage.filter(r=>r.agent_id).map(r=>[text(r.agent_id),text(r.agent_name)||label(r.agent_id)]))].map(([v,n])=><option key={v} value={v}>{n}</option>)}</select></label>
 <label>{ability&&<AbilityIcon id={ability}/>}Ability<select value={ability} onChange={e=>update({ability:e.target.value})}>
 <option value="">All abilities</option>{[...new globalThis.Map(usage.filter(r=>r.ability_id).map(r=>[text(r.ability_id),text(r.ability_name)||label(r.ability_id)]))].map(([v,n])=><option key={v} value={v}>{n}</option>)}</select></label>
 <small>Agent applies to the overview. Ability narrows usage and recurring origins.</small></div>}
                <Metrics
                    source={c}
                    items={[
                        ['Activations', c.total_casts],
                        ['Eligible rounds', c.eligible_rounds],
                        ['In bounds', c.in_grid_casts],
                        ['Median offset (s)', t.median_seconds_from_round_start],
                    ]}
                />
                <div className="split">
                    <Panel title="Activation timing">
                        <Suspense fallback={<Loading chart />}>
                            <Chart
                                unit="Activations per 10 seconds"
                                values={rows(t.histogram_10s_bins).map((x) => [
                                    text(x.bin_label),
                                    number(x.count) ?? null,
                                ])}
                            />
                        </Suspense>
                        <CastTiming data={t} />
                    </Panel>
                    <Panel title="Activation density">
                        {s.map ? (
                            <MapView
                                key={location.search}
                                grid={obj(u.activation_heatmap)}
                                kind="Activation origin"
                            initialStyle="ridges"
                            />
                        ) : (
                            <Notice>Choose a single map to see activation origins.</Notice>
                        )}
                    </Panel>
                </div>
                <Panel title="Ability usage">
                    <p>
                        Select an agent to scope the overview or an ability to narrow the table and recurring
                        origins.
                    </p>
                    <Table
                        caption="Ability usage"
                        sort={{
                            Casts: 'cast_count',
                            Rounds: 'rounds_with_cast',
                            'Median (s)': 'median_round_offset_s',
                        }}
                        data={usage.filter((r) => !ability || r.ability_id === ability)}
                        cols={[
                            [
                                'Agent',
                                (x) => (
                                    <button
                                        className="link"
                                        onClick={() => update({ agent: text(x.agent_id), ability: '' })}
                                    >
<EntityName kind="agent" id={x.agent_id} name={x.agent_name}/>
                                    </button>
                                ),
                            ],
                            [
                                'Ability',
                                (x) => (
                                    <button
                                        className="link"
                                        onClick={() => update({ ability: text(x.ability_id) })}
                                    >
<EntityName kind="ability" id={x.ability_id} name={x.ability_name}/>
                                    </button>
                                ),
                            ],
                            ['Casts', (x) => <Measure value={x.cast_count} max={maxCasts} />],
                            ['Rounds', 'rounds_with_cast'],
                            ['Median (s)', 'median_round_offset_s'],
                            [
                                'Source',
                                (x) => <Inspect row={{ ...x, effective_filters: u.effective_filters }} />,
                            ],
                        ]}
                    />
                </Panel>
                <Panel title="Sequences">
                    {rows(u.sequences).length > 0 && (
                        <p>
                            Ordered activations in the same window. Timing alone cannot establish team intent.
                        </p>
                    )}
                    <Table
                        data={rows(u.sequences)}
                        caption="Observed ability sequences"
                        limit={5}
                        cols={[
                            [
                                'Activation order',
                                (x) => (
                                    <span className="flow-pair">
                                        {label(x.first_ability_id)}
                                        <ArrowRight aria-label="followed by" />
                                        {label(x.second_ability_id)}
                                    </span>
                                ),
                            ],
                            ['Window (s)', 'window_seconds'],
                            ['Median gap (s)', 'median_gap_seconds'],
                            [
                                'Occurrences',
                                (x) => (
                                    <Measure
                                        value={x.occurrences}
                                        max={peak(rows(u.sequences), 'occurrences')}
                                    />
                                ),
                            ],
                            ['Rounds', 'rounds_with_sequence'],
                            ['Context', (x) => <Inspect row={x} />],
                        ]}
                    />
                </Panel>
                {associations.length > 0 && (
                    <Panel title="Round outcomes by utility pattern">
                        <p>
                            Compare rounds with and without each observation. These are associations. Other
                            round conditions may differ.
                        </p>
                        <Table
                            caption="Utility pattern comparisons"
                            data={associations}
                            limit={6}
                            cols={[
                                ['Pattern', 'pattern_label'],
                                ['Side', (x) => label(x.side)],
                                [
                                    'Win rate with',
                                    (x) => <Measure rate max={1} value={x.round_win_rate_with} />,
                                ],
                                ['Rounds with', 'rounds_with_pattern'],
                                [
                                    'Win rate without',
                                    (x) => (
                                        <Measure alternate rate max={1} value={x.round_win_rate_without} />
                                    ),
                                ],
                                ['Rounds without', 'rounds_without_pattern'],
                                [
                                    'Evidence',
                                    (x) => (
                                        <Inspect
                                            row={{
                                                ...x,
                                                dataset_version: outcomes.dataset_commit_sha,
                                                effective_filters: outcomes.effective_filters,
                                                limitations: outcomes.limitations,
                                            }}
                                        />
                                    ),
                                ],
                            ]}
                        />
                        <Limits row={outcomes} />
                    </Panel>
                )}
                {s.map && (
                    <Panel title="Recurring cast origins">
                        <State q={refs}>
                            <p>
                                Reference groups, across agents. Inspect a group to open the recorded rounds.
                            </p>
                            <Table
                                data={rows(refs.data.entries)}
                                caption="Activation reference groups"
                                cols={[
                                    ['Ability', 'ability_name'],
                                    ['Side', 'side'],
                                    ['Phase', 'round_phase'],
                                    ['Time', 'time_bucket_s'],
                                    ['Observations', 'observation_count'],
                                    ['Rounds', (x) => <Inspect row={x} />],
                                ]}
                            />
                        </State>
                    </Panel>
                )}
                <Notice>
                    Only the point of activation is recorded. Landing and effect coordinates are unavailable.
                </Notice>
                <Limits row={u} />
            </State>
        </>
    )
}
function Operator({ team, player }: { team: string; player: string }) {
    const { s } = useApp(),
        q = useData(
            player ? `/operator/players/${id(player)}/profile` : `/operator/teams/${id(team)}/overview`,
            { map_id: s.map, side: s.side },
        ),
        v = q.data,
        c = obj(v.profile),
        o = obj(v.openings),
        e = obj(v.engagements_summary)
    return (
        <State q={q}>
            <ScopeNotice data={c} />
<div className="specialist-strip"><WeaponIcon id="operator" name="Operator"/><EntityAvatar kind={player?'player':'team'} id={player||team} name={c.player_name||c.team_name} source={c.source_label}/><div><strong>{text(c.player_name||c.team_name,player?'Player scope':'Team scope')}</strong><small>Operator records · {label(s.map)||'All maps'}</small></div>
 <Link to={player?'/compare?kind=players&a='+id(player):contextUrl('/compare',team,s.map)}>Compare profiles <Swords/></Link></div>
            <Metrics
                source={c}
                items={[
                    ['Possessions', c.possession_count],
                    ['Kills', c.kill_count],
                    ['Damage events', c.damage_event_count],
                    ['Eligible rounds', c.eligible_round_count],
                ]}
            />
            <div className="split">
                <Panel title={player ? 'Profile evidence' : 'Freeze-time positions'}>
                    {player ? (
                        <Patterns data={rows(v.patterns)} />
                    ) : s.map ? (
                        <MapView
                            key={location.search}
                            kind="Operator possession at freeze time"
                            initialStyle="stems"
                            grid={obj(v.positioning_heatmap)}
                        />
                    ) : (
                        <Notice>Select a map for the position grid.</Notice>
                    )}
                </Panel>
                <Panel title="Historical observations">
                    <Distribution
                        entries={Object.entries(obj(c.kills_by_side)).map(([k, v]) => [label(k), v])}
                        unit="Operator kills by side"
                    />
                    <Distribution
                        entries={Object.entries(obj(c.kills_by_round_phase)).map(([k, v]) => [label(k), v])}
                        unit="Operator kills by round phase"
                    />
                    {probability(c.possession_round_win_rate) != null && (
<><p>Rounds won with possession · {pct(c.possession_round_win_rate)}</p><ConfidenceBand score={c.possession_round_win_rate} bounds={c.possession_wilson_95_ci}/></>
                    )}
                    <Table
                        caption="Operator observations"
                        data={[c, e, o, obj(v.economy)].flatMap((x) =>
                            Object.entries(x)
                                .filter(
                                    ([k, v]) =>
                                        typeof v === 'number' &&
                                        /kills|damage|possess|loadout|conversion/.test(k),
                                )
                                .map(([k, v]) => ({ metric: label(k), value: v, source: x })),
                        )}
                        cols={[
                            ['Measure', 'metric'],
                            ['Value', 'value'],
                            ['Evidence', (x) => <Inspect row={obj(x.source)} />],
                        ]}
                    />
                </Panel>
            </div>
            {!player && (
                <Panel title="Statistical patterns">
                    <Patterns data={rows(v.patterns)} />
                </Panel>
            )}
            <Notice>
                Positions record freeze-time possession only. Purchase, equip and firing events are
                unavailable.
            </Notice>
            <Limits row={c} />
        </State>
    )
}
function Maps() {
    const { s, keyId, p } = useApp(),
        map = keyId || s.map,
        kind = p.get('layer') === 'operator' ? 'operator' : 'utility',
        size = p.get('size') || '500'
    const q = useData(map ? `/${kind}/heatmap` : undefined, {
            map_id: map,
            team_id: s.team,
            cell_size_cm: size,
        }),
        data = q.data
    if (!map) return <MapList />
    return (
        <>
<div className="filters layer-pick"><Layers3 aria-hidden="true"/>
                <label>
                    Layer
                    <select value={kind} onChange={(e) => update({ layer: e.target.value })}>
                        <option value="utility">Ability activations</option>
                        <option value="operator">Freeze-time possession · all equipment</option>
                    </select>
                </label>
                <label>
                    Requested bin width
                    <select value={size} onChange={(e) => update({ size: e.target.value })}>
                        {[250, 500, 1000, 1500].map((x) => (
                            <option key={x} value={x}>
                                {x} cm
                            </option>
                        ))}
                    </select>
                </label>
            </div>
            <State q={q}>
                <Panel title={label(map) + ' · ' + label(data.observation_category)}>
                    <ScopeNotice data={obj(data.grid_response)} />
                    {kind === 'operator' && (
                        <p>
                            All recorded possessions at freeze time. The{' '}
                            <Link to={contextUrl('/operator', s.team, map)}>Operator Profiler</Link> limits
                            its position grid to the Operator.
                        </p>
                    )}
                    <MapView
                        key={location.search}
                        grid={obj(data.grid_response)}
                        kind={label(data.observation_category)}
                        initialStyle={p.get('view')==='ridges'?'ridges':kind==='operator'?'stems':'bubbles'}
                        startIn3D={p.get('view')==='ridges'}
                        large
                    />
                    <p>
                        Requested width controls the grid resolution. Cell edges follow the observed map
                        bounds.
                    </p>
                    <Limits row={obj(data.grid_response)} />
                    <Limits row={data} />
                </Panel>
            </State>
            <Notice>
                Unverified site boundaries, movement paths, ability effects and firing locations are
                unavailable.
            </Notice>
        </>
    )
}
function MapList() {
    const q = useData('/maps')
    return (
        <State q={q}>
<Panel title="Select a coordinate space" className="map-index"><div className="map-options">
                {rows(q.data.items).map((r) => (
                    <button
className="item map-option"
                        key={text(r.map_id)}
                        onClick={() => update({ map: text(r.map_id) })}
                    >
<MapThumbnail id={r.map_id} name={r.name}/><strong>{label(r.name)}</strong>
                        <Measure value={r.games_played} max={peak(rows(q.data.items), 'games_played')} />
                        <small>games</small>
                        <ArrowRight />
                    </button>
                ))}
</div>{!rows(q.data.items).length&&<Notice>No recorded maps are available.</Notice>}</Panel>
        </State>
    )
}
function Compare() {
    const { p, s } = useApp(),
        kind = p.get('kind') || 'teams',
        player = kind === 'players',
        a = p.get('a') || s.team,
        b = p.get('b') || '',
        same = kind === 'period' || kind === 'maps'
    const x = useData(a ? (player ? `/players/${id(a)}/overview` : `/teams/${id(a)}/overview`) : undefined, {
            map_id: s.map,
            last_series: s.period,
            side: s.side,
        }),
        other = same ? a : b
    const y = useData(
        other ? (player ? `/players/${id(other)}/overview` : `/teams/${id(other)}/overview`) : undefined,
        {
            map_id: kind === 'maps' ? p.get('otherMap') : s.map,
            last_series: kind === 'period' ? p.get('otherLast') : s.period,
            side: s.side,
        },
    )
    const source = (r: Row) => (r.team_overview ? obj(r.team_overview) : r),
        left = source(x.data),
        right = source(y.data),
        maps = useData('/maps')
    const names = player
        ? [
              'games_played',
              'rounds_played',
              'kills',
              'assists',
              'damage_per_round',
              'opening_duel_win_rate',
              'operator_possessions',
          ]
        : ['games_played', 'games_won', 'rounds_played', 'rounds_won']
    return (
        <>
            <Title
                title="Compare"
                detail="Historical samples may overlap. Inspect the denominators before comparing results."
            />
            <div className="tabs">
                {['teams', 'players', 'maps', 'period'].map((k) => (
                    <button key={k} aria-pressed={k === kind} onClick={() => go('/compare?kind=' + k)}>
                        {label(k)}
                    </button>
                ))}
            </div>
<div className="filters contestants"><div className="versus-slot"><span>Sample A</span>
                <Picker
                    kind={player ? 'players' : 'teams'}
                    value={a}
                    title="First selection"
                    choose={(v) => update({ a: v })}
                />
</div><strong className="vs-type" aria-hidden="true">VS</strong><div className="versus-slot"><span>Sample B</span>{same ? (
                    kind === 'period' ? (
                        <label>
                            Second period
                            <select
                                value={p.get('otherLast') || ''}
                                onChange={(e) => update({ otherLast: e.target.value })}
                            >
                                <option value="">Full history</option>
                                {[5, 10, 20].map((k) => (
                                    <option key={k} value={k}>
                                        Last {k}
                                    </option>
                                ))}
                            </select>
                        </label>
                    ) : (
                        <label>
                            Second map
                            <select
                                value={p.get('otherMap') || ''}
                                onChange={(e) => update({ otherMap: e.target.value })}
                            >
                                <option value="">All maps</option>
                                {rows(maps.data.items).map((m) => (
                                    <option key={text(m.map_id)}>{text(m.map_id)}</option>
                                ))}
                            </select>
                        </label>
                    )
                ) : (
                    <Picker
                        kind={player ? 'players' : 'teams'}
                        title="Second selection"
                        value={b}
                        choose={(v) => update({ b: v })}
                    />
                )}
</div></div>
            <Filters mapOnly side last />
            {a && other ? (
                <State q={x}>
                    <State q={y}>
                        <Panel title="Comparison">
<Pair a={{...left,[player?'player_id':'team_id']:a}} b={{...right,[player?'player_id':'team_id']:other}} fields={names} suffixes={kind==='maps'?[label(s.map)||'All maps',label(p.get('otherMap'))||'All maps']:kind==='period'?[s.period?'Last '+s.period:'Full history',p.get('otherLast')?'Last '+p.get('otherLast'):'Full history']:undefined}/>
                            <Table
                                caption="Side by side measures"
                                data={names.map((k) => ({ metric: label(k), a: left[k], b: right[k] }))}
                                cols={[
                                    ['Metric', 'metric'],
                                    ['A · ' + text(left.team_name ?? left.player_name), 'a'],
                                    ['B · ' + text(right.team_name ?? right.player_name), 'b'],
['A − B',r=>{const a=number(r.a),b=number(r.b);return a==null||b==null?'—':fmt(a-b)}],
                                ]}
                            />
                            <div className="row">
                                <Inspect title="Sample A" row={left} />
                                <Inspect title="Sample B" row={right} />
                            </div>
                            {!player && (
                                <>
                                    <h3>A · <EntityName kind="team" id={a} name={left.team_name}/></h3>
                                    <MapRates data={left} />
                                    <h3>B · <EntityName kind="team" id={other} name={right.team_name}/></h3>
                                    <MapRates data={right} />
                                </>
                            )}
                        </Panel>
                    </State>
                </State>
            ) : (
<div className="compare-empty"><Swords/><h2>Choose both samples to compare.</h2><p>{kind==='players'?'Select two players to compare their recorded games, duels and damage.':same?'Select a team, then choose the two scopes above.':'Pick an opponent for each side to compare round and map results.'}</p></div>
            )}
        </>
    )
}
export default function Analysis() {
    const { page, s, keyId, can } = useApp()
    useEffect(() => {
        if (keyId && ['scouting', 'maps'].includes(page)) {
            const p = new URLSearchParams(location.search)
            p.set(page === 'maps' ? 'map' : 'team', keyId)
            go('/' + page + '?' + p, true)
        }
    }, [keyId, page])
    if (page === 'dashboard') return <Dashboard />
    if (page === 'compare') return <Compare />
    const team = s.team,
        op = page === 'operator',
        player = op ? keyId : '',
        maps = page === 'maps'
    const target = (path: string) =>
        contextUrl('/' + path, team, s.map, { side: !['maps', 'coach'].includes(path) ? s.side : '', player })
    return (
        <>
            <Title
                title={
                    maps
                        ? 'Tactical Maps'
                        : op
                          ? 'Operator Profiler'
                          : page === 'utility'
                            ? 'Utility Intelligence'
                            : 'Opponent Scouting'
                }
                detail={
                    maps
                        ? 'Historical coordinate space · centimetres'
                        : 'Historical observations · ' +
                          (s.period && page === 'scouting'
                              ? 'Last ' + s.period + ' series'
                              : 'Full available history')
                }
            >
                {can('conversations:manage') && (
                    <Link className="btn" to={target('coach')}>
                        <MessageSquare />
                        Ask Coach
                    </Link>
                )}
                {team && can('workflows:create') && (
                    <Link className="primary" to={target('workflows')}>
                        Launch workflow
                        <ArrowRight />
                    </Link>
                )}
            </Title>
            <Filters side={!maps} last={page === 'scouting'} mapOnly={!!player} />
            {op && (
                <div className="filters">
                    <Picker
                        kind="players"
                        title="Player"
                        value={player}
                        choose={(v) => go('/operator/' + id(v) + query({ map: s.map, side: s.side }))}
                    />
                    {player && <Link to="/operator">Return to team scope</Link>}
                </div>
            )}
            {team && (
                <div className="tabs">
                    {['scouting', 'utility', 'operator', 'maps'].map((k) => (
                        <Link key={k} aria-current={k === page ? 'page' : undefined} to={target(k)}>
                            {label(k)}
                        </Link>
                    ))}
                </div>
            )}
            {s.period && (
                <small>
                    The recent-series limit applies only to scouting. Other modules use their stated
                    historical coverage.
                </small>
            )}
            {!s.invalid &&
                (maps ? (
                    <Maps />
                ) : !team && !player ? (
<Panel title={op?'Choose a team to profile':page==='utility'?'Select a team for ability analysis':'Choose an opponent'} className="scout-select" action={<Link to="/teams">All teams <ArrowUpRight/></Link>}>
 <SquadSelect select={v=>update({team:v})}/>
 </Panel>
                ) : op ? (
                    <Operator team={team} player={player} />
                ) : page === 'utility' ? (
                    <Utility team={team} />
                ) : (
                    <Scout team={team} />
                ))}
        </>
    )
}
