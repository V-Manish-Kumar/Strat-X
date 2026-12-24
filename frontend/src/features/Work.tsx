import { TeamLogo, EntityName, EntityAvatar } from '../components/EntityAvatar'
import { useState, useEffect, useRef } from 'react'
import { ArrowUpRight, Copy, CornerDownLeft, Radar, Route, ScanSearch, ShieldCheck } from 'lucide-react'
import { ReportPreview } from '../components/Records'
import { TaskGraph } from '../components/Analytics'
import './operations.css'
import { Check, Download, FileText, Play, Plus, Send, Trash2, Waypoints } from 'lucide-react'
import { CoachHistory } from './CoachHistory'
import { request, send } from '../api/client'
import { useStream } from '../api/stream'
import { Measure } from '../components/Measures'
import { probability } from '../visuals'
import type { Schemas } from '../api/generated'
import {
    contextUrl,
    date,
    done,
    fileName,
    fmt,
    id,
    label,
    number,
    obj,
    rows,
    strings,
    text,
    type Row,
} from '../domain'
import {
    AiKeyPanel,
    Dialog,
    Facts,
    Filters,
    Inspect,
    Limits,
    Link,
    Markdown,
    Notice,
    Panel,
    Picker,
    ScopeNotice,
    State,
    Status,
    Table,
    Title,
    go,
    invalidate,
    update,
    useAction,
    useApp,
    useData,
} from '../core'
function Support({ refs }: { refs: unknown }) {
    const { inspect } = useApp()
    return (
        <div className="row">
            {strings(refs)
                .slice(0, 24)
                .map((ref, i) => {
                    const [type, ...rest] = ref.split(':'),
                        key = rest.join(':')
if(key&&['team','player','agent','ability','map','weapon','tournament'].includes(type)){
const entity=<span className="entity-ref"><EntityAvatar kind={type as 'team'|'player'|'agent'|'ability'|'map'|'weapon'|'tournament'} id={key}/>{ref}</span>
return type==='team'||type==='player'?<Link key={i} to={'/'+type+'s/'+id(key)}>{entity}</Link>:<span key={i}>{entity}</span>
}
                    return key && ['series', 'round', 'match'].includes(type) ? (
                        <Link key={i} to={(type === 'round' ? '/replay/' : '/matches/') + id(key)}>
                            {ref}
                        </Link>
                    ) : (
                        <button
                            className="tag"
                            key={i}
                            onClick={() =>
                                inspect('Evidence reference', { evidence_id: ref, source_category: type })
                            }
                        >
                            {ref}
                        </button>
                    )
                })}
        </div>
    )
}
function List({ title, values }: { title: string; values: unknown }) {
    const items = strings(values)
    return items.length ? (
        <>
            <h3>{title}</h3>
            <ul>
                {items.map((v, i) => (
                    <li key={i}>{v}</li>
                ))}
            </ul>
        </>
    ) : null
}
function Findings({ data }: { data: Row }) {
    const recs = rows(data.recommendations),
        findings = rows(data.findings),
        verified = obj(data.verification)
    return (
        <>
            {verified.overall_status != null && (
                <Panel title="Verification" action={<Status value={verified.overall_status} />}>
                    <Facts row={verified} />
                    <List title="Flags" values={verified.flagged_issues} />
                    {rows(verified.conflicts).map((x, i) => (
                        <Facts key={i} row={x} />
                    ))}
                </Panel>
            )}
            {findings.length > 0 && (
                <Panel title="Findings">
                    {findings.map((x, i) => (
                        <article key={i}>
                            <h3>{text(x.title)}</h3>
                            <p>{text(x.interpretation)}</p>
                            <Facts row={obj(x.numerical_metrics)} />
                            <Inspect row={x} />
                            <Support refs={x.evidence_references} />
                            <Limits row={x} />
                        </article>
                    ))}
                </Panel>
            )}
            {recs.length > 0 && (
                <Panel title="Practice recommendations">
                    {[...new Set(recs.map((x) => text(x.priority_tier)))].map((t) => (
                        <section key={t}>
                            <h3>{t || 'For review'}</h3>
                            {recs
                                .filter((x) => text(x.priority_tier) === t)
                                .map((x, i) => (
                                    <article key={i}>
                                        <h3>{text(x.title)}</h3>
                                        <Status value={x.evidence_strength} />
                                        <p>{text(x.proposed_action)}</p>
                                        <p>{text(x.tactical_rationale)}</p>
                                        <Support refs={x.supporting_evidence} />
                                        <details>
                                            <summary>Assumptions & alternatives</summary>
                                            <Facts
                                                row={x}
                                                fields={[
                                                    'tactical_objective',
                                                    'expected_qualitative_benefit',
                                                    'map_id',
                                                    'side',
                                                ]}
                                            />
                                            <List title="Assumptions" values={x.required_assumptions} />
                                            <List title="Trade-offs" values={x.potential_disadvantages} />
                                            <List title="Alternatives" values={x.alternative_approaches} />
                                            <Facts row={obj(x.supporting_metrics)} />
                                        </details>
                                    </article>
                                ))}
                        </section>
                    ))}
                </Panel>
            )}
        </>
    )
}
function Builder() {
    const { s, can, p, caps } = useApp(),
        a = useAction(),
        catalog = useData('/agents/workflows'),
        runs = useData('/workflows', {}, 12000),
        [kind, pick] = useState('opponent_scouting'),
        [review, check] = useState(false),
        [cutoff, setDate] = useState(''),
        [goal, setGoal] = useState('Scout the selected opponent and summarize evidence and limitations.')
    const types = rows(catalog.data.items),
        service = obj(caps.agent_workflows),
        blocked = service.status && service.status !== 'AVAILABLE',
        key = useRef({ payload: '', id: '' })
    function submit() {
        void a.run(async (signal) => {
            const body: Schemas['WorkflowCreateV1Request'] = {
                query: goal.trim(),
                workflow_type: kind,
                team_id: s.team || null,
                opponent_id: p.get('opponent'),
                map_id: s.map || null,
                player_id: p.get('player'),
                side: s.side === 'ATTACK' || s.side === 'DEFENCE' ? s.side : null,
                require_human_review: review,
                as_of_date: cutoff ? cutoff + 'T23:59:59Z' : null,
            }
            const payload = JSON.stringify(body)
            if (payload !== key.current.payload) key.current = { payload, id: crypto.randomUUID() }
            const r = await send('/workflows', body, 'POST', signal, key.current.id)
            invalidate('/workflows', '/dashboard')
            go('/workflows/' + id(r.workflow_id))
        })
    }
    return (
        <>
            <Title
                title="Agent Workflows"
                detail="Run a historical analysis and follow the recorded steps."
            />
            {text(service.status) === 'REQUIRES_CONFIGURATION' && <AiKeyPanel compact />}
            <Panel
                title="New workflow"
                className="workflow-builder"
                action={<Status value={service.status} />}
            >
<div className="workflow-input"><div><h3><ScanSearch/> Analysis scope</h3><Filters side />
</div><State q={catalog}><div className="workflow-config">
                    <div className="filters">
                        <label>
                            Workflow type
                            <select value={kind} onChange={(e) => pick(e.target.value)}>
                                {types.map((x) => (
                                    <option key={text(x.workflow_type)} value={text(x.workflow_type)}>
                                        {label(x.workflow_type)}
                                    </option>
                                ))}
                            </select>
                        </label>
                        <label>
                            Historical cutoff (UTC)
                            <input type="date" value={cutoff} onChange={(e) => setDate(e.target.value)} />
                        </label>
                        {kind.includes('comparison') && (
                            <Picker
                                title="Second team"
                                kind="teams"
                                value={p.get('opponent') || ''}
                                choose={(v) => update({ opponent: v })}
                            />
                        )}
                        <Picker
                            title="Player"
                            kind="players"
                            value={p.get('player') || ''}
                            choose={(v) => update({ player: v })}
                        />
                    </div>
<p>{text(types.find((t) => t.workflow_type === kind)?.description)}</p></div><div className="instructions"><h3><Route/> Instructions</h3>
                    <label>
                        Analysis objective
                        <textarea
                            rows={3}
                            value={goal}
                            maxLength={1500}
                            onChange={(e) => setGoal(e.target.value)}
                        />
                    </label>
                    {can('workflows:review') && (
                        <label className="check">
                            <input
                                type="checkbox"
                                checked={review}
                                onChange={(e) => check(e.target.checked)}
                            />
                            Require human review
                        </label>
                    )}
                    {!!blocked && <Notice>{text(service.reason)}</Notice>}
                    {!s.team && kind !== 'direct_question' && <small>Choose the team to analyze.</small>}
                    {kind === 'map_preparation' && !s.map && (
                        <small>A map is required for map preparation.</small>
                    )}
                    {a.error && <Notice alert>{a.error}</Notice>}
                    <button
                        className="primary"
                        onClick={submit}
                        disabled={
                            a.busy ||
                            !!blocked ||
                            (kind.includes('comparison') &&
                                (!p.get('opponent') || p.get('opponent') === s.team)) ||
                            !types.some((x) => x.workflow_type === kind) ||
                            s.invalid ||
                            goal.trim().length < 3 ||
                            (!s.team && kind !== 'direct_question') ||
                            (!s.map && kind === 'map_preparation')
                        }
                    >
                        <Play />
                        {a.busy ? 'Submitting…' : 'Start workflow'}
</button>
</div></State></div>
            </Panel>
            <Panel title="Run history">
                <State q={runs}>
                    <Table
                        caption="Workflow history"
                        data={rows(runs.data.items)}
                        none="No runs yet."
                        cols={[
                            [
                                'Workflow',
                                (x) => (
                                    <Link to={'/workflows/' + id(x.workflow_id)}>
                                        {label(x.workflow_type)}
                                    </Link>
                                ),
                            ],
                            ['Status', (x) => <Status value={x.status} />],
                            ['Started', (x) => date(x.created_at, true)],
                            ['Steps', 'completed_steps'],
                        ]}
                    />
                </State>
            </Panel>
        </>
    )
}
function Monitor({ k }: { k: string }) {
    const { can } = useApp(),
        a = useAction(),
        [finished, stop] = useState(false),
        [note, set] = useState(''),
        [ack, tick] = useState(false)
    const base = `/workflows/${id(k)}` as const,
        q = useData(base, {}, finished ? undefined : 3500),
        w = q.data,
        stream = useStream(k),
        review = w.status === 'WAITING_FOR_REVIEW',
        result = useData(done(w.status) || review ? `${base}/result` : undefined),
        r = obj(result.data.result),
        plan = obj(r.plan),
        report = obj(r.report)
    useEffect(() => {
        stop(done(w.status))
        if (done(w.status)) invalidate('/reports', '/dashboard')
    }, [w.status])
    function change(cmd: 'review' | 'resume' | 'cancel', decision?: string) {
        void a.run(async (signal) => {
            await send(
                `${base}/${cmd}`,
                decision ? { decision, note, acknowledged_limitations: ack } : {},
                'POST',
                signal,
            )
            invalidate(base, '/dashboard')
            stop(false)
        })
    }
    return (
        <>
            <Title title="Workflow monitor" detail={k}>
                <Link to="/workflows" className="btn">
                    <Plus />
                    New workflow
                </Link>
                {!!w.report_id && (
                    <Link className="primary" to={'/reports/' + id(w.report_id)}>
                        <FileText />
                        Open report
                    </Link>
                )}
            </Title>
            <State q={q}>
<Panel title={label(w.workflow_type)} className="run-status" action={<Status value={w.status} />}>
<div className="row">
                        <span>
                            {fmt(w.completed_steps)} of {fmt(w.total_steps)} steps
                        </span>
                        <span>
                            {number(w.elapsed_seconds) != null
                                ? fmt(w.elapsed_seconds) + ' s elapsed'
                                : 'Duration pending'}
                        </span>
                        <span role="status">{stream.status}</span>
                        {!finished && can('workflows:cancel') && (
                            <button disabled={a.busy} onClick={() => change('cancel')}>
                                Cancel workflow
                            </button>
                        )}
                    </div>
                    {Number(w.total_steps) > 0 && (
                        <progress
                            aria-label="Workflow completion"
                            value={number(w.completed_steps)}
                            max={Number(w.total_steps)}
                        />
                    )}
                    {w.status === 'PARTIALLY_SUCCEEDED' && (
                        <Notice alert>
                            Partial result. Check the failed steps and limitations before using any finding.
                        </Notice>
                    )}
                    {w.status === 'FAILED' && (
                        <Notice alert>
                            Execution failed. Review the public events before starting another run.
                        </Notice>
                    )}
                    <p>{text(obj(report.analysis_scope).query)}</p>
{rows(plan.tasks).length>0&&<TaskGraph tasks={rows(plan.tasks)} failed={strings(r.failed_tasks)}/>}</Panel>
                <div className="split wide">
<Panel title="Agent activity" className="run-events" action={<Waypoints />}>
                        <ol className="timeline" aria-live="polite">
                            {stream.events.map((e) => (
<li key={e.seq_id} data-failure={/fail|error|cancel/i.test(e.event_type)||undefined}>
                                    <code className="sequence">#{e.seq_id}</code>
                                    <b>{label(e.agent_id || e.event_type.replaceAll('.', ' '))}</b>
                                    <small>{date(e.timestamp, true)}</small>
                                    <p>
                                        {e.summary.replace(
                                            /([A-Z]:\\|Traceback|OPENAI_API_KEY|Bearer ).*/i,
                                            '[private details omitted]',
                                        )}
                                    </p>
                                </li>
                            ))}
                        </ol>
                        {!stream.events.length && <p>Waiting for recorded events.</p>}
                    </Panel>
                    <Panel title="Execution plan">
                        {!rows(plan.tasks).length && (
                            <p>The server has not returned a task plan for this run.</p>
                        )}
                        {rows(plan.tasks).map((t) => (
                            <article key={text(t.task_id)}>
                                <h3>{label(t.assigned_agent)}</h3>
<p>{text(t.objective)}</p>{strings(t.dependencies).length>0&&<small>Requires {strings(t.dependencies).join(' · ')}</small>}
                                <small>{strings(t.required_tools).join(' · ')}</small>
                            </article>
                        ))}
                        <List title="Failed tasks" values={r.failed_tasks} />
                        <Facts row={obj(r.budget_usage)} />
                    </Panel>
                </div>
                {a.error && <Notice alert>{a.error}</Notice>}
                <State q={result}>
                    {rows(r.tool_executions).length > 0 && (
                        <Panel title="Tool execution">
                            <Table
                                caption="Public tool activity"
                                data={rows(r.tool_executions)}
                                cols={[
                                    ['Tool', 'tool_name'],
                                    ['Agent', 'agent_id'],
                                    ['Result', (x) => <Status value={x.status} />],
                                    ['ms', 'duration_ms'],
                                    ['References', (x) => <Support refs={x.evidence_refs} />],
                                ]}
                            />
                        </Panel>
                    )}
                    <Findings data={r} />
                    <Limits row={report} />
                </State>
                {review && (
                    <Panel title="Human review required">
                        {can('workflows:review') ? (
                            <>
                                <label>
                                    Review notes
                                    <textarea value={note} onChange={(e) => set(e.target.value)} />
                                </label>
                                <label className="check">
                                    <input
                                        type="checkbox"
                                        checked={ack}
                                        onChange={(e) => tick(e.target.checked)}
                                    />
                                    I have reviewed the evidence and limitations
                                </label>
                                <div className="row">
                                    {['APPROVED', 'REJECTED', 'REVISION_REQUESTED', 'ACKNOWLEDGED'].map(
                                        (d) => (
                                            <button
                                                key={d}
                                                disabled={
                                                    a.busy ||
                                                    (!ack && ['APPROVED', 'ACKNOWLEDGED'].includes(d))
                                                }
                                                onClick={() => change('review', d)}
                                            >
                                                {
                                                    (
                                                        {
                                                            APPROVED: 'Approve',
                                                            REJECTED: 'Reject',
                                                            REVISION_REQUESTED: 'Request revision',
                                                            ACKNOWLEDGED: 'Acknowledge',
                                                        } as Record<string, string>
                                                    )[d]
                                                }
                                            </button>
                                        ),
                                    )}
                                </div>
                            </>
                        ) : (
                            <Notice>This checkpoint requires a coach with access to this workflow.</Notice>
                        )}
                    </Panel>
                )}
                {w.human_review_status === 'REVISION_REQUESTED' && (
                    <button disabled={a.busy} onClick={() => change('resume')}>
                        Resume review
                    </button>
                )}
            </State>
        </>
    )
}
function Coach({ k }: { k: string }) {
 const draftField=useRef<HTMLTextAreaElement>(null)
 const { notify }=useApp()
 const [confirmCancel,confirm]=useState(false)
 function prepare(value:string){set(value);draftField.current?.focus()}
 async function copy(value:string){
 try{await navigator.clipboard.writeText(value);notify('Message copied')}catch{notify('Clipboard unavailable. Select the message to copy it.')}
 }
    const { s, p, caps, can } = useApp(),
        a = useAction(),
        [draft, set] = useState(p.get('ask') || ''),
        [pending, watch] = useState('')
    const msgs = useData(k ? `/conversations/${id(k)}/messages` : undefined, {}, pending ? 3500 : undefined),
        all = rows(msgs.data.messages),
        latest = all.at(-1)
    const active = pending || (latest?.role === 'user' ? text(latest.linked_workflow_id) : ''),
        run = useData(active ? `/workflows/${id(active)}` : undefined, {}, active ? 4000 : undefined)
    useEffect(() => {
        if (done(run.data.status)) {
            watch('')
            invalidate('/conversations/' + k + '/messages')
        }
    }, [run.data.status, k])
    function ask() {
        void a.run(async (signal) => {
            const ctx = { team_id: s.team || null, map_id: s.map || null, player_id: p.get('player') }
            const convo =
                k ||
                text(
                    (
                        await send(
                            '/conversations',
                            {
                                title: draft.trim().slice(0, 90),
                                selected_team_id: ctx.team_id,
                                selected_map_id: ctx.map_id,
                                selected_player_id: ctx.player_id,
                            },
                            'POST',
                            signal,
                        )
                    ).conversation_id,
                )
            const msg: Schemas['ConversationMessageCreateRequest'] = { content: draft.trim(), ...ctx }
            const sent = await send(`/conversations/${id(convo)}/messages`, msg, 'POST', signal)
            const key = text(obj(sent.workflow).workflow_id)
            invalidate('/conversations', '/workflows', '/dashboard')
            if (!k) go(contextUrl('/coach/' + id(convo), s.team, s.map, { player: p.get('player') }))
            else {
                set('')
                watch(key)
            }
        })
    }
    return (
        <>
            <Title
                title="AI Coach"
                detail="Ask about historical evidence. Review the context before sending."
            >
                <Link to="/coach" className="btn">
                    <Plus />
                    New conversation
                </Link>
            </Title>
            <div className="split coach">
                <CoachHistory sending={a.busy} />
<Panel title="Conversation" className="chat-room" action={<span className="coach-id"><img src="/mark.svg" width="22" height="22" alt=""/> STRAT-X Coach</span>}>
                    {text(obj(caps.ai_coaching).status) === 'REQUIRES_CONFIGURATION' ? (
                        <AiKeyPanel compact />
                    ) : (
                        <details>
                            <summary>
                                AI key settings · {text(obj(caps.ai_coaching).reason, 'Configured')}
                            </summary>
                            <AiKeyPanel compact />
                        </details>
                    )}
                    <State q={msgs}>
                        {all.map((msg) => (
                            <article
                                className="message"
                                data-role={msg.role === 'user' ? 'user' : 'coach'}
                                key={text(msg.message_id)}
                            >
<div className="message-author">{msg.role!=='user'&&<img src="/mark.svg" width="24" height="24" alt=""/>}<h3>{msg.role === 'user' ? 'You' : 'Coach'}</h3>
 {msg.created_at!=null&&<small>{date(msg.created_at,true)}</small>}
 <button className="icon" aria-label="Copy message" title="Copy message" onClick={()=>void copy(text(msg.content))}><Copy/></button>
 {msg.role==='user'&&<button className="link" disabled={!!draft.trim()} title="Use this question as a draft" onClick={()=>prepare(text(msg.content))}><CornerDownLeft/>Reuse</button>}</div>
 <Markdown value={msg.content} />
 {strings(msg.evidence_refs).length>0&&<details className="message-evidence"><summary><ShieldCheck/> Supporting evidence · {strings(msg.evidence_refs).length}</summary><Support refs={msg.evidence_refs}/></details>}
                                <Limits row={msg} />
                                {!!msg.linked_workflow_id && (
                                    <Link to={'/workflows/' + id(msg.linked_workflow_id)}>View workflow</Link>
                                )}
                            </article>
                        ))}
                        {!all.length && (
<div className="coach-intro"><img src="/mark.svg" width="42" height="40" alt=""/><h3>What are we preparing for?</h3>
 <p>Start with a question. Check the match evidence before changing your game plan.</p>
 <div className="suggest">{[
 s.team?'Scout the selected opponent'+(s.map?' on '+label(s.map):'')+'.':'Which teams have enough recent series to scout?',
 p.get('player')?'Review the selected player’s opening duels.':'Compare attack and defence results'+(s.map?' on '+label(s.map):'')+'.',
 'Which utility patterns have enough historical evidence?'
 ].map(t=><button key={t} onClick={()=>prepare(t)}>{t}<ArrowUpRight/></button>)}</div></div>
                        )}
                    </State>
                    {active && (
                        <State q={run}>
<div className="row processing" data-pending={!done(run.data.status)}><Radar aria-hidden="true"/>
                                <Status value={run.data.status} />
                                <Link to={'/workflows/' + id(active)}>Monitor</Link>
                                {can('workflows:cancel') && !done(run.data.status) && (
                                    <button
                                        disabled={a.busy}
onClick={()=>confirm(true)}
                                    >
                                        Cancel request
                                    </button>
                                )}
                            </div>
                        </State>
                    )}
{confirmCancel&&<Dialog title="Cancel this request?" close={()=>confirm(false)} busy={a.busy}>
 <p>This asks the active workflow to stop. Messages already saved stay in this conversation.</p>
 <div className="row"><button onClick={()=>confirm(false)} disabled={a.busy}>Keep running</button>
 <button className="primary" disabled={a.busy||!active||done(run.data.status)} onClick={()=>a.run(async(signal)=>{await send(`/workflows/${id(active)}/cancel`,{},'POST',signal);invalidate('/workflows');confirm(false)})}>Cancel request</button></div>{a.error&&<Notice alert>{a.error}</Notice>}</Dialog>}
 <div className="composer"><Filters />
                    <div className="row">
                        <Picker
                            title="Player"
                            kind="players"
                            value={p.get('player') || ''}
                            choose={(v) => update({ player: v })}
                        />
                        {!!k && <small>Empty fields inherit the conversation’s saved context.</small>}
                    </div>
                    <textarea
ref={draftField} aria-label="Question"
 onKeyDown={e=>{if((e.ctrlKey||e.metaKey)&&e.key==='Enter'&&!e.nativeEvent.isComposing){e.preventDefault();draftField.current?.closest('.composer')?.querySelector<HTMLButtonElement>('.submit-message')?.click()}}}
                        value={draft}
                        maxLength={1500}
                        onChange={(e) => set(e.target.value)}
                        placeholder="Ask a scouting question…"
                        rows={3}
                    />
                    {a.error && <Notice alert>{a.error}</Notice>}
<div className="send-line"><small>{draft.length} / 1,500 · Ctrl + Enter</small>
<button className="primary submit-message"
                        disabled={
                            a.busy ||
                            s.invalid ||
                            /^(BLOCKED|UNAVAILABLE|DISABLED|REQUIRES_CONFIGURATION)/.test(
                                text(obj(caps.ai_coaching).status),
                            ) ||
                            draft.trim().length < 3 ||
                            (!!active && !done(run.data.status))
                        }
                        onClick={ask}
                    >
                        <Send />
{a.busy?'Sending…':'Send question'}</button></div></div>
                </Panel>
            </div>
        </>
    )
}
function Reports() {
    const { s } = useApp(),
        q = useData('/reports', { limit: 100 }),
        [term, set] = useState(''),
        [title, name] = useState(''),
        a = useAction()
const [cards,showCards]=useState(true)
const filtered=rows(q.data.items).filter(x=>[x.title,x.map_id,x.verification_status,x.report_type,x.workflow_type].join(' ').toLowerCase().includes(term.trim().toLowerCase()))
return (
        <>
            <Title title="Scouting Report Studio" detail="Your historical analyses and verified evidence." />
            <Panel title="Create a scouting report" className="report-create">
                <Filters />
                <div className="row">
                    <input
                        aria-label="Report title"
                        placeholder="Report title"
                        value={title}
                        maxLength={256}
                        onChange={(e) => name(e.target.value)}
                    />
                    <button
                        className="primary"
                        disabled={s.invalid || !s.team || !title.trim() || a.busy}
                        onClick={() =>
                            a.run(async (signal) => {
                                const report = await send(
                                    '/reports',
                                    { team_id: s.team, map_id: s.map || null, title: title.trim() },
                                    'POST',
                                    signal,
                                )
                                invalidate('/reports', '/dashboard')
                                go('/reports/' + id(report.report_id))
                            })
                        }
                    >
                        <Plus />
                        {a.busy ? 'Preparing report…' : 'Create report'}
                    </button>
                </div>
                {a.error && <Notice alert>{a.error}</Notice>}
            </Panel>
<Panel title="Report library" className="report-shelf" action={<div className="switcher"><button aria-label="Report previews" title="Report previews" aria-pressed={cards} onClick={()=>showCards(true)}><FileText/></button><button aria-label="Report table" title="Report table" aria-pressed={!cards} onClick={()=>showCards(false)}><Waypoints/></button></div>}>
                <input
                    type="search"
                    placeholder="Find a report by title, map or status"
                    aria-label="Find a report"
                    value={term}
                    onChange={(e) => set(e.target.value)}
                />
                <State q={q}>
{cards?<div className="report-deck">{filtered.length?filtered.map(r=><ReportPreview key={text(r.report_id)} row={r}/>):<Notice>{term?'No matching reports. Try another title, map or status.':'Choose a team and enter a title to create your first report.'}</Notice>}</div>:<Table data={filtered}
                        none="No matching reports."
                        caption="Report library"
                        sort={{
                            Title: 'title',
                            Version: 'current_version',
                            Verification: 'verification_status',
                            Updated: 'updated_at',
                        }}
                        cols={[
                            ['Title', (x) => <Link to={'/reports/' + id(x.report_id)}>{x.team_id!=null&&<TeamLogo id={x.team_id} name={x.team_name} at={x.created_at}/>} {text(x.title)}</Link>],
                            ['Version', 'current_version'],
                            ['Verification', (x) => <Status value={x.verification_status} />],
                            ['Updated', (x) => date(x.updated_at, true)],
                        ]}
/>}
                </State>
            </Panel>
        </>
    )
}
function Report({ k }: { k: string }) {
    const { can, s, notify } = useApp(),
        path = `/reports/${id(k)}` as const,
        q = useData(path),
        ev = useData(`${path}/evidence`),
        x = q.data,
        c = obj(x.content),
        t = obj(c.team_overview),
        a = useAction(),
        [dialog, set] = useState(''),
        [title, name] = useState('')
    function download(fmt: 'json' | 'markdown' | 'csv') {
        void a.run(async (signal) => {
            const response = await request(`${path}/export`, { signal }, { fmt }),
                link = document.createElement('a')
            const data = await response.blob()
            link.href = URL.createObjectURL(data)
            link.download = fileName(text(x.title), fmt)
            link.click()
            setTimeout(() => URL.revokeObjectURL(link.href), 30000)
            notify('Export prepared')
        })
    }
    return (
        <State q={q}>
            <Title
                title={text(x.title)}
                detail={'Version ' + fmt(x.current_version) + ' · ' + date(x.updated_at, true)}
            >
                <button
                    onClick={() => {
                        name(text(x.title))
                        set('Rename')
                    }}
                >
                    Rename
                </button>
                <button aria-label="Delete report" onClick={() => set('Delete')}>
                    <Trash2 />
                </button>
            </Title>
<div className="row export-bar">
                <Status value={x.verification_status} />
                {can('reports:export') &&
                    (['markdown', 'json', 'csv'] as const).map((f) => (
                        <button key={f} onClick={() => download(f)} disabled={a.busy}>
                            <Download />
                            {f === 'markdown' ? 'Markdown' : f === 'csv' ? 'CSV metadata' : 'JSON'}
                        </button>
                    ))}
                <Link
                    to={contextUrl('/coach', text(x.team_id, s.team), text(x.map_id, s.map), {
                        ask: 'Explain the evidence for report ' + k + '.',
                    })}
                >
                    Ask Coach
                </Link>
            </div>
            {a.error && <Notice alert>{a.error}</Notice>}
            <ScopeNotice data={x} />
<Panel title="Preparation brief" className="brief" action={<span className="category-label">{[label(x.report_type||x.workflow_type),label(x.map_id)].filter(Boolean).join(' / ')}</span>}>
{(t.team_id??x.team_id)!=null&&<EntityName kind="team" id={t.team_id??x.team_id} name={t.team_name??x.team_name} at={x.created_at}/>}
                <Markdown value={x.markdown_text || c.executive_summary} />
                <Limits row={c} />
                <List title="Model limitations" values={c.model_limitations} />
                <List title="Omitted" values={c.omitted_unsupported_sections} />
            </Panel>
            {t.team_name != null && (
                <Panel title="Performance evidence">
                    <Table
                        data={rows(t.metrics)}
                        caption="Report measurements"
                        cols={[
                            ['Metric', (r) => label(r.name)],
                            [
                                'Value',
                                (r) =>
                                    /(rate|share)$/.test(text(r.name)) && probability(r.value) != null ? (
                                        <Measure rate value={r.value} max={1} />
                                    ) : (
                                        fmt(r.value)
                                    ),
                            ],
                            ['Sample', 'sample_size'],
                            ['Source', (r) => <Inspect row={r} />],
                        ]}
                    />
                </Panel>
            )}
            <Findings data={obj(c.sections)} />
            <Panel title="Supporting evidence">
                <State q={ev}>
                    <Table
                        data={rows(ev.data.evidence)}
                        caption="Report evidence"
                        none="No evidence was returned for this report."
                        cols={[
                            ['Reference', 'evidence_ref'],
                            ['Source', 'source_category'],
                            [
                                'Record',
                                (r) => (
                                    <Inspect
                                        row={{
                                            ...r,
                                            dataset_version: x.dataset_version,
                                            verification_status: x.verification_status,
                                        }}
                                    />
                                ),
                            ],
                        ]}
                    />
                    <Support refs={c.evidence_references} />
                </State>
            </Panel>
            {dialog && (
<Dialog title={dialog + ' report'} busy={a.busy} close={() => set('')}>
                    {dialog === 'Delete' ? (
                        <p>Delete this report and its saved versions? This cannot be undone.</p>
                    ) : (
                        <label>
                            Title
                            <input value={title} maxLength={256} onChange={(e) => name(e.target.value)} />
                        </label>
                    )}
                    <div className="row">
                        <button
                            disabled={a.busy || (dialog === 'Rename' && !title.trim())}
                            className="primary"
                            onClick={() =>
                                a.run(async () => {
                                    if (dialog === 'Delete') {
                                        await send(path, {}, 'DELETE')
                                        go('/reports')
                                    } else await send(path, { title: title.trim() }, 'PATCH')
                                    set('')
                                    invalidate('/reports', '/dashboard')
                                })
                            }
                        >
                            <Check />
                            {dialog}
</button>
                        <button disabled={a.busy} onClick={() => set('')}>Cancel</button>
                    </div>
                    {a.error && <Notice alert>{a.error}</Notice>}
                </Dialog>
            )}
        </State>
    )
}
export default function Work() {
    const { keyId: k, page } = useApp()
    return page === 'coach' ? (
        <Coach k={k} />
    ) : page === 'reports' ? (
        k ? (
            <Report k={k} />
        ) : (
            <Reports />
        )
    ) : k ? (
        <Monitor k={k} />
    ) : (
        <Builder />
    )
}
