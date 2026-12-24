import { useState } from 'react'
import { setTheme, useTheme } from '../theme'
import { BookOpen, Cpu, Search, ScanSearch, UserRound } from 'lucide-react'
import {PlayerPortrait,EntitySources} from '../components/EntityAvatar'
import './operations.css'
import { ClassScores, Contributions, Distribution, Measure } from '../components/Measures'
import { counts, probability } from '../visuals'
import { send } from '../api/client'
import type { Schemas } from '../api/generated'
import {
    AiKeyPanel,
    Facts,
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
    useAction,
    useApp,
    useData,
} from '../core'
import { fmt, id, label, obj, rows, text, type Row } from '../domain'

function Predictions() {
    const { can, p } = useApp(),
        q = useData('/ml/models', { approved_only: true }),
        models = rows(q.data.items).filter((x) => x.lifecycle_state === 'APPROVED_FOR_INFERENCE')
    const [model, select] = useState(''),
        [target, change] = useState(p.get('target') || ''),
        [output, result] = useState<Row>(),
        a = useAction()
    const card =
        models.find((x) => x.model_id === model) ??
        models.find((x) => x.prediction_task === 'series') ??
        models[0]
    return (
        <>
            <Title
                title="Predictive Intelligence"
                detail="Approved models only. Historical predictions are estimates."
            />
            <State q={q}>
                {!card ? (
                    <Notice>No approved models are available for inference.</Notice>
                ) : (
                    <>
<Panel title="Prediction request" className="model-input" action={<Status value={card.lifecycle_state} />}>
                            <form
                                className="filters"
                                onSubmit={(e) => {
                                    e.preventDefault()
                                    void a.run(async (signal) => {
                                        result(undefined)
                                        const body: Schemas['MlPredictV1Request'] = {
                                            task: text(card.prediction_task),
                                            model_id: text(card.model_id),
                                            target_id: target.trim(),
                                        }
                                        result(await send('/ml/predict', body, 'POST', signal))
                                    })
                                }}
                            >
                                <label>
                                    Model
                                    <select
                                        value={text(card.model_id)}
                                        disabled={a.busy}
                                        onChange={(e) => {
                                            select(e.target.value)
                                            result(undefined)
                                            change('')
                                        }}
                                    >
                                        {models.map((m) => (
                                            <option key={text(m.model_id)} value={text(m.model_id)}>
                                                {label(m.prediction_task)} · {text(m.model_family)} ·{' '}
                                                {text(m.model_version)}
                                            </option>
                                        ))}
                                    </select>
                                </label>
                                <label>
                                    Historical target ID
                                    <input
                                        value={target}
                                        maxLength={128}
                                        required
                                        disabled={a.busy}
                                        onChange={(e) => {
                                            change(e.target.value)
                                            result(undefined)
                                        }}
                                    />
                                </label>
                                <button
                                    className="primary"
                                    disabled={!can('ml:predict') || a.busy || !target.trim()}
                                >
                                    {a.busy ? 'Running…' : 'Run prediction'}
                                </button>
                            </form>
<p><Cpu aria-hidden="true"/> 
                                Use an existing {label(card.prediction_task).toLowerCase()} identifier.{' '}
                                <Link to="/matches">Find a historical match</Link>
                            </p>
                            {!can('ml:predict') && <Notice>Inference requires analyst access.</Notice>}
                            {a.error && <Notice alert>{a.error}</Notice>}
                            <Limits row={card} />
                        </Panel>
                        {output && (
                            <Panel
                                className="estimate"
                                title="Model estimate"
                                action={<Status value={output.availability_status} />}
                            >
                                {output.unavailable_reason != null && (
                                    <Notice alert>{text(output.unavailable_reason)}</Notice>
                                )}
<div className="prediction-readout"><div><strong className="category-label">Forecast</strong><Facts
                                    row={output}
                                    fields={[
                                        'prediction_task',
                                        'prediction_horizon',
                                        'predicted_class',
                                        'expected_value',
                                        'calibration_status',
                                        'data_completeness',
                                    ]}
                                />
                                <ScopeNotice data={output} />
</div>{!output.unavailable_reason && (
                                    <ClassScores data={obj(output.predicted_probabilities)} />
)} </div>
                                {!output.unavailable_reason && (
                                    <Contributions data={rows(output.explanation_references)} />
                                )}
                                <p>
                                    Contributions describe the model’s estimate. They do not establish
                                    causation.
                                </p>
                                <Table
                                    caption="Feature contributions"
                                    sort={{ Feature: 'feature_label', Contribution: 'contribution' }}
                                    data={rows(output.explanation_references)}
                                    cols={[
                                        ['Feature', 'feature_label'],
                                        ['Value', 'feature_value'],
                                        ['Contribution', 'contribution'],
                                        ['Direction', 'direction'],
                                        ['Definition', (x) => <Inspect row={x} />],
                                    ]}
                                />
                                <Limits row={output} />
                                <Inspect row={output} />
                            </Panel>
                        )}
                        <div className="split">
                            <Panel title="Model record">
                                <Facts
                                    row={card}
                                    fields={[
                                        'prediction_task',
                                        'prediction_context',
                                        'model_id',
                                        'model_version',
                                        'trained_at',
                                        'feature_schema_version',
                                        'source_label',
                                    ]}
                                />
                            </Panel>
<Panel title="Validation metrics" className="validation">
{Object.keys(obj(card.validation_metrics)).length===0&&<Notice>Validation scores were not returned for this model.</Notice>}
                                <dl className="rates">
                                    {['accuracy', 'balanced_accuracy', 'precision', 'recall', 'f1'].flatMap(
                                        (key) => {
                                            const n = probability(obj(card.validation_metrics)[key])
                                            return n == null
                                                ? []
                                                : [
                                                      <div key={key}>
                                                          <dt>{label(key)}</dt>
                                                          <dd>
                                                              <Measure rate max={1} value={n} />
                                                          </dd>
                                                      </div>,
                                                  ]
                                        },
                                    )}
                                </dl>
                                <Facts
                                    row={obj(card.validation_metrics)}
                                    fields={[
                                        'sample_count',
                                        'series_count',
                                        'accuracy',
                                        'balanced_accuracy',
                                        'precision',
                                        'recall',
                                        'f1',
                                        'log_loss',
                                        'brier_score',
                                        'calibration_method',
                                    ]}
                                />
                                <Facts row={obj(card.calibration_configuration)} />
                            </Panel>
                        </div>
{models.length>1&&<Panel title="Approved models"><p>Compare only models with the same target and evaluation sample.</p><Table caption="Model validation" data={models}
cols={[[ 'Model',r=><button className="link" disabled={a.busy} aria-pressed={r.model_id===card.model_id} onClick={()=>{select(text(r.model_id));result(undefined);change('')}}>{text(r.model_family)} · {text(r.model_version||r.model_id)}</button>],['Task',r=>label(r.prediction_task)],['Sample',r=>fmt(obj(r.validation_metrics).sample_count)],['Accuracy',r=><Measure rate max={1} value={obj(r.validation_metrics).accuracy}/>],['F1',r=><Measure rate max={1} value={obj(r.validation_metrics).f1}/>]]}/></Panel>}
                    </>
                )}
            </State>
        </>
    )
}
function Knowledge() {
    const { s, caps } = useApp(),
        a = useAction(),
        qa = useAction(),
        [data, save] = useState<Row>(),
        [answer, setAnswer] = useState<Row>(),
        [term, edit] = useState(''),
        [qaTerm, setQaTerm] = useState(''),
        [mode, set] = useState('hybrid'),
        [src, filter] = useState('')
    const all = rows(data?.hits),
        hits = all.filter((x) => !src || x.source_category === src),
        evidence = rows(data?.evidence_contracts),
        service = obj(caps.knowledge_retrieval),
        aiCap = obj(caps.ai_coaching),
        needsKey = text(aiCap.status) === 'REQUIRES_CONFIGURATION'
    return (
        <>
            <Title
                title="Knowledge Explorer"
                detail="Find sources, inspect citations, or ask grounded AI questions."
            />
            {needsKey && <AiKeyPanel compact />}
<div className="split source-search"><Panel title="Ask AI (Grounded Q&A)" action={<Status value={aiCap.status} />} className="ask">
                <p>
                    {needsKey
                        ? text(aiCap.reason)
                        : 'Ask about approved sources and review the citations. Restricted STL data stays local.'}
                </p>
                <form
                    className="filters"
                    onSubmit={(e) => {
                        e.preventDefault()
                        void qa.run(async (signal) => {
                            setAnswer(undefined)
                            const body: Schemas['KnowledgeAskV1Request'] = {
                                query: qaTerm.trim(),
                                mode:
                                    mode === 'hybrid_reranked'
                                        ? 'hybrid'
                                        : (mode as 'hybrid' | 'semantic' | 'keyword'),
                                team_id: s.team || null,
                                map_id: s.map || null,
                            }
                            setAnswer(await send('/knowledge/ask', body, 'POST', signal))
                        })
                    }}
                >
                    <label>
                        AI Question
                        <input
                            aria-label="Ask AI question"
                            required
                            minLength={2}
                            maxLength={1000}
                            placeholder="e.g., How do Sentinel traps work on Haven defence?"
                            value={qaTerm}
                            onChange={(e) => setQaTerm(e.target.value)}
                        />
                    </label>
                    <button className="primary" disabled={qa.busy || needsKey || qaTerm.trim().length < 2}>
                        <Search />
                        {qa.busy ? 'Synthesizing…' : 'Ask AI'}
                    </button>
                </form>
                {qa.error && <Notice alert>{qa.error}</Notice>}
                {answer && (
                    <article>
                        <div className="row">
                            <Status value={answer.status} />
                            <small>
                                {text(answer.provider_name)} · {text(answer.model_name)}
                            </small>
                        </div>
                        <Markdown value={answer.answer_text} />
                        <Limits row={answer} />
                    </article>
                )}
            </Panel>
<Panel title="Historical evidence" className="retrieve" action={<Status value={service.status} />}>
<p><ScanSearch/> Search the historical index by keyword or meaning.</p>
                <p>{text(service.reason)}</p>
                <form
                    className="filters"
                    onSubmit={(e) => {
                        e.preventDefault()
                        void a.run(async (signal) => {
                            save(undefined)
                            filter('')
                            const body: Schemas['KnowledgeSearchV1Request'] = {
                                query: term.trim(),
                                mode: mode as 'keyword' | 'hybrid' | 'semantic',
                                team_id: s.team || null,
                                map_id: s.map || null,
                            }
                            save(await send('/knowledge/search', body, 'POST', signal))
                        })
                    }}
                >
                    <label>
                        Search question or metric
                        <input
type="search" placeholder="Map, team or tactical metric"
                            minLength={2}
                            maxLength={1000}
                            value={term}
                            onChange={(e) => edit(e.target.value)}
                        />
                    </label>
                    <label>
                        Method
                        <select value={mode} onChange={(e) => set(e.target.value)}>
                            {['hybrid', 'keyword', 'semantic'].map((k) => (
                                <option key={k} value={k}>
                                    {label(k)}
                                </option>
                            ))}
                        </select>
                    </label>
                    <button
                        className="primary"
                        disabled={a.busy || service.status === 'REQUIRES_CONFIGURATION'}
                    >
                        <Search />
                        {a.busy ? 'Retrieving…' : 'Search'}
                    </button>
                </form>
                {a.error && <Notice alert>{a.error}</Notice>}
{!data&&<div className="prompt-examples">{['Post-plant win rate','Opening duels','Utility timing'].map(t=><button key={t} onClick={()=>edit(t)}>{t}</button>)}</div>}
</Panel></div>
            {data && (
                <>
<Panel title={'Retrieved sources · ' + text(data.query)} className="sources" action={<span className="sample-total">{hits.length} / {all.length} sources</span>}>
                        <Distribution
                            entries={counts(all, 'source_category').map(([k, n]) => [label(k), n])}
                            unit="Retrieved sources by category"
                        />
                        <Notice>
                            Retrieval indicates relevance. Check coverage and source authority before relying
                            on a result. Restricted source text is withheld.
                        </Notice>
                        <label>
                            Source category
                            <select value={src} onChange={(e) => filter(e.target.value)}>
                                <option value="">All sources</option>
                                {[...new Set(all.map((x) => text(x.source_category)))].map((k) => (
                                    <option key={k} value={k}>
                                        {label(k)}
                                    </option>
                                ))}
                            </select>
                        </label>
                        {hits.length ? (
                            hits.map((x, i) => (
<article className="source-record" key={i}><BookOpen aria-hidden="true"/><div><small className="category-label">{label(x.source_category)}</small>
<h3>{text(x.title,'Source record')}</h3>
<p>{[text(x.source_id),label(x.retrieval_method),text(x.chunk_id)].filter(Boolean).join(' · ')}</p></div>
                                    <Limits row={x} />
                                    {evidence
                                        .filter((e) => e.chunk_id === x.chunk_id)
                                        .map((e) => (
                                            <Inspect key={text(e.evidence_id)} row={e} />
                                        ))}
                                </article>
                            ))
                        ) : (
                            <Notice>No matching sources.</Notice>
                        )}
                        <Limits row={data} />
                    </Panel>
                    <Panel title="Evidence records">
                        <Table
                            caption="Retrieved evidence"
                            data={evidence}
                            cols={[
                                ['ID', 'evidence_id'],
                                ['Source', 'source_category'],
                                ['Sample', 'sample_size'],
                                ['Context', (x) => <Inspect row={x} />],
                            ]}
                        />
                    </Panel>
                </>
            )}
        </>
    )
}
function Settings() {
    const theme = useTheme()
    const { user, caps, logout } = useApp(),
        ready = useData('/health/ready'),
        maps = useData('/maps'),
        [prefs, set] = useState(() =>
            Object.fromEntries(
                ['motion', 'tables', 'team', 'map', 'updates'].map((k) => [
                    k,
                    localStorage.getItem('sx-' + k) || '',
                ]),
            ),
        )
    function save(k: string, v: string) {
        localStorage.setItem('sx-' + k, v)
        set({ ...prefs, [k]: v })
        if (k === 'motion') document.documentElement.dataset.motion = v
    }
    return (
        <>
            <Title title="Settings">
                <button onClick={logout}>Sign out</button>
            </Title>
<nav className="settings-nav" aria-label="Settings sections">{['Profile','Preferences','AI provider','Services','Images'].map((t,i)=><button key={t} onClick={()=>{const section=document.getElementById('setting-'+i);section?.focus({preventScroll:true});section?.scrollIntoView({block:'start'})}}>{t}</button>)}</nav>
<div className="split preference-pair">
<Panel title="Profile">
<div className="profile-line" tabIndex={-1} id="setting-0"><PlayerPortrait id={undefined} name={user.username}/><div><strong>{text(user.display_name||user.username)}</strong><small>{text(user.username)} · {Array.isArray(user.roles)?user.roles.map(label).join(' · '):''}</small></div><UserRound/></div>
                    <h3>Default analysis</h3>
                    <Picker kind="teams" value={prefs.team} choose={(v) => save('team', v)} />
                    <label>
                        Map
                        <select value={prefs.map} onChange={(e) => save('map', e.target.value)}>
                            <option value="">All maps</option>
                            {rows(maps.data.items).map((m) => (
                                <option value={text(m.map_id)} key={text(m.map_id)}>
                                    {label(m.name)}
                                </option>
                            ))}
                        </select>
                    </label>
                    <div className="row">
                        <Link to={'/scouting?team=' + id(prefs.team) + '&map=' + id(prefs.map)}>
                            Open saved scope
                        </Link>
                        <button onClick={() => save('team', '')}>Clear team</button>
                    </div>
                </Panel>
<Panel title="Preferences" className="preferences"><div tabIndex={-1} id="setting-1">
<label>
                        Theme
                        <select value={theme} onChange={(e) => setTheme(e.target.value)}>
                            <option value="dark">Dark</option>
                            <option value="light">Light</option>
                            <option value="contrast">High contrast</option>
                        </select>
                    </label>
                    {['motion', 'tables', 'updates'].map((k, i) => (
                        <label className="check" key={k}>
                            <input
                                type="checkbox"
                                checked={prefs[k] === 'yes'}
                                onChange={(e) => save(k, e.target.checked ? 'yes' : 'no')}
                            />
                            {
                                [
                                    'Reduce motion',
                                    'Expand chart tables by default',
                                    'Mute activity reminders',
                                ][i]
                            }
                        </label>
                    ))}
<p>Preferences stay on this device.</p></div><h3>Service readiness</h3>
                    <State q={ready}>
                        <Facts
                            row={ready.data}
                            fields={[
                                'status',
                                'approved_ml_models',
                                'knowledge_documents',
                                'optional_llm_configured',
                                'worker_running',
                            ]}
                        />
                    </State>
                </Panel>
            </div>
<div className="provider-settings" id="setting-2" tabIndex={-1}><AiKeyPanel/></div>
<div id="setting-3" tabIndex={-1}><Panel title="Capability registry" className="capabilities">
                <Distribution
                    entries={counts(
                        Object.values(caps)
                            .map(obj)
                            .filter((v) => v.status),
                        'status',
                    ).map(([k, n]) => [label(k), n])}
                    unit="Services by availability"
                />
                {Object.entries(caps)
                    .filter(([, v]) => obj(v).status)
                    .map(([k, v]) => (
                        <article key={k}>
                            <div className="row">
                                <h3>{label(k)}</h3>
                                <Status value={obj(v).status} />
                            </div>
                            <p>{text(obj(v).reason)}</p>
                        </article>
                    ))}
</Panel></div>
<EntitySources/>
        </>
    )
}
export default function Intel() {
    const { page } = useApp()
    return page === 'settings' ? <Settings /> : page === 'knowledge' ? <Knowledge /> : <Predictions />
}
