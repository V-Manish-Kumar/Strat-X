import {EntityAvatar,FieldValue,MapThumbnail} from './components/EntityAvatar'
import { QueryObserver } from '@tanstack/query-core'
import {
    useState,
    useId,
    useLayoutEffect,
    useEffect,
    useCallback,
    useSyncExternalStore,
    useMemo,
    useRef,
    createContext,
    useContext,
    type ReactNode,
    type MouseEvent,
    type ComponentProps,
} from 'react'
import {
    ArrowDown,
    ArrowUp,
    ArrowUpDown,
    ArrowUpRight,
AlertTriangle, ChevronLeft, ChevronDown, ChevronsLeft, ChevronsRight,
    Check,
    ChevronRight,
    Database,
    Info,
    KeyRound,
    MoveHorizontal,
    RefreshCw,
    Trash2,
    X,
} from 'lucide-react'
import { ApiError, cache, read, send } from './api/client'
import { orderedRows } from './visuals'
import type { Route, Schemas } from './api/generated'
import {
    date,
    fmt,
    id,
    label,
    list,
    number,
    obj,
    query,
    rows,
    safeLink,
    scope,
    strings,
    text,
    type Params,
    type Row,
} from './domain'
export type { Row, Params }
export type View = {
    page: string
    keyId: string
    p: URLSearchParams
    s: ReturnType<typeof scope>
    user: Row
    can: (permission: string) => boolean
    caps: Row
    inspect: (title: string, row: Row) => void
    notify: (msg: string) => void
    logout: () => void
}
export const Workspace = createContext<View | null>(null)
export const useApp = () => useContext(Workspace)!
export function go(path: string, replace = false) {
    if (!path.startsWith('/') || path.startsWith('//')) return
    const changed = location.pathname !== path.split('?')[0]
    history[replace ? 'replaceState' : 'pushState']({}, '', path)
    window.dispatchEvent(new Event('stratx:route'))
    if (changed) {
        window.scrollTo(0, 0)
        requestAnimationFrame(() =>
            document.querySelector<HTMLElement>('main')?.focus({ preventScroll: true }),
        )
    }
}
// Only the small heading is captured. Keep filters, keyboard navigation and auth immediate.
let pendingTransition: ViewTransition | undefined
function follow(e:MouseEvent<HTMLAnchorElement>,to:string){
 const root=document.documentElement
 const previous=location.href
 if (!document.startViewTransition||!e.detail||!e.currentTarget.closest('.rail:not(.sheet)')||
 document.querySelector('dialog[open]')||location.pathname===to.split('?')[0]||
 root.dataset.motion==='yes'||root.dataset.input==='keyboard'||
 matchMedia('(prefers-reduced-motion: reduce)').matches||pendingTransition){
 pendingTransition?.skipTransition()
 go(to)
 return
 }
 root.dataset.switching='yes'
 const transition=document.startViewTransition(()=>{
 if(location.href===previous&&document.querySelector('.shell'))go(to)
 })
 pendingTransition=transition
 const stop=()=>transition.skipTransition()
 document.addEventListener('keydown',stop,{once:true})
 void transition.finished.finally(()=>{
 document.removeEventListener('keydown',stop)
 pendingTransition=undefined
 delete root.dataset.switching
 })
}
export function Link({ to, onClick, ...props }: ComponentProps<'a'> & { to: string }) {
    return (
        <a
            {...props}
            href={to}
            onClick={(e: MouseEvent<HTMLAnchorElement>) => {
                onClick?.(e)
                if (
                    !e.defaultPrevented &&
                    e.button === 0 &&
                    !e.ctrlKey &&
                    !e.metaKey &&
                    !e.shiftKey &&
                    !e.altKey &&
                    to.startsWith('/')
                ) {
                    e.preventDefault()
follow(e,to)
                }
            }}
        />
    )
}
export function update(values: Params, replace = false) {
    const q = new URLSearchParams(location.search)
    for (const [k, v] of Object.entries(values))
        if (v == null || v === '') q.delete(k)
        else q.set(k, String(v))
    go(location.pathname + (q.size ? '?' + q : ''), replace)
}
export function useDebounce(value: string, delay = 250) {
    const [term, set] = useState(value)
    useEffect(() => {
        const t = setTimeout(() => set(value), delay)
        return () => clearTimeout(t)
    }, [value, delay])
    return term
}
export function useData(path: Route | undefined, params: Params = {}, interval?: number) {
    const key = query(params)
    const observer = useMemo(
        () =>
            new QueryObserver<Row, Error>(cache, {
                queryKey: [path, key],
                enabled: !!path,
                queryFn: ({ signal }) => read(path!, Object.fromEntries(new URLSearchParams(key)), signal),
                refetchInterval: interval || false,
            }),
        [path, key, interval],
    )
    const subscribe = useCallback((fn: () => void) => observer.subscribe(fn), [observer])
    const live = useSyncExternalStore(subscribe, () => observer.getCurrentResult())
    return {
        data: live.data ?? {},
        error: live.error,
        loading: !!path && live.isPending,
        refreshing: live.isRefetching,
        retry: () => observer.refetch(),
    }
}
export function invalidate(...paths: string[]) {
    for (const p of paths)
        void cache.invalidateQueries({ predicate: (q) => String(q.queryKey[0]).startsWith(p) })
}
export function useAction() {
    const [busy, setBusy] = useState(false),
        [error, setError] = useState(''),
        ref = useRef<AbortController | null>(null)
    useEffect(
        () => () => {
            ref.current?.abort()
        },
        [],
    )
    async function run(fn: (s: AbortSignal) => Promise<void>) {
        if (ref.current) return
        const c = (ref.current = new AbortController())
        setBusy(true)
        setError('')
        try {
            await fn(c.signal)
        } catch (e) {
            if (!c.signal.aborted) setError(e instanceof Error ? e.message : 'Operation failed. Try again.')
        } finally {
            ref.current = null
            setBusy(false)
        }
    }
    return { busy, error, run, cancel: () => ref.current?.abort() }
}
export function Notice({
    children,
    alert = false,
    action,
}: {
    children: ReactNode
    alert?: boolean
    action?: ReactNode
}) {
    return (
        <div className={'notice' + (alert ? ' warn' : '')} role={alert ? 'alert' : 'status'}>
{alert?<AlertTriangle aria-hidden="true"/>:<Info aria-hidden="true"/>}
            <div>{children}</div>
            {action}
        </div>
    )
}
export function Loading({ chart = false }: { chart?: boolean } = {}) {
    return (
        <div className={chart ? 'loading plot-loading' : 'loading'} role="status">
            <span>{chart ? 'Loading chart…' : 'Loading analysis…'}</span>
<div className="signal-bars" aria-hidden="true"><i/><i/><i/></div>
        </div>
    )
}
export function State({ q, children }: { q: ReturnType<typeof useData>; children: ReactNode }) {
    if (q.loading) return <Loading />
    if (q.error)
        return (
            <Notice
                alert
                action={
                    <button onClick={() => q.retry()}>
                        <RefreshCw /> Retry
                    </button>
                }
            >
                {q.error instanceof ApiError && q.error.status === 403 ? 'Access denied. ' : ''}
                {q.error.message}
            </Notice>
        )
    return (
        <>
            {q.refreshing && <small role="status">Updating…</small>}
            {children}
        </>
    )
}
export function Panel({
    title,
    action,
    children,
    className = '',
}: {
    title: string
    action?: ReactNode
    children: ReactNode
    className?: string
}) {
    return (
        <section className={'panel ' + className}>
            <div className="panel-head">
                <h2>{title}</h2>
                {action}
            </div>
            {children}
        </section>
    )
}
export function Title({ title, detail, children }: { title: string; detail?: string; children?: ReactNode }) {
    const { page, keyId } = useApp()
    const identity = !!keyId && (page === 'players' || page === 'teams')
    return (
        <header className="title">
            <div className="title-name">
                {identity && (
                    <EntityAvatar
                        kind={page === 'players' ? 'player' : 'team'}
                        id={keyId}
                        name={title}
                        large
                        hideWhenMissing={page === 'players'}
                    />
                )}
                <div>
                    <h1>{title}</h1>
                    {detail && <p>{detail}</p>}
                </div>
            </div>
            <div className="row">{children}</div>
        </header>
    )
}
export function Status({ value }: { value: unknown }) {
    const s = text(value, 'UNKNOWN')
    return (
        <span
            className={
                'status ' +
                (['AVAILABLE', 'VERIFIED', 'SUCCEEDED', 'APPROVED_FOR_INFERENCE', 'SUPPORTED'].includes(s)
                    ? 'good'
                    : /PARTIAL|WAIT|LIMIT|INSUFFICIENT|REQUIRES/.test(s)
                      ? 'amber'
                      : /FAIL|DENIED|BLOCK|REJECT|ERROR/.test(s)
                        ? 'bad'
                        : '')
            }
        >
            <i />
            {label(s)}
        </span>
    )
}
export const empty = 'No observations for these filters. Broaden the scope to check coverage.'
export function Metrics({ items, source }: { items: [string, unknown][]; source?: Row }) {
    const { inspect } = useApp()
    return (
        <div className="metrics">
            {items.map(([name, value]) => (
                <button
                    key={name}
                    title={'Inspect ' + name}
                    onClick={() => inspect(name, { value, ...source })}
                >
                    <span>
                        {name}
                        <ArrowUpRight />
                    </span>
                    <strong key={fmt(value)} className={fmt(value).length > 9 ? 'long-value' : undefined}>{fmt(value)}</strong>
                </button>
            ))}
        </div>
    )
}
export type Col = [string, string | ((x: Row, i: number) => ReactNode)]
// The table can grow independently of its container (for example, when a details element opens).
export function TableRegion({ caption, children }: { caption: string; children: ReactNode }) {
    const ref = useRef<HTMLDivElement>(null)
    const hint = useId()
    const [overflow, setOverflow] = useState(false)
    useLayoutEffect(() => {
        const el = ref.current!
        const measure = () => setOverflow(el.scrollWidth > el.clientWidth + 1)
        measure()
        const observer = new ResizeObserver(measure)
        observer.observe(el)
        if (el.firstElementChild) observer.observe(el.firstElementChild)
        return () => observer.disconnect()
    }, [])
    return (
        <>
            {overflow && (
                <small className="scroll-hint" id={hint}>
                    <MoveHorizontal aria-hidden="true" />
                    Scroll horizontally for more columns
                </small>
            )}
            <div
                ref={ref}
                className="scroll"
                tabIndex={overflow ? 0 : undefined}
                role="region"
                aria-label={caption}
                aria-describedby={overflow ? hint : undefined}
            >
                {children}
            </div>
        </>
    )
}
export function Table({
    data,
    cols,
    caption,
    none = empty,
    limit = 12,
    sort,
}: {
    data: Row[]
    cols: Col[]
    caption: string
    none?: string
    limit?: number
    sort?: Record<string, string>
}) {
    const [order, reorder] = useState<{ name: string; desc: boolean }>()
    const field = order && sort?.[order.name]
    const display = field ? orderedRows(data, field, !!order?.desc) : data
    const [pg, set] = useState(0),
        at = Math.min(pg, Math.max(0, Math.ceil(data.length / limit) - 1))
if (!data.length) return <div className="empty-result"><Notice>{none}</Notice></div>
    return (
        <>
            <TableRegion caption={caption}>
                <table>
                    <caption className="sr">{caption}</caption>
                    <thead>
                        <tr>
                            {cols.map(([name]) => {
                                const active = order?.name === name
                                const Icon = active ? (order.desc ? ArrowDown : ArrowUp) : ArrowUpDown
                                return (
                                    <th
                                        scope="col"
                                        key={name}
                                        aria-sort={
                                            active ? (order.desc ? 'descending' : 'ascending') : undefined
                                        }
                                    >
                                        {sort?.[name] ? (
                                            <button
                                                className="sort-key"
                                                onClick={() => {
                                                    reorder(
                                                        active && order.desc
                                                            ? undefined
                                                            : { name, desc: active },
                                                    )
                                                    set(0)
                                                }}
                                            >
                                                {name}
                                                <Icon aria-hidden="true" />
                                            </button>
                                        ) : (
                                            name
                                        )}
                                    </th>
                                )
                            })}
                        </tr>
                    </thead>
                    <tbody>
                        {display.slice(at * limit, (at + 1) * limit).map((r, i) => (
                            <tr key={i}>
                                {cols.map(([name, k]) => (
<td key={name} data-label={name}>
                                        {typeof k === 'string' ? <FieldValue row={r} field={k}/> : k(r, i + at * limit)}
                                    </td>
                                ))}
                            </tr>
                        ))}
                    </tbody>
                </table>
            </TableRegion>
            {data.length > limit && <Pager at={at} total={data.length} size={limit} onChange={set} />}
        </>
    )
}
export function Pager({
    at,
    size,
    total,
    onChange,
}: {
    at: number
    size: number
    total: number
    onChange: (n: number) => void
}) {
    return (
        <div className="pager">
            <small>
                {at * size + 1}–{Math.min(total, (at + 1) * size)} of {fmt(total)}
            </small>
{total>size*3&&<button className="icon" aria-label="First page" disabled={!at} onClick={()=>onChange(0)}><ChevronsLeft/></button>}
<button disabled={!at} onClick={() => onChange(at - 1)}><ChevronLeft /> Previous</button>
<span aria-current="page" className="page-index">{at+1} / {Math.ceil(total/size)}</span>
<button disabled={(at + 1) * size >= total} onClick={() => onChange(at + 1)}>Next<ChevronRight/></button>
{total>size*3&&<button className="icon" aria-label="Last page" disabled={(at + 1) * size >= total} onClick={()=>onChange(Math.ceil(total/size)-1)}><ChevronsRight/></button>}
        </div>
    )
}
export function Dialog({
    title,
    close,
    children,
    drawer = false,
    instant = false,
    busy = false,
}: {
    title: string
    close: () => void
    children: ReactNode
    drawer?: boolean
    instant?: boolean
    busy?: boolean
}) {
    const ref = useRef<HTMLDialogElement>(null)
    // Preserve the native modal and its focus trap through a pointer dismissal.
    // Escape, shortcuts and reduced motion have no closing wait.
    function dismiss(e: MouseEvent) {
        const el = ref.current!
        if (instant || e.detail === 0) return close()
        if (el.dataset.closing) return
        el.dataset.closing = 'true'
        const exit = el
            .getAnimations()
            .find((a) => 'transitionProperty' in a && a.transitionProperty === 'transform')
        if (!exit) return close()
        const finish = () => {
            if (el.open && el.isConnected) close()
        }
        void exit.finished.then(finish, finish)
    }
    useLayoutEffect(() => {
        const el = ref.current!
        const prev = document.activeElement as HTMLElement
        el.showModal()
        return () => {
            el.close()
            prev?.focus()
        }
    }, [])
    return (
        <dialog
            ref={ref}
            className={drawer ? 'drawer' : ''}
            data-instant={instant || undefined}
            onCancel={(e) => {
                e.preventDefault()
                if (!busy) close()
            }}
            onClick={(e) => {
                if (!busy && e.target === ref.current) dismiss(e)
            }}
            aria-label={title}
        >
            <div className="dialog-inner">
                <div className="panel-head">
                    <h2>{title}</h2>
                    <button className="icon" aria-label="Close" disabled={busy} onClick={dismiss}>
                        <X />
                    </button>
                </div>
                {children}
            </div>
        </dialog>
    )
}
export function Inspect({ row, title = 'Evidence' }: { row: Row; title?: string }) {
    const { inspect } = useApp()
    return (
        <button className="link" onClick={() => inspect(title, row)}>
            <Database />
            Inspect
        </button>
    )
}
export function Limits({ row }: { row: Row }) {
    const notes = strings(row.limitations ?? row.known_limitations ?? row.statistical_limitations)
    return notes.length ? (
        <details>
            <summary>Coverage & limitations ({notes.length})</summary>
            {notes.map((t, i) => (
                <p key={i}>{t}</p>
            ))}
        </details>
    ) : null
}
export function Facts({ row, fields }: { row: Row; fields?: string[] }) {
    const pairs = (fields ?? Object.keys(row)).filter(
        (k) =>
            !/(token|password|secret|owner_user|raw_|file_path|payload|reasoning|prompt|api_key|chain_of_thought|markdown_text|plain_text|user_id)/i.test(
                k,
            ) &&
            ['number', 'string', 'boolean'].includes(typeof row[k]) &&
            text(row[k]).length < 900,
    )
    return (
        <dl>
            {pairs.map((k) => (
                <div key={k}>
                    <dt>{label(k)}</dt>
                    <dd>{typeof row[k] === 'boolean' ? (row[k] ? 'Yes' : 'No') : <FieldValue row={row} field={k}/>}</dd>
                </div>
            ))}
        </dl>
    )
}
export function Evidence({ row }: { row: Row }) {
    const series = [...new Set([text(row.series_id), ...strings(row.evidence_series_ids)].filter(Boolean))],
        rounds = [...new Set([text(row.round_id), ...strings(row.evidence_round_ids)].filter(Boolean))]
    return (
        <>
            <Facts row={row} />
            {[
                'effective_filters',
                'calculation_methodology',
                'numerical_facts',
                'historical_date_range',
                'summary',
                'progress',
            ].map((k) =>
                Object.keys(obj(row[k])).length ? (
                    <section key={k}>
                        <h3>{label(k)}</h3>
                        <Facts row={obj(row[k])} />
                    </section>
                ) : null,
            )}
            {[
                'evidence_references',
                'evidence_refs',
                'assumptions',
                'alternatives',
                'disadvantages',
                'event_references',
                'historical_evidence_references',
                'wilson_95_interval',
            ].map((k) =>
                list(row[k]).length ? (
                    <p key={k}>
                        {label(k)} ·{' '}
                        {list(row[k])
                            .map((x) => text(x) || text(obj(x).evidence_id))
                            .join(', ')}
                    </p>
                ) : null,
            )}
            <Limits row={row} />
            {series.map((v) => (
                <Link key={v} className="item" to={'/matches/' + id(v)}>
                    Series {v}
                    <ChevronRight />
                </Link>
            ))}
            {rounds.map((v) => (
                <Link key={v} className="item" to={'/replay/' + id(v)}>
                    Round {v}
                    <ChevronRight />
                </Link>
            ))}
        </>
    )
}
export function Markdown({ value }: { value: unknown }) {
    return (
        <div className="markdown">
            {text(value)
                .split(/\r?\n/)
                .map((line, i) => {
                    const content = line
                        .replace(/^(#{1,6}|[-*])\s+/, '')
                        .split(/(\*\*[^*]+\*\*|`[^`]+`|\[[^\]]+\]\(https:\/\/[^)]+\))/g)
                        .map((s, n) => {
                            const link = s.match(/^\[([^\]]+)\]\((.+)\)$/)
                            if (link && safeLink(link[2]))
                                return (
                                    <a
                                        key={n}
                                        href={safeLink(link[2])}
                                        target="_blank"
                                        rel="noreferrer noopener"
                                    >
                                        {link[1]}
                                    </a>
                                )
                            if (s.startsWith('**')) return <strong key={n}>{s.slice(2, -2)}</strong>
                            if (s.startsWith('`')) return <code key={n}>{s.slice(1, -1)}</code>
                            return s
                        })
                    return /^#/.test(line) ? (
                        <h3 key={i}>{content}</h3>
                    ) : line.trim() ? (
                        <p key={i}>
                            {/^[-*] /.test(line) ? '• ' : ''}
                            {content}
                        </p>
                    ) : null
                })}
        </div>
    )
}
export function Picker({
    kind,
    value,
    choose,
    title,
}: {
    kind: 'teams' | 'players'
    value: string
    choose: (v: string) => void
    title?: string
}) {
    const [open, set] = useState(false),
        [term, setTerm] = useState(''),
        key = kind === 'teams' ? 'team_id' : 'player_id'
    const selected = useData(value ? `/${kind}/${id(value)}` : undefined),
        q = useData(open ? `/${kind}` : undefined, { q: useDebounce(term), limit: 20 })
    const name = title ?? (kind === 'teams' ? 'Team' : 'Player')
    return (
        <>
            <button
                className="pick"
                aria-label={value ? name + ': ' + text(selected.data.name, value) : undefined}
                aria-haspopup="dialog"
                aria-expanded={open}
                onClick={() => set(true)}
            >
{value&&<EntityAvatar id={value} name={selected.data.name} source={selected.data.source_label} kind={kind==='players'?'player':'team'}/>}

<span>{text(selected.data.name, value || 'Select ' + name.toLowerCase())}</span>
<ChevronDown/>
            </button>
            {open && (
                <Dialog title={'Select ' + name.toLowerCase()} close={() => set(false)}>
                    <input
                        autoFocus
                        placeholder={'Search ' + kind}
                        aria-label={'Search ' + kind}
                        value={term}
                        onChange={(e) => setTerm(e.target.value)}
                    />
                    <State q={q}>
<div className="choices">{rows(q.data.items).map((x) => (
                            <button
                                key={text(x[key])}
                                className="item"
                                onClick={() => {
                                    choose(text(x[key]))
                                    set(false)
                                    setTerm('')
                                }}
                            >
<EntityAvatar id={x[key]} name={x.name} source={x.source_label} kind={kind==='players'?'player':'team'}/><span>{text(x.name)}
                                <small>
                                    {text(x.latest_team_name)} · {fmt(x.series_count)} series · {text(x[key])}
                                </small>
</span>{value===x[key]?<Check/>:<ChevronRight/>}</button>
))}</div>
{!rows(q.data.items).length && <Notice>No matches. Try a different spelling.</Notice>}
                    </State>
                </Dialog>
            )}
        </>
    )
}
export function Filters({
    side = false,
    last = false,
    mapOnly = false,
}: {
    side?: boolean
    last?: boolean
    mapOnly?: boolean
}) {
    const { s } = useApp(),
        maps = useData('/maps')
    return (
        <>
            <div className="filters">
                {!mapOnly && (
                    <div>
                        <span>Opponent</span>
                        <Picker
                            kind="teams"
                            title="Opponent"
                            value={s.team}
                            choose={(v) => update({ team: v })}
                        />
                    </div>
                )}
                <label>
{s.map&&<MapThumbnail id={s.map}/>}Map
                    <select value={s.map} onChange={(e) => update({ map: e.target.value })}>
                        <option value="">{mapOnly ? 'Choose map' : 'All maps'}</option>
                        {rows(maps.data.items).map((m) => (
                            <option key={text(m.map_id)} value={text(m.map_id)}>
                                {label(m.name)}
                            </option>
                        ))}
                    </select>
                </label>
                {side && (
                    <label>
                        Side
                        <select value={s.side} onChange={(e) => update({ side: e.target.value })}>
                            <option value="">Both sides</option>
                            <option value="ATTACK">Attack</option>
                            <option value="DEFENCE">Defence</option>
                        </select>
                    </label>
                )}
                {last && (
                    <label>
                        Period
                        <select value={s.period} onChange={(e) => update({ last: e.target.value })}>
                            <option value="">Full history</option>
                            {[5, 10, 15, 20, 50].map((n) => (
                                <option value={n} key={n}>
                                    Last {n} series
                                </option>
                            ))}
                        </select>
                    </label>
                )}
<button onClick={() => go(location.pathname)} className="link" title="Reset the current scope"><RefreshCw/>
                    Clear filters
                </button>
            </div>
            {maps.error && <Notice alert>{maps.error.message}</Notice>}
            {s.invalid && <Notice alert>Invalid scope. Clear filters to continue.</Notice>}
        </>
    )
}
export function ScopeNotice({ data }: { data: Row }) {
    const { caps } = useApp()
    return (
        <div className="meta">
            <Database /> {text(data.source_label, 'Historical archive')} ·{' '}
            {text(
                data.dataset_commit_sha ?? data.dataset_version ?? caps.dataset_version,
                'Unversioned',
            ).slice(0, 12)}{' '}
            {data.generated_at ? ' · ' + date(data.generated_at, true) : ''}{' '}
            {number(data.sample_size) !== undefined ? ' · n = ' + fmt(data.sample_size) : ''}
        </div>
    )
}
const DEFAULT_BYOK_PROVIDERS: Row[] = [
    {
        provider_id: 'openrouter',
        display_name: 'OpenRouter',
        default_model: 'openai/gpt-4o-mini',
        requires_api_key: true,
        requires_endpoint: false,
    },
    {
        provider_id: 'gemini',
        display_name: 'Google Gemini',
        default_model: 'gemini-2.5-flash',
        requires_api_key: true,
        requires_endpoint: false,
    },
    {
        provider_id: 'openai',
        display_name: 'OpenAI',
        default_model: 'gpt-4o-mini',
        requires_api_key: true,
        requires_endpoint: false,
    },
    {
        provider_id: 'anthropic',
        display_name: 'Anthropic Claude',
        default_model: 'claude-3-5-haiku-latest',
        requires_api_key: true,
        requires_endpoint: false,
    },
    {
        provider_id: 'grok',
        display_name: 'xAI Grok',
        default_model: 'grok-2-latest',
        requires_api_key: true,
        requires_endpoint: false,
    },
    {
        provider_id: 'openai_compatible',
        display_name: 'Custom OpenAI-Compatible',
        default_model: 'gpt-4o-mini',
        requires_api_key: true,
        requires_endpoint: true,
    },
    {
        provider_id: 'ollama',
        display_name: 'Local Ollama',
        default_model: 'llama3.2',
        requires_api_key: false,
        requires_endpoint: false,
    },
]
export function AiKeyPanel({ compact = false }: { compact?: boolean }) {
    const { notify } = useApp(),
        q = useData('/auth/ai-key'),
        a = useAction(),
        catalog = rows(q.data.supported_providers),
        providers = catalog.length ? catalog : DEFAULT_BYOK_PROVIDERS
    const [provider, setProvider] = useState('openrouter'),
        [apiKey, setApiKey] = useState(''),
        [model, setModel] = useState(''),
        [endpoint, setEndpoint] = useState('')
    const activeProvider = text(q.data.provider),
        configured = Boolean(q.data.configured),
        meta = providers.find((p) => text(p.provider_id) === provider) ?? providers[0],
        needsKey = meta?.requires_api_key !== false,
        needsEndpoint = provider === 'openai_compatible' || provider === 'ollama'
    function submit(e: React.FormEvent) {
        e.preventDefault()
        void a.run(async (signal) => {
            const body: Schemas['AiKeyConfigRequest'] = {
                provider: provider as Schemas['AiKeyConfigRequest']['provider'],
                api_key: needsKey ? apiKey.trim() : null,
                model: model.trim() || null,
                endpoint: endpoint.trim() || null,
            }
            await send('/auth/ai-key', body, 'PUT', signal)
            setApiKey('')
            invalidate('/auth/ai-key', '/auth/me', '/system/capabilities')
            notify('AI provider key saved for this session')
        })
    }
    function clearKey() {
        void a.run(async (signal) => {
            await send('/auth/ai-key', {}, 'DELETE', signal)
            setApiKey('')
            invalidate('/auth/ai-key', '/auth/me', '/system/capabilities')
            notify('Session AI key cleared')
        })
    }
    return (
        <Panel
            title={compact ? 'Unlock AI Chat & Workflows (BYOK)' : 'AI Provider & API Key (Session BYOK)'}
            action={<Status value={configured ? 'AVAILABLE' : 'REQUIRES_CONFIGURATION'} />}
        >
            <p>
                {configured
                    ? `Active AI backend: ${activeProvider}${q.data.model ? ' · ' + text(q.data.model) : ''}${q.data.masked_key ? ' (' + text(q.data.masked_key) + ')' : ''}.`
                    : 'Enter your own LLM API key (or choose Local Ollama) to unlock AI Coach chat, Agent Workflows, and Grounded Knowledge Q&A. Deterministic Scouting, Teams, Maps, and ML views work without a key.'}
            </p>
            <Notice>
                {text(
                    q.data.storage_policy,
                    'Keys stay in server memory for your active login session only (cleared on sign-out) and are never saved to browser localStorage or plaintext databases.',
                )}{' '}
                {text(
                    q.data.governance_policy,
                    'Restricted GRID_STL_OFFICIAL records never leave the local host to cloud LLMs.',
                )}
            </Notice>
            <form className="filters" onSubmit={submit}>
                <label>
                    Provider
                    <select
                        aria-label="AI provider"
                        value={provider}
                        onChange={(e) => {
                            setProvider(e.target.value)
                            setModel('')
                        }}
                    >
                        {providers.map((p) => (
                            <option key={text(p.provider_id)} value={text(p.provider_id)}>
                                {text(p.display_name, label(p.provider_id))}
                            </option>
                        ))}
                    </select>
                </label>
                {needsKey && (
                    <label>
                        API key
                        <input
                            type="password"
                            aria-label="AI API key"
                            autoComplete="off"
                            required
                            minLength={8}
                            maxLength={512}
                            placeholder="Paste provider API key"
                            value={apiKey}
                            onChange={(e) => setApiKey(e.target.value)}
                        />
                    </label>
                )}
                <label>
                    Model (optional)
                    <input
                        aria-label="AI model"
                        maxLength={160}
                        placeholder={text(meta?.default_model, 'Default model')}
                        value={model}
                        onChange={(e) => setModel(e.target.value)}
                    />
                </label>
                {needsEndpoint && (
                    <label>
                        Endpoint URL
                        <input
                            aria-label="AI endpoint URL"
                            maxLength={256}
                            placeholder={
                                provider === 'ollama'
                                    ? 'http://127.0.0.1:11434'
                                    : 'https://api.example.com/v1'
                            }
                            value={endpoint}
                            onChange={(e) => setEndpoint(e.target.value)}
                        />
                    </label>
                )}
                <button className="primary" disabled={a.busy || (needsKey && apiKey.trim().length < 8)}>
                    <KeyRound />
                    {a.busy ? 'Saving…' : configured ? 'Update session key' : 'Save key for session'}
                </button>
                {configured && q.data.source === 'user_session' && (
                    <button type="button" disabled={a.busy} onClick={clearKey}>
                        <Trash2 />
                        Remove key
                    </button>
                )}
            </form>
            {a.error && <Notice alert>{a.error}</Notice>}
            {configured && (
                <small>
                    <Check /> Session AI access unlocked.
                </small>
            )}
        </Panel>
    )
}
