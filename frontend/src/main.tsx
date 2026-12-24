import {ResultIdentity} from './components/EntityAvatar'
import {
    lazy,
    Suspense,
    useEffect,
    useState,
    useLayoutEffect,
    useRef,
    Component,
    type ReactNode,
} from 'react'
import {
    Activity,
    ArrowUpRight,
    Bell,
    BookOpen,
    ChartNoAxesCombined,
    ChevronRight,
    ChevronsLeft,
    Eye,
    EyeOff,
    Command,
    FileChartColumn,
    Layers,
    LayoutDashboard,
    LogOut,
    Map,
    Menu,
    MessageSquare,
    PanelLeftOpen,
    ScanSearch,
    Search,
    Settings,
    Target,
    Users,
    UserRound,
    Waypoints,
    X,
} from 'lucide-react'
import { cache, clearPrivate, login, send } from './api/client'
import {
    Workspace,
    go,
    Link,
    Dialog,
    Loading,
    Notice,
    Evidence,
    State,
    Status,
    useAction,
    useData,
    useDebounce,
Title,
    useApp,
} from './core'
import { destination, id, label, rows, scope, strings, text, obj, type Row } from './domain'
import { Brand } from './Brand'
import './styles.css'
import './identity.css'
import './workspace.css'
import './flight.css'
import './field.css'
import './motion.css'
import './theme.css'
import { ThemeButton } from './components/ThemeButton'
import { initializeTheme } from './theme'
const Landing = lazy(() => import('./Landing')),
    Analysis = lazy(() => import('./features/Analysis')),
    Library = lazy(() => import('./features/Library')),
    Intel = lazy(() => import('./features/Intel')),
    Work = lazy(() => import('./features/Work'))
const groups = [
    [
        'Workspace',
        [
            ['dashboard', 'Command Center', LayoutDashboard],
            ['scouting', 'Opponent Scouting', ScanSearch],
            ['teams', 'Teams', Users],
            ['players', 'Players', UserRound],
            ['matches', 'Match Intelligence', Layers],
            ['compare', 'Compare', ChartNoAxesCombined],
        ],
    ],
    [
        'Analysis',
        [
            ['maps', 'Tactical Maps', Map],
            ['utility', 'Utility Intelligence', Waypoints],
            ['operator', 'Operator Profiler', Target],
            ['predictions', 'Predictive Intelligence', Activity],
        ],
    ],
    [
        'Coaching',
        [
            ['knowledge', 'Knowledge Explorer', BookOpen],
            ['coach', 'AI Coach', MessageSquare, 'conversations:manage'],
            ['workflows', 'Agent Workflows', Command, 'workflows:create'],
            ['reports', 'Reports', FileChartColumn, 'reports:create'],
        ],
    ],
    ['Preferences', [['settings', 'Settings', Settings]]],
] as const
const routes = groups.flatMap(
    ([, items]) => [...items] as readonly (readonly [string, string, typeof Menu, string?])[],
)
class Boundary extends Component<{ children: ReactNode }, { failed: boolean }> {
    state = { failed: false }
    static getDerivedStateFromError() {
        return { failed: true }
    }
    render() {
        return this.state.failed ? (
            <Notice alert action={<button onClick={() => location.reload()}>Reload</button>}>
                This view could not be rendered. Reload or choose another module.
            </Notice>
        ) : (
            this.props.children
        )
    }
}
function Auth({ register, enter }: { register: boolean; enter: (u: Row) => void }) {
    const a = useAction()
    const [revealed, reveal] = useState(false)
    useEffect(() => {
        document.title = (register ? 'Create an account' : 'Sign in') + ' · STRAT-X'
    }, [register])
    return (
        <main className="auth" tabIndex={-1}>
            <Brand />
            <ThemeButton />
            <form
                className="auth-form"
                onSubmit={(e) => {
                    e.preventDefault()
                    const f = new FormData(e.currentTarget),
                        username = String(f.get('username')).trim(),
                        password = String(f.get('password'))
                    void a.run(async () => {
                        if (register) await send('/auth/register', { username, password })
                        enter(await login({ username, password }))
                    })
                }}
            >
                <h1>{register ? 'Create an account' : 'Sign in'}</h1>
                <p>
                    {register
                        ? 'Register an analyst account on this STRAT-X server.'
                        : 'Open your scouting workspace.'}
                </p>
                <label>
                    Username
                    <input
                        name="username"
                        autoComplete="username"
                        required
                        minLength={register ? 3 : 1}
                        maxLength={64}
                        aria-describedby={a.error ? 'auth-error' : undefined}
                    />
                </label>
                <div className="password-field">
                    <label htmlFor="auth-password">Password</label>
                    <div>
                        <input
                            id="auth-password"
                            type={revealed ? 'text' : 'password'}
                            name="password"
                            autoComplete={register ? 'new-password' : 'current-password'}
                            minLength={register ? 8 : 1}
                            required
                            maxLength={256}
                            aria-describedby={a.error ? 'auth-error' : undefined}
                        />
                        <button
                            className="icon"
                            type="button"
                            aria-controls="auth-password"
                            aria-label={revealed ? 'Hide characters' : 'Reveal characters'}
                            onClick={() => reveal(!revealed)}
                        >
                            {revealed ? <EyeOff /> : <Eye />}
                        </button>
                    </div>
                </div>
                {register && <small>Use at least 8 characters.</small>}
                <button className="primary" disabled={a.busy} aria-busy={a.busy}>
                    {a.busy
                        ? register
                            ? 'Creating account…'
                            : 'Signing in…'
                        : register
                          ? 'Create account'
                          : 'Sign in'}
                    <ArrowUpRight />
                </button>
                <Link to={register ? '/login' : '/register'}>
                    {register ? 'Already registered? Sign in' : 'Create an analyst account'}
                </Link>
                <div className="auth-error" role="alert" id="auth-error">
                    {a.error}
                </div>
            </form>
        </main>
    )
}
const hrefOf = (r: Row) => {
    const x = id(r.id),
        kind = text(r.resource_type)
    return (
        {
            team: '/teams/' + x,
            player: '/players/' + x,
            map: '/maps/' + x,
            series: '/matches/' + x,
            match: '/matches/' + x,
            tournament: '/matches?tournament=' + x,
            report: '/reports/' + x,
        } as Record<string, string>
    )[kind]
}
function Palette({ close }: { close: () => void }) {
    const { can, inspect } = useApp(),
        [value, set] = useState(''),
        term = useDebounce(value.trim()),
        q = useData(term ? '/search' : undefined, { q: term }),
        reports = useData(term && can('reports:create') ? '/reports' : undefined)
    const [recent] = useState<string[]>(() => strings(cache.getQueryData(['recent'])))
    const found = [
        ...rows(q.data.items),
        ...rows(reports.data.items)
            .filter((r) => text(r.title).toLowerCase().includes(term.toLowerCase()))
            .map((r) => ({ name: r.title, id: r.report_id, resource_type: 'report' }) as Row),
    ]
    return (
        <Dialog title="Search & commands" close={close} instant>
            <div
                className="commands"
                onKeyDown={(e) => {
                    if (!['ArrowDown', 'ArrowUp'].includes(e.key)) return
                    const options = Array.from(e.currentTarget.querySelectorAll<HTMLElement>('input, .item'))
                    const at = options.indexOf(e.target as HTMLElement)
                    if (at < 0) return
                    e.preventDefault()
                    options[(at + (e.key === 'ArrowDown' ? 1 : -1) + options.length) % options.length].focus()
                }}
            >
                <input
                    autoFocus
                    type="search"
                    aria-label="Search everything"
                    placeholder="Team, player, map, match or page"
                    value={value}
                    onChange={(e) => set(e.target.value)}
                    onKeyDown={(e) => {
                        if (e.key === 'Enter' && !e.nativeEvent.isComposing) {
                            e.preventDefault()
                            if (term === value.trim())
                                e.currentTarget.parentElement?.querySelector<HTMLElement>('.item')?.click()
                        }
                    }}
/>
<div className="palette-guide"><span>{value ? 'Search results' : 'Open a workspace'}</span><span><kbd>↑</kbd> <kbd>↓</kbd> Navigate</span></div>
                {!value &&
                    recent.map((k) => (
                        <button className="item" key={k} onClick={() => set(k)}>
                            Recent · {k}
                        </button>
                    ))}
                <State q={q}>
                    {found.map((r, i) => (
                        <button
                            className="item"
                            key={i}
                            onClick={() => {
                                cache.setQueryData(
                                    ['recent'],
                                    [term, ...recent.filter((a) => a !== term)].slice(0, 4),
                                )
                                close()
                                const path = hrefOf(r)
                                if (path) go(path)
                                else inspect(label(r.resource_type), { ...r, ...obj(r.metadata) })
                            }}
                        >
<ResultIdentity row={r}/>
                            <small>
                                {label(r.resource_type)} · {text(r.id)}
                            </small>
                        </button>
                    ))}
                </State>
                {term && !q.loading && !found.length && <p>No matching records</p>}
                {routes
                    .filter(
                        ([, name, , permission]) =>
                            (!permission || can(permission)) &&
                            name.toLowerCase().includes(value.toLowerCase()),
                    )
                    .map(([path, name, Icon]) => (
                        <Link className="item" key={path} to={'/' + path} onClick={close}>
                            <Icon />
                            {name}
                            <ChevronRight />
                        </Link>
                    ))}
            </div>
        </Dialog>
    )
}
const required: Record<string, string> = {
    scouting: 'tactical_analytics',
    compare: 'tactical_analytics',
    utility: 'utility_intelligence',
    operator: 'operator_profiling',
    maps: 'spatial_visualization',
    predictions: 'ml_inference',
    knowledge: 'knowledge_retrieval',
    teams: 'historical_data',
    players: 'historical_data',
    matches: 'historical_data',
    replay: 'historical_data',
}
function Capability({ children }: { children: ReactNode }) {
    const { page, caps } = useApp()
    const key = required[page]
    const unavailable =
        key &&
        [
            obj(caps[key]),
            ...(['knowledge', 'predictions'].includes(page) ? [] : [obj(caps.historical_data)]),
        ].find((v) => /^(BLOCKED|UNAVAILABLE|REQUIRES_CONFIGURATION|DISABLED)/.test(text(v.status)))
    if (unavailable)
        return (
            <section>
<Title title={label(key)} />
                <Notice alert action={<Link to="/settings">Check data coverage</Link>}>
                    {text(unavailable.reason, 'This service is unavailable.')}
                </Notice>
            </section>
        )
    return children
}
function Shell() {
    const { user, page, can, logout, caps, s } = useApp()
    const rail = useRef<HTMLElement>(null)
    const previous = useRef<HTMLElement | null>(null)
    useLayoutEffect(() => {
        const next = rail.current?.querySelector<HTMLElement>('a[aria-current="page"]') ?? null
        const old = previous.current
        previous.current = next
        const plate = next?.querySelector('.rail-plate')
        const root = document.documentElement
        const media = matchMedia('(prefers-reduced-motion: reduce)')
        if (
            !old ||
            !next ||
            !plate ||
            !old.isConnected ||
            !next.offsetWidth ||
            root.dataset.input !== 'pointer' ||
            root.dataset.motion === 'yes' ||
            media.matches
        )
            return
        const dy = old.getBoundingClientRect().top - next.getBoundingClientRect().top
        if (!dy) return
        const movement = plate.animate(
            [{ transform: 'translateY(' + dy + 'px)' }, { transform: 'translateY(0)' }],
            { duration: 215, easing: 'cubic-bezier(.2,.8,.25,1)' },
        )
        const stop = () => movement.cancel()
        document.addEventListener('keydown', stop, { once: true })
        media.addEventListener('change', stop)
        return () => {
            document.removeEventListener('keydown', stop)
            media.removeEventListener('change', stop)
            stop()
        }
    }, [page])
    const [mini, setMini] = useState(localStorage.getItem('sx-mini') === 'yes'),
        [overlay, set] = useState(''),
        [mobile, show] = useState(false)
    const activity = useData(can('workflows:create') ? '/dashboard/activity' : undefined, {}, 30000)
    const running = rows(activity.data.workflows).filter((r) =>
        ['RUNNING', 'QUEUED', 'WAITING_FOR_REVIEW'].includes(text(r.status)),
    )
    const route = routes.find((r) => r[0] === page),
        name = route?.[1] ?? (page === 'replay' ? 'Round replay' : 'Page unavailable')
    useEffect(() => {
        document.title = name + ' · STRAT-X'
        // The capability check may finish after the initial navigation frame.
        if (document.activeElement === document.body) {
            document.getElementById('content')?.focus({ preventScroll: true })
        }
        show(false)
        set('')
    }, [name])
    useEffect(() => {
        const shortcut = (e: KeyboardEvent) => {
            if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
                e.preventDefault()
                set('search')
            }
            if (e.key === 'Escape') show(false)
        }
        document.addEventListener('keydown', shortcut)
        return () => document.removeEventListener('keydown', shortcut)
    }, [])
    const nav = (
        <>
            <div className="nav-header">
                <Brand to="/dashboard" />
                <button className="icon mobile" aria-label="Close menu" onClick={() => show(false)}>
                    <X />
                </button>
            </div>
            {groups.map(([title, items]) => (
                <section key={title}>
<h2><i aria-hidden="true"/>{title}</h2>
                    {items.map(([path, name, Icon, permission]) =>
                        permission && !can(permission) ? null : (
                            <Link
                                onClick={() => show(false)}
                                key={path}
                                to={'/' + path}
                                aria-label={name}
                                title={name}
                                aria-current={path === page ? 'page' : undefined}
                            >
                                {path === page && <i className="rail-plate" aria-hidden="true" />}
                                <Icon />
<span>{name}</span>{path===page&&<ChevronRight className="nav-arrow" aria-hidden="true"/>}
                            </Link>
                        ),
                    )}
                </section>
            ))}
            <button
                className="fold"
                aria-label={mini ? 'Expand navigation' : 'Collapse navigation'}
                aria-expanded={!mini}
                onClick={() => {
                    setMini(!mini)
                    localStorage.setItem('sx-mini', mini ? 'no' : 'yes')
                }}
            >
                {mini ? (
                    <PanelLeftOpen />
                ) : (
                    <>
                        <ChevronsLeft />
                        Collapse
                    </>
                )}
            </button>
        </>
    )
    const Page = ['dashboard', 'scouting', 'utility', 'operator', 'maps', 'compare'].includes(page)
        ? Analysis
        : ['players', 'teams', 'matches', 'replay'].includes(page)
          ? Library
          : ['predictions', 'knowledge', 'settings'].includes(page)
            ? Intel
            : Work
    return (
        <div className={'shell' + (mini ? ' mini' : '')} data-page={page}>
            <a href="#content" className="skip">
                Skip to content
            </a>
            <nav ref={rail} className="rail" aria-label="Workspace">
                {nav}
            </nav>
            {mobile && (
                <Dialog title="Navigation" close={() => show(false)} drawer>
                    <nav className="rail sheet">{nav}</nav>
                </Dialog>
            )}
            <div className="stage">
                <header className="top">
                    <button className="icon mobile" aria-label="Open menu" onClick={() => show(true)}>
                        <Menu />
                    </button>
                    <button
                        className="search"
                        aria-label="Search workspace"
                        aria-keyshortcuts="Control+k Meta+k"
                        onClick={() => set('search')}
>
                        <Search />
                        <span>Search workspace</span>
                        <kbd>Ctrl K</kbd>
                    </button>
<Link to="/settings" className="dataset" title="Review coverage in Settings">
                        <Status
                            value={
                                obj(caps.historical_data).status === 'AVAILABLE'
                                    ? 'Historical data'
                                    : (obj(caps.historical_data).status ?? 'Checking data')
                            }
                        />
                    </Link>
                    {localStorage.getItem('sx-updates') !== 'yes' && running.length > 0 && (
                        <Link to="/workflows" aria-label="Active workflows">
                            <Activity />
                            {running.length}
                        </Link>
                    )}
                    <ThemeButton />
                    <button className="icon" aria-label="Notifications" onClick={() => set('activity')}>
                        <Bell />
                    </button>
                    <button className="avatar" aria-label="Account menu" onClick={() => set('account')}>
                        {text(user.username).slice(0, 2).toUpperCase()}
                    </button>
                </header>
                <main id="content" tabIndex={-1}>
                    {page !== 'dashboard' && (
<nav className="crumb" aria-label="Breadcrumb">
<Link to="/dashboard">Workspace</Link><ChevronRight/>
{page==='replay'? <><Link to="/matches">Match Intelligence</Link><ChevronRight/></>:null}
{route&&location.pathname.split('/')[2]&&page!=='replay'?<><Link to={'/'+page}>{name}</Link><ChevronRight/><span aria-current="page">{({teams:'Team profile',players:'Player profile',matches:'Series review',operator:'Player scope',reports:'Brief',workflows:'Run',coach:'Conversation'} as Record<string,string>)[page]??'Details'}</span></>:<span aria-current="page">{name}</span>}
{s.map&&<span className="crumb-scope"><Map/> {label(s.map)}</span>}
</nav>
                    )}
                    <Boundary key={location.pathname}>
                        <Suspense fallback={<Loading />}>
                            {!route && page !== 'replay' ? (
                                <div className="missing">
<span className="fault">404</span><h1>Page not found</h1>
                                    <p>Check the address or search for a team, player or match.</p>
                                    <Link className="primary" to="/dashboard">
                                        Open Command Center
                                    </Link>
                                </div>
                            ) : route?.[3] && !can(route[3]) ? (
                                <Notice alert>Access denied for this role.</Notice>
                            ) : (
                                <Capability>
                                    <Page key={location.pathname} />
                                </Capability>
                            )}
                        </Suspense>
                    </Boundary>
                </main>
            </div>
            {overlay === 'search' && <Palette close={() => set('')} />}
            {overlay === 'account' && (
                <Dialog title={text(user.username)} close={() => set('')}>
<div className="account-card"><span className="avatar">{text(user.username).slice(0,2).toUpperCase()}</span><p>{strings(user.roles).map(label).join(' · ')}</p></div>
                    <Link className="item" to="/settings">
                        Settings
                        <Settings />
                    </Link>
                    <button className="item" onClick={logout}>
                        Sign out <LogOut />
                    </button>
                </Dialog>
            )}
            {overlay === 'activity' && (
                <Dialog title="Notifications" close={() => set('')}>
                    <State q={activity}>
                        {rows(activity.data.workflows).length ? (
                            rows(activity.data.workflows)
                                .slice(0, 10)
                                .map((w) => (
                                    <Link
                                        className="item"
                                        key={text(w.workflow_id)}
                                        to={'/workflows/' + id(w.workflow_id)}
                                        onClick={() => set('')}
                                    >
                                        {label(w.workflow_type)}
                                        <Status value={w.status} />
                                    </Link>
                                ))
                        ) : (
<Notice>No workflow updates.</Notice>
                        )}
                    </State>
                </Dialog>
            )}
        </div>
    )
}
function App() {
    const [href, route] = useState(location.href),
        url = new URL(href),
        [, page = '', raw = '', ...rest] = url.pathname.split('/'),
        [user, setUser] = useState<Row>(),
        [toast, setToast] = useState({ text: '', visible: false }),
        [drawer, inspect] = useState<{ title: string; row: Row }>()
    const pub = ['', 'login', 'register'].includes(page),
        me = useData(!pub && !user ? '/auth/me' : undefined),
        current = user ?? me.data,
        caps = useData(current.user_id ? '/system/capabilities' : undefined)
    useEffect(() => {
        const change = () => {
                route(location.href)
                inspect(undefined)
            },
            expired = () => {
                setUser(undefined)
                if (!['/', '/login', '/register'].includes(location.pathname))
                    go('/login?next=' + encodeURIComponent(location.pathname + location.search), true)
            }
        for (const event of ['popstate', 'stratx:route']) window.addEventListener(event, change)
        window.addEventListener('stratx:expired', expired)
        cache.mount()
        return () => {
            cache.unmount()
            for (const event of ['popstate', 'stratx:route']) window.removeEventListener(event, change)
            window.removeEventListener('stratx:expired', expired)
        }
    }, [])
    function notify(text: string) {
        setToast({ text, visible: true })
    }
    useEffect(() => {
        if (!toast.visible) return
        // Keep the outgoing text in place until the surface has faded.
        const t = setTimeout(() => setToast({ ...toast, visible: false }), 4500)
        return () => clearTimeout(t)
    }, [toast])
    useEffect(() => {
        if (me.data.user_id) setUser(me.data)
    }, [me.data])
    async function logout() {
        try {
            await send('/auth/logout')
            clearPrivate()
            setUser(undefined)
            go('/login', true)
        } catch {
            notify('Sign-out failed. Reconnect and try again.')
        }
    }
    let keyId = ''
    try {
        keyId = decodeURIComponent(raw)
    } catch {
        keyId = '?'
    }
    if (
        rest.some(Boolean) ||
        (raw &&
            ![
                'teams',
                'players',
                'maps',
                'matches',
                'operator',
                'replay',
                'scouting',
                'coach',
                'workflows',
                'reports',
            ].includes(page)) ||
        /[\/?#]/.test(keyId) ||
        ['.', '..'].includes(keyId)
    )
        return (
<main className="missing"><span className="fault">404</span><h1>Page unavailable</h1><Link to="/">Return home</Link></main>
        )
    if (pub)
        return (
            <Suspense fallback={<Loading />}>
                {page ? (
                    <Auth
                        key={page}
                        register={page === 'register'}
                        enter={(u) => {
                            setUser(u)
                            go(destination(url.searchParams.get('next') || ''), true)
                        }}
                    />
                ) : (
                    <Landing />
                )}
            </Suspense>
        )
    if (!current.user_id)
        return (
            <main>
                <State q={me}>
                    <Link to="/login">Sign in</Link>
                </State>
            </main>
        )
    if (caps.loading)
        return (
            <main>
                <Loading />
            </main>
        )
    if (caps.error && page !== 'settings')
        return (
            <main>
                <State q={caps}>
                    <Link to="/settings">Settings</Link>
                </State>
            </main>
        )
    return (
        <Workspace.Provider
            value={{
                user: current,
                page,
                keyId,
                p: url.searchParams,
                s: scope(url.searchParams),
                caps: caps.data,
                can: (perm) => strings(current.permissions).includes(perm),
                inspect: (title, row) => inspect({ title, row }),
                notify,
                logout,
            }}
        >
            <Shell key={text(current.user_id)} />
            {drawer && (
                <Dialog title={drawer.title} drawer close={() => inspect(undefined)}>
                    <Evidence row={drawer.row} />
                </Dialog>
            )}
            <div role="status" aria-atomic="true">
                <div className="toast" data-visible={toast.visible}>
                    {toast.text}
                </div>
            </div>
        </Workspace.Provider>
    )
}
document.documentElement.dataset.motion = localStorage.getItem('sx-motion') || 'system'
initializeTheme()
export default App
