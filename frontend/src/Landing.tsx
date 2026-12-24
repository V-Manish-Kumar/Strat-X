import { useEffect, useState } from 'react'
import { ArrowRight, ArrowUpRight, ChartColumn, Cpu, Layers, ScanSearch } from 'lucide-react'
import { Brand } from './Brand'
import { ThemeButton } from './components/ThemeButton'
import { Emblem } from './Emblem'
import { Link } from './core'
const modes = ['Trends', 'Spatial', 'Outcomes']
// Original synthetic illustration, with each marker positioned relative to its layer.
const markers = [
    [
        [254, 108, 'node'],
        [419, 147, 'diamond'],
        [331, 175, 'diamond'],
    ],
    [
        [169, 165, 'diamond'],
        [254, 144, 'node'],
        [419, 147, 'diamond'],
    ],
    [
        [331, 175, 'diamond'],
        [419, 135, 'node'],
    ],
] as const
let introduced = false
function Plates() {
    const [pick, choose] = useState(-2)
    return (
        <div
            className="plates"
            data-filtered={pick >= 0}
            data-emblem={pick === -2}
            onPointerMove={(event) => {
                if (
                    pick !== -2 ||
                    event.pointerType !== 'mouse' ||
                    document.documentElement.dataset.motion === 'yes' ||
                    matchMedia('(prefers-reduced-motion:reduce)').matches
                )
                    return
                const node = event.currentTarget
                const bounds = node.getBoundingClientRect()
                const x = (event.clientX - bounds.left) / bounds.width - 0.5,
                    y = (event.clientY - bounds.top) / bounds.height - 0.5
                node.style.setProperty(
                    '--aim',
                    'translate(' + Math.round(x * 18) + 'px,' + Math.round(y * 18) + 'px)',
                )
            }}
            onPointerLeave={(event) => event.currentTarget.style.removeProperty('--aim')}
        >
            <div className="cover-pilot" aria-hidden="true" />
            <Emblem />
            <svg
                className="layers"
                aria-hidden={pick === -2}
                viewBox="0 0 730 549"
                role="img"
                aria-label="Synthetic illustration of three analysis layers. Use the layer buttons to isolate a plane."
            >
                <defs>
                    <linearGradient id="plate-light" x2="0" y2="1">
                        <stop stopColor="#174056" stopOpacity=".82" />
                        <stop offset="1" stopColor="#0c1b27" stopOpacity=".74" />
                    </linearGradient>
                    <pattern id="grid" patternUnits="userSpaceOnUse" width="22" height="22">
                        <path d="M22 0H0V22" fill="none" stroke="#6195ab" strokeWidth=".75" opacity=".6" />
                    </pattern>
                    <g id="diamond">
                        <path d="M0-9L9 0 0 9-9 0Z" stroke="#51ecfa" strokeWidth="3" fill="#0a1722" />
                    </g>
                    <g id="node" stroke="#ff505d" strokeWidth="2">
                        <circle r="10" fill="#0d121b" />
                        <path d="M-20 0h14M20 0H6M0-20v14M0 20V6" />
                        <circle r="2" fill="#ff4655" />
                    </g>
                </defs>
                <g opacity=".32" transform="matrix(1 .4 -1 .4 350 -440)">
                    <rect width="1300" height="1500" fill="url(#grid)" />
                </g>
                {[2, 1, 0].map((i) => (
                    <g key={i} transform={'translate(0 ' + i * 140 + ')'}>
                        <g className={'build-plane layer-' + i}>
                            <g className="plane" data-active={pick === i}>
                                <g transform="matrix(1 .39 -1 .44 331 34)">
                                    <rect
                                        width="267"
                                        height="267"
                                        fill="url(#plate-light)"
                                        stroke="#d2e4ec"
                                        strokeWidth="1.6"
                                    />
                                    <rect width="267" height="267" fill="url(#grid)" />
                                    <path d="M267 0V267" stroke="#46d9f3" strokeWidth="3" />
                                    <path
                                        className="brackets"
                                        d="M0 22V0H22M245 0H267V22M267 245V267H245M22 267H0V245"
                                        stroke="#66ebff"
                                        strokeWidth="5"
                                        fill="none"
                                    />
                                    {[1, 2, 3, 4, 5].map((j) => (
                                        <path
                                            key={j}
                                            d={'M' + j * 44 + ' 261v12 M261 ' + j * 44 + 'h12'}
                                            stroke="#b6cbd8"
                                            strokeWidth="2"
                                        />
                                    ))}
                                </g>
                                <path d="M480 92l50-17h176" fill="none" stroke="#e8f1f6" strokeWidth="1.5" />
                                <circle cx="480" cy="92" r="3" fill="white" />
                                <text
                                    x="706"
                                    y="66"
                                    textAnchor="end"
                                    fill="#e2edf6"
                                    fontWeight="bold"
                                    fontSize="16"
                                >
                                    <tspan className="layer-prefix">LAYER </tspan>0{i + 1} /{' '}
                                    {modes[i].toUpperCase()}
                                </text>
                                {markers[i].map(([x, y, shape]) => (
                                    <use key={x} href={'#' + shape} x={x} y={y} />
                                ))}
                            </g>
                        </g>
                    </g>
                ))}
                <g className="build-guides">
                    <path
                        className="guides"
                        d="M254 120V272M254 296V454M419 159V275M419 299V403M169 165V293M169 317V436M331 187V443"
                        stroke="#bfdbe4"
                        strokeDasharray="3 6"
                        strokeWidth="1.5"
                    />
                </g>
            </svg>
            <div className="legend" role="group" aria-label="Isolate an analysis layer">
                {pick !== -2 && <small className="preview-note">Synthetic preview</small>}
                <button
                    aria-label="Show STRAT-X emblem"
                    aria-pressed={pick === -2}
                    onClick={() => choose(-2)}
                >
                    <img alt="" width="18" height="17" src="/mark.svg" />
                </button>
                <button aria-pressed={pick === -1} onClick={() => choose(-1)}>
                    All layers
                </button>
                {modes.map((m, i) => (
                    <button key={m} aria-pressed={i === pick} onClick={() => choose(i === pick ? -1 : i)}>
                        {m}
                    </button>
                ))}
            </div>
        </div>
    )
}
const features = [
    [
        'Opponent scouting',
        'Compare attack and defence results by map, then open the series behind a finding.',
        ScanSearch,
    ],
    [
        'Spatial analysis',
        'Check where abilities were activated and where possession was observed at freeze time.',
        Layers,
    ],
    ['AI coaching', 'Ask a question, follow the specialists at work and inspect their evidence.', Cpu],
    ['Report studio', 'Review limitations and export preparation notes for your team.', ChartColumn],
] as const
export default function Landing() {
    const [idx, set] = useState(0)
    const [intro, setIntro] = useState(
        () => !introduced && document.documentElement.dataset.input !== 'keyboard',
    )
    useEffect(() => {
        introduced = true
        document.title = 'STRAT-X · Historical scouting'
    }, [])
    return (
        <main
            className="landing"
            data-intro={intro}
            tabIndex={-1}
            onPointerDownCapture={() => setIntro(false)}
            onKeyDownCapture={() => setIntro(false)}
        >
            <header>
                <Brand />
                <nav>
                    <a href="#platform">Platform</a>
                    <a href="#workflow">Workflow</a>
                </nav>
                <div className="row">
                    <Link to="/login">Sign in</Link>
                    <ThemeButton />
                    <Link className="primary" to="/dashboard">
                        Open workspace <ArrowUpRight />
                    </Link>
                </div>
            </header>
            <section className="hero">
                <div>
                    <div className="hero-message">
                        <h1 aria-label="See the patterns. Anticipate the play. Outthink the opponent.">
                            <svg aria-hidden="true" viewBox="0 0 860 328">
                                {['SEE THE PATTERNS.', 'ANTICIPATE THE PLAY.', 'OUTTHINK THE OPPONENT.'].map(
                                    (line, i) => (
                                        <text
                                            key={line}
                                            transform={'translate(2 ' + (99 + i * 108) + ') skewX(-7)'}
                                            textLength={[636, 718, 836][i]}
                                            lengthAdjust="spacingAndGlyphs"
                                            fill={i === 2 ? 'var(--headline-red, #ff4655)' : 'var(--ink)'}
                                            stroke={i === 2 ? 'var(--headline-red, #ff4655)' : 'var(--ink)'}
                                            strokeWidth="3"
                                        >
                                            {line}
                                        </text>
                                    ),
                                )}
                            </svg>
                        </h1>
                        <p>
                            Scout opponents with VALORANT match history. Review decisive rounds and build a
                            practice plan.
                        </p>
                    </div>
                    <div className="row">
                        <Link className="primary" to="/register">
                            Start scouting <ArrowRight />
                        </Link>
                        <a href="#platform">Explore platform</a>
                    </div>
                </div>
                <Plates />
            </section>
            <section id="platform" className="feature-nav" aria-label="Platform features">
                {features.map(([name, , Icon], i) => (
                    <button
                        aria-pressed={idx === i}
                        aria-controls="feature-detail"
                        key={name}
                        onClick={() => set(i)}
                    >
                        <Icon />
                        {name}
                    </button>
                ))}
            </section>
            <section id="workflow">
                <div id="feature-detail" aria-live="polite" aria-atomic="true">
                    {features.map(([name, description], i) => (
                        <div key={name} aria-hidden={i !== idx}>
                            <h2>{name}</h2>
                            <p>{description}</p>
                        </div>
                    ))}
                </div>
                <div className="steps">
                    <h2>From question to report</h2>
                    <ol>
                        <li>Choose an opponent and map.</li>
                        <li>Check the sample and inspect recorded rounds.</li>
                        <li>Review the evidence and export a practice brief.</li>
                    </ol>
                </div>
            </section>
            <footer>
                Built independently for Cloud9 × JetBrains Sky’s the Limit using historical GRID esports data.
                No affiliation with or endorsement by Riot Games, GRID or Cloud9.
            </footer>
        </main>
    )
}
