// The two pieces follow the supplied silhouette. This ornament carries no match data.
export function Emblem() {
    return (
        <svg className="emblem" aria-hidden="true" viewBox="0 0 730 549" fill="none">
            <defs>
                <pattern id="plot-grid" width="34" height="34" patternUnits="userSpaceOnUse">
                    <path d="M0 4V0H4" stroke="#74aec9" strokeWidth="1.5" />
                </pattern>
                <clipPath id="sweep-window">
                    <circle cx="362" cy="272" r="240" />
                </clipPath>
                <linearGradient id="lacquer" x2=".35" y2="1">
                    <stop stopColor="#ff6870" />
                    <stop offset=".44" stopColor="#ff4354" />
                    <stop offset="1" stopColor="#ee243c" />
                </linearGradient>
                <pattern
                    id="hatch"
                    width="6"
                    height="6"
                    patternUnits="userSpaceOnUse"
                    patternTransform="rotate(32)"
                >
                    <path d="M1 0V6" stroke="#ff5361" strokeWidth="2" />
                </pattern>
            </defs>
            <circle cx="362" cy="272" r="255" fill="#0a1019" stroke="#364956" strokeWidth="4" />
            <circle cx="362" cy="272" r="240" fill="url(#plot-grid)" opacity=".36" />
            <g clipPath="url(#sweep-window)">
                <path className="sweep" d="M112 36H612" stroke="#79eaff" strokeWidth="2" opacity="0" />
            </g>
            <g stroke="#39505d" transform="translate(362 272)">
                <g className="sight">
                    <circle r="248" strokeDasharray="2 9" strokeWidth="6" />
                    <circle r="232" strokeDasharray="300 64" />
                    <circle r="211" strokeDasharray="2 6" />
                    <path d="M-346 0H346M0-266V266" strokeDasharray="5 7" />
                </g>
                <circle
                    className="dial"
                    r="238"
                    stroke="#83eeff"
                    strokeWidth="5"
                    strokeDasharray="106 400 24 255 82 629"
                />
                {[0, 90, 180, 270].map((a) => (
                    <path
                        key={a}
                        transform={'rotate(' + a + ')'}
                        d="M-6 -258H6L0 -249Z"
                        stroke="none"
                        fill="#9cb3c5"
                    />
                ))}
            </g>
            <g stroke="#fb5063" opacity=".45">
                <path d="M135 18L444 534M302 9L615 530M213 522L555 12" />
                <path d="M611 72h84M638 79h57M35 461h80M35 468h47" />
            </g>
            <path fill="url(#hatch)" d="M454 427h84l12 20h-84zM174 93h92l9 15h-92z" />
            <g transform="translate(182 107) scale(5.55)">
                <g className="fin">
                    <path fill="#00d9fb" d="M0 60 15 35 30 60Z" />
                    <path fill="#80f6ff" d="M0 60 15 35 13 41Z" />
                </g>
                <g className="blade">
                    <path fill="url(#lacquer)" d="M0 0H29L32 5 36 0H65L46 28 65 60H36Z" />
                    <path fill="#ff9094" d="M0 0H29L29.6 1H.6ZM36 0H65L64.3 1H35.2Z" />
                    <path fill="#ae1237" opacity=".28" d="M32 5L46 28 65 0Z" />
                </g>
            </g>
            <g stroke="#96b3c3" strokeWidth="2">
                <path d="M35 98V72H61M695 442V468H669" />
            </g>
        </svg>
    )
}
