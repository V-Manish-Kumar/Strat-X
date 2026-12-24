import { Link } from './core'
export function Brand({ to = '/' }: { to?: string }) {
    return (
        <Link to={to} className="brand" aria-label="STRAT-X home">
            <img width={35} height={32} alt="" src="/mark.svg" />
            <svg width="135" height="24" viewBox="0 0 170 28" aria-hidden="true">
                <g fill="var(--ink)" transform="translate(7 1) skewX(-15)">
                    <path
                        d="M0 26v-7h7v1h10v-4H3l-3-3V4l4-4h20v7H7v3h14l3 3v9l-4 4ZM26 0h24v7h-8v19h-8V7h-8ZM52 0h21l4 4v10l-5 3 6 9h-9l-6-9h-3v9h-8zm8 6v5h10V6Z"
                        fillRule="evenodd"
                    />
                    <path fillRule="evenodd" d="m79 26 9-26h12l9 26h-8l-2-5H88l-2 5zm11-11h7l-3-10z" />
                    <path d="M105 0h25v7h-8v19h-8V7h-9zm23 11h11v5h-11zm11-11h9l5 7 5-7h9l-10 13 10 13h-9l-5-7-5 7h-9l10-13Z" />
                </g>
            </svg>
        </Link>
    )
}
