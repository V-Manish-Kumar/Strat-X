// The display lettering echoes the cut corners and forward rake of the wordmark.
// The accessible name is a single heading, independent of SVG and system fonts.
const letters = {
    C: 'M24 14h-8V7H8v26h8v-8h8v10l-5 5H0V5L5 0h19Z',
    O: 'M0 5 5 0h19v35l-5 5H0ZM8 7v26h8V7Z',
    M: 'M0 40V0h10l6 22 6-22h10v40h-8V17l-6 20h-4L8 17v23Z',
    A: 'M0 40 8 0h13l8 40h-9l-1.5-9h-8L9 40ZM11.5 24h6L14.5 7Z',
    N: 'M0 40V0h8l10 23V0h8v40h-8L8 17v23Z',
    D: 'M0 0h20l5 5v30l-5 5H0ZM8 7v26h8.5V7Z',
    E: 'M0 0h22v7H8v9h12v7H8v10h14v7H0Z',
    T: 'M0 0h24v7h-8v33H8V7H0Z',
    R: 'M0 40V0h20l5 5v15l-5 5 6 15h-9l-6-15H8v15ZM8 7v11h9V7Z',
}
const positions = [0, 27, 54, 89, 123, 155, 184, 224, 251, 276, 305, 332, 357]
export function CommandTitle() {
    return (
        <h1 aria-label="Command Center">
            <svg viewBox="0 0 391 40" aria-hidden="true" fill="currentColor" fillRule="evenodd">
                <g transform="translate(7 0) skewX(-9)">
                    {Array.from('COMMANDCENTER', (name, i) => (
                        <path
                            key={i}
                            d={letters[name as keyof typeof letters]}
                            transform={'translate(' + positions[i] + ' 0)'}
                        />
                    ))}
                </g>
            </svg>
        </h1>
    )
}
