import { useSyncExternalStore } from 'react'

const key = 'sx-theme'
const colors = { dark: '#090b10', light: '#edf2f7', contrast: '#000000' }
export type Theme = keyof typeof colors

function parse(value: string | null | undefined): Theme {
    return value === 'light' || value === 'contrast' ? value : 'dark'
}

let switchFrame = 0
function apply(theme: Theme) {
    const root = document.documentElement
    if (root.dataset.theme && root.dataset.theme !== theme) {
        // Change foregrounds and backgrounds in the same paint. Hover
        // transitions can otherwise leave dark text on a dark tile mid-swap.
        root.dataset.themeChange = ''
        cancelAnimationFrame(switchFrame)
        switchFrame = requestAnimationFrame(() => {
            switchFrame = requestAnimationFrame(() => delete root.dataset.themeChange)
        })
    }
    root.dataset.theme = theme
    document.querySelector('meta[name="theme-color"]')?.setAttribute('content', colors[theme])
    window.dispatchEvent(new Event('sx:theme'))
}

export function initializeTheme() {
    apply(parse(localStorage.getItem(key)))
    window.addEventListener('storage', (event) => {
        if (event.storageArea === localStorage && (event.key === key || event.key === null)) {
            apply(parse(localStorage.getItem(key)))
        }
    })
}

export function setTheme(value: string) {
    const theme = parse(value)
    localStorage.setItem(key, theme)
    apply(theme)
}

function subscribe(update: () => void) {
    window.addEventListener('sx:theme', update)
    return () => window.removeEventListener('sx:theme', update)
}

export function useTheme() {
    return useSyncExternalStore(subscribe, () => parse(document.documentElement.dataset.theme))
}
