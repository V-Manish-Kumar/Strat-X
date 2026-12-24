import { Moon, Sun } from 'lucide-react'
import { setTheme, useTheme } from '../theme'

export function ThemeButton() {
    const light = useTheme() === 'light'
    const next = light ? 'dark' : 'light'
    const label = 'Switch to ' + next + ' mode'
    const Icon = light ? Moon : Sun
    return (
        <button
            type="button"
            className="icon theme-toggle"
            aria-label={label}
            title={label}
            onClick={() => setTheme(next)}
        >
            <Icon key={next} aria-hidden="true" />
        </button>
    )
}
