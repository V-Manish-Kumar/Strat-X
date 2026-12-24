import { createRoot } from 'react-dom/client'
import App from './main'
// The shortcut path stays immediate even when the last interaction was a pointer click.
function markInput(mode: 'keyboard' | 'pointer') {
    const root = document.documentElement
    if (root.dataset.input !== mode) root.dataset.input = mode
}
document.addEventListener('keydown', () => markInput('keyboard'), true)
document.addEventListener('pointerdown', () => markInput('pointer'), true)
createRoot(document.getElementById('root')!).render(<App />)
