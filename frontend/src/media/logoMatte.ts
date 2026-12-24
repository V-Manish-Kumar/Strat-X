import type { Asset } from './registry.ts'

// Keep the artwork intact. Only the surface behind transparent pixels changes.
export const surfaces = {
    dark: '#10141e',
    light: '#d9e3ed',
    slate: '#7b8999',
}
type Matte = keyof typeof surfaces

const linear = Array.from({ length: 256 }, (_, i) => {
    const v = i / 255
    return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4
})
const luminance = (r: number, g: number, b: number) =>
    0.2126 * linear[r] + 0.7152 * linear[g] + 0.0722 * linear[b]

function score(pixels: Uint8ClampedArray, hex: string) {
    const color = parseInt(hex.slice(1), 16)
    const r = color >> 16,
        g = (color >> 8) & 255,
        b = color & 255
    const background = luminance(r, g, b) + 0.05
    let total = 0,
        weight = 0
    for (let i = 0; i < pixels.length; i += 4) {
        const alpha = pixels[i + 3] / 255
        if (alpha === 0) continue
        const foreground =
            luminance(
                Math.round(r + alpha * (pixels[i] - r)),
                Math.round(g + alpha * (pixels[i + 1] - g)),
                Math.round(b + alpha * (pixels[i + 2] - b)),
            ) + 0.05
        // Cap the reward so a few bright highlights cannot hide a dark wordmark.
        const contrast = Math.max(foreground / background, background / foreground)
        total += alpha * Math.min(contrast, 3.5)
        weight += alpha
    }
    return weight ? total / weight : 0
}

export function chooseMatte(pixels: Uint8ClampedArray): Matte {
    const dark = score(pixels, surfaces.dark)
    const light = score(pixels, surfaces.light)
    const slate = score(pixels, surfaces.slate)
    // Keep the existing tile for small differences. Slate suits two-tone marks.
    if (slate > Math.max(dark + 0.8, light + 0.2)) return 'slate'
    return light > dark + 0.6 ? 'light' : 'dark'
}

const cache = new Map<string, Matte>()
let sample: CanvasRenderingContext2D | null | undefined

export function logoMatte(asset: Asset, image: HTMLImageElement): Matte {
    if (asset.matte) return asset.matte
    if (asset.entityType !== 'team' || !asset.url.startsWith('/entity-media/')) return 'dark'
    const url = image.currentSrc || image.src
    const previous = cache.get(url)
    if (previous) return previous
    let matte: Matte = 'dark'
    try {
        if (sample === undefined) {
            const canvas = document.createElement('canvas')
            canvas.width = canvas.height = 48
            sample = canvas.getContext('2d', { willReadFrequently: true })
        }
        if (sample) {
            sample.clearRect(0, 0, 48, 48)
            sample.drawImage(image, 0, 0, 48, 48)
            matte = chooseMatte(sample.getImageData(0, 0, 48, 48).data)
        }
    } catch {
        // A browser can disable pixel reads. Keep the image visible either way.
        sample = undefined
    }
    cache.set(url, matte)
    return matte
}
