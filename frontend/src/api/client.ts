import { QueryClient } from '@tanstack/query-core'
import { obj, text, type Row, query, type Params } from '../domain.ts'
import type { Route, Schemas } from './generated.ts'
export const cache = new QueryClient({
    defaultOptions: {
        queries: {
            staleTime: 45000,
            gcTime: 180000,
            refetchOnWindowFocus: false,
            retry: (attempt, error) => attempt < 1 && (!(error instanceof ApiError) || error.status >= 500),
        },
    },
})
export class ApiError extends Error {
    status: number
    constructor(status: number, detail: string) {
        super(detail)
        this.status = status
    }
}
const base = (import.meta.env?.VITE_API_BASE_URL ?? '').replace(/\/$/, '')
export const urlFor = (path: Route, p: Params = {}) =>
    base + (path.startsWith('/health/') ? '' : '/api/v1') + path + query(p)
function token() {
    return document.cookie
        .split('; ')
        .find((x) => x.startsWith('stratx_csrf_token='))
        ?.split('=')
        .slice(1)
        .join('=')
}
export function errorMessage(x: unknown, status: number) {
    const body = obj(x),
        error = obj(body.error)
    return (
        text(error.message) ||
        text(body.detail) ||
        text(body.message) ||
        text(obj(Array.isArray(body.detail) ? body.detail[0] : undefined).msg) ||
        (
            {
                401: 'Sign in to continue.',
                403: 'Your account cannot access this resource.',
                404: 'This resource was not found.',
                422: 'This scope is unsupported. Check your filters.',
                429: 'Request limit reached. Try again shortly.',
            } as Record<number, string>
        )[status] ||
        'Request failed (' + status + '). Please retry.'
    )
}
let renewal: Promise<void> | undefined
let generation = 0
export function clearPrivate() {
    generation++
    void cache.cancelQueries()
    cache.clear()
}
export async function request(
    path: Route,
    init: RequestInit = {},
    params: Params = {},
    renew = true,
): Promise<Response> {
    const current = generation
    const headers = new Headers(init.headers)
    if (init.body) headers.set('Content-Type', 'application/json')
    const csrf = token()
    if (init.method && init.method !== 'GET' && csrf) headers.set('X-CSRF-Token', csrf)
    const timeout = AbortSignal.timeout(150000)
    const signal = init.signal ? AbortSignal.any([timeout, init.signal]) : timeout
    let r: Response
    try {
        r = await fetch(urlFor(path, params), {
            ...init,
            headers,
            signal,
            credentials: 'include',
            cache: 'no-store',
            redirect: 'error',
        })
    } catch (e) {
        if (init.signal?.aborted) throw e
        throw new ApiError(
            0,
            timeout.aborted
                ? 'The server timed out. Try a smaller scope.'
                : 'Cannot reach STRAT-X. Check the local API and network.',
        )
    }
    if (current !== generation) throw new DOMException('Session changed', 'AbortError')
    if (r.status === 401 && renew && !['/auth/login', '/auth/register', '/auth/refresh'].includes(path)) {
        if (csrf) {
            renewal ??= request('/auth/refresh', { method: 'POST', body: '{}' }, {}, false)
                .then(() => {})
                .finally(() => {
                    renewal = undefined
                })
            try {
                await renewal
                if (generation === current) return request(path, init, params, false)
            } catch (e) {
                if (!(e instanceof ApiError) || ![401, 403].includes(e.status)) throw e
            }
        }
    }
    if (!r.ok) {
        if (path === '/auth/login' && r.status === 401) {
            throw new ApiError(401, 'Check your username and password, then try again.')
        }
        if (
            r.status === 401 &&
            !['/auth/login', '/auth/register', '/auth/refresh'].includes(path) &&
            generation === current
        ) {
            clearPrivate()
            window.dispatchEvent(new Event('stratx:expired'))
        }
        throw new ApiError(r.status, errorMessage(await r.json().catch(() => null), r.status))
    }
    return r
}
export async function read(path: Route, params: Params = {}, signal?: AbortSignal) {
    const r = await request(path, { signal }, params)
    return obj(await r.json())
}
export async function send(
    path: Route,
    body: Row = {},
    method: 'POST' | 'PUT' | 'PATCH' | 'DELETE' = 'POST',
    signal?: AbortSignal,
    key?: string,
) {
    const r = await request(path, {
        method,
        signal,
        headers: key ? { 'Idempotency-Key': key } : undefined,
        body: method === 'DELETE' ? undefined : JSON.stringify(body),
    })
    return r.status === 204 ? {} : obj(await r.json())
}
export async function login(body: Schemas['LoginRequest']) {
    await send('/auth/login', body)
    clearPrivate()
    return read('/auth/me')
}
