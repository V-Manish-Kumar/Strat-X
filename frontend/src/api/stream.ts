import { useState, useEffect } from 'react'
import { ApiError, read, request } from './client'
import { done, eventsFor, id, list, splitStream, type RunEvent } from '../domain'
import { invalidate } from '../core'
export function useStream(run: string) {
    const [events, save] = useState<RunEvent[]>([]),
        [status, show] = useState('Connecting')
    useEffect(() => {
        save([])
        show('Connecting')
        if (!run) return
        const controller = new AbortController(),
            signal = controller.signal
        let seen: RunEvent[] = [],
            timer: number,
            failures = 0
        function accept(incoming: unknown[]) {
            if (signal.aborted) return
            const all = eventsFor(run, seen, incoming)
            if (all.length === seen.length) return
            seen = all
            save(all)
            invalidate('/workflows/' + id(run), '/dashboard/activity', '/conversations', '/reports')
        }
        async function connect() {
            let finished = false
            const cursor = seen.at(-1)?.seq_id || 0
            try {
                const r = await request(
                    `/workflows/${id(run)}/events`,
                    { signal, headers: { Accept: 'text/event-stream', 'Last-Event-ID': String(cursor) } },
                    { max_wait_seconds: 10 },
                )
                if (!r.headers.get('content-type')?.includes('text/event-stream') || !r.body)
                    throw Error('Stream unavailable')
                const stream = r.body.pipeThrough(new TextDecoderStream()).getReader()
                show('Connected')
                failures = 0
                let buffer = ''
                while (!signal.aborted) {
                    const next = await stream.read()
                    if (next.done) break
                    const { records, rest } = splitStream(buffer + next.value)
                    buffer = rest
                    accept(records)
                }
            } catch (e) {
                if (signal.aborted) return
                if (e instanceof ApiError && [401, 403, 404].includes(e.status)) {
                    show('Access unavailable')
                    return
                }
                failures++
                show('Polling activity')
                try {
                    const r = await read(`/workflows/${id(run)}/trace`, { after_seq: cursor }, signal)
                    accept(list(r.events))
                } catch {
                    if (!signal.aborted) show('Disconnected · retrying')
                }
            }
            if (signal.aborted) return
            try {
                const r = await read(`/workflows/${id(run)}`, {}, signal)
                finished = done(r.status)
                if (finished) {
                    const t = await read(
                        `/workflows/${id(run)}/trace`,
                        { after_seq: seen.at(-1)?.seq_id ?? 0 },
                        signal,
                    )
                    accept(list(t.events))
                    show('Stream complete')
                    invalidate('/workflows/' + id(run))
                }
            } catch {
                finished = false
            }
            if (!signal.aborted && !finished)
                timer = window.setTimeout(connect, Math.min(15000, 800 * 2 ** failures))
        }
        void connect()
        return () => {
            controller.abort()
            clearTimeout(timer)
        }
    }, [run])
    return { status, events: events.filter((e) => e.workflow_id === run) }
}
