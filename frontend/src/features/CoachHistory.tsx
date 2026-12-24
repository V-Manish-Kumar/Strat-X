import { useRef, useState } from 'react'
import { MessageSquare, Trash2 } from 'lucide-react'
import { cache, send } from '../api/client'
import { Dialog, Link, Notice, Panel, State, go, useAction, useApp, useData } from '../core'
import { contextUrl, id, rows, text, type Row } from '../domain'

type Target = 'all' | { key: string; title: string }

function ConfirmDeletion({
    target,
    close,
    onDeleted,
}: {
    target: Target
    close: () => void
    onDeleted: () => void
}) {
    const { busy, error, run } = useAction()
    const all = target === 'all'
    function remove() {
        void run(async (signal) => {
            const path = all ? '/conversations' : (`/conversations/${id(target.key)}` as const)
            await send(path, {}, 'DELETE', signal)
            // Discard even inactive message queries so Back cannot reveal a deleted chat.
            cache.removeQueries({
                predicate: (q) => {
                    const key = String(q.queryKey[0])
                    return (key === path && !all) || key.startsWith(path + '/')
                },
            })
            onDeleted()
        })
    }
    return (
        <Dialog
            title={all ? 'Clear your AI Coach history?' : 'Delete conversation?'}
            close={close}
            busy={busy}
        >
            <p>
                {all ? (
                    'This permanently deletes all your conversations and messages, including older chats outside this list.'
                ) : (
                    <>
                        This permanently deletes <strong>“{target.title}”</strong> and all its messages.
                    </>
                )}{' '}
                You can’t undo this.
            </p>
            <p>
                Workflows will continue. Saved workflows and reports may still contain questions and
                responses.
            </p>
            {error && <Notice alert>{error}</Notice>}
            <div className="row coach-confirm">
                <button onClick={close} disabled={busy}>
                    Cancel
                </button>
                <button className="primary" disabled={busy} onClick={remove}>
                    <Trash2 />
                    {busy ? 'Deleting…' : all ? 'Delete all chats' : 'Delete conversation'}
                </button>
            </div>
        </Dialog>
    )
}

export function CoachHistory({ sending }: { sending: boolean }) {
    const { keyId, user, notify } = useApp()
    const history = useData('/conversations')
    const chats = rows(history.data.items)
    const [target, setTarget] = useState<Target>()
    const list = useRef<HTMLElement>(null)
    // Administrators can see other people's chats in the API's history list.
    const mine = (chat: Row) => chat.owner_user_id === user.user_id

    function deleted(selection: Target) {
        const matches = (chat: Row) =>
            selection === 'all' ? mine(chat) : chat.conversation_id === selection.key
        const active = chats.find((chat) => chat.conversation_id === keyId)
        const reset = selection === 'all' ? keyId && (!active || mine(active)) : keyId === selection.key
        const filter = { queryKey: ['/conversations'] }
        void cache.cancelQueries(filter)
        cache.setQueriesData<Row>(filter, (old) => {
            if (!old) return old
            const items = rows(old.items).filter((chat) => !matches(chat))
            return { ...old, items, count: items.length }
        })
        setTarget(undefined)
        if (reset) go('/coach', true)
        else requestAnimationFrame(() => (list.current?.querySelector('a') ?? list.current)?.focus())
        notify(selection === 'all' ? 'AI Coach history cleared' : 'Conversation deleted')
        // Backfill the list with any older records outside the last page.
        void cache.invalidateQueries(filter)
    }

    return (
        <Panel
            title="History"
            className="coach-history"
            action={
                !history.error &&
                chats.some(mine) && (
                    <button
                        className="link clear-history"
                        disabled={sending}
                        onClick={() => setTarget('all')}
                    >
                        Clear history
                    </button>
                )
            }
        >
            <State q={history}>
                <nav aria-label="Saved conversations" ref={list} tabIndex={-1}>
                    {chats.map((chat) => {
                        const key = text(chat.conversation_id)
                        const title = text(chat.title) || 'Untitled conversation'
                        return (
                            <div className="coach-entry" key={key}>
                                <Link
                                    className="item"
                                    aria-current={keyId === key ? 'page' : undefined}
                                    title={title}
                                    to={contextUrl(
                                        '/coach/' + id(key),
                                        text(chat.selected_team_id),
                                        text(chat.selected_map_id),
                                        { player: text(chat.selected_player_id) },
                                    )}
                                >
                                    <MessageSquare />
                                    <span>{title}</span>
                                </Link>
                                {mine(chat) && (
                                    <button
                                        className="icon"
                                        title="Delete conversation"
                                        aria-label={`Delete conversation “${title}”`}
                                        disabled={sending}
                                        onClick={() => setTarget({ key, title })}
                                    >
                                        <Trash2 />
                                    </button>
                                )}
                            </div>
                        )
                    })}
                    {!chats.length && <small>No conversations yet.</small>}
                </nav>
            </State>
            {target && (
                <ConfirmDeletion
                    target={target}
                    close={() => setTarget(undefined)}
                    onDeleted={() => deleted(target)}
                />
            )}
        </Panel>
    )
}
