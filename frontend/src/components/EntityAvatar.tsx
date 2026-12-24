import { useState, useSyncExternalStore, type CSSProperties } from 'react'
import { Crosshair, Landmark, Map as MapIcon, Shield, UserRound, Zap } from 'lucide-react'
import { text, fmt, label, type Row } from '../domain'
import { assets, resolveAsset } from '../media/catalog'
import { logoMatte, surfaces } from '../media/logoMatte'
import { initials, kinds, type Kind, type Reference, type Asset } from '../media/registry'
import './entities.css'

const errors = new Map<string, number>()
function subscribe(update: () => void) {
    window.addEventListener('sx:images', update)
    window.addEventListener('storage', update)
    return () => {
        window.removeEventListener('sx:images', update)
        window.removeEventListener('storage', update)
    }
}
const canLoad = () => localStorage.getItem('sx-external-marks') !== 'off'
const useMarks = () => useSyncExternalStore(subscribe, canLoad)
type Identity = Omit<Reference, 'kind'> & { large?: boolean; hideWhenMissing?: boolean }
type Props = Identity & { kind: Kind }
const symbols = {
    team: Shield,
    player: UserRound,
    agent: UserRound,
    ability: Zap,
    map: MapIcon,
    minimap: MapIcon,
    weapon: Crosshair,
    tournament: Landmark,
}
function Placeholder({ kind, id, name }: Props) {
    const words = text(name) || (!['team', 'player'].includes(kind) ? label(id) : '')
    const Symbol = symbols[kind]
    return (
        <span className="entity-fallback">
            {words && ['team', 'player', 'agent'].includes(kind) ? initials(words) : <Symbol />}
        </span>
    )
}
export function EntityAvatar(props: Props) {
    const online = useMarks()
    const media = resolveAsset(props)
    const asset = media && (online || media.url.startsWith('/')) ? media : undefined
    if (!asset && props.hideWhenMissing) return null
    return <AvatarFrame key={asset?.url} {...props} asset={asset} />
}
function AvatarFrame({ asset, ...props }: Props & { asset?: Asset }) {
    const [state, set] = useState<'loading' | 'failed' | keyof typeof surfaces>(() =>
        !asset || (errors.get(asset.url) ?? 0) > Date.now() ? 'failed' : 'loading',
    )
    if (state === 'failed' && props.hideWhenMissing) return null
    const matte = state === 'loading' || state === 'failed' ? undefined : state
    return (
        <span
            className="crest entity"
            data-kind={props.kind}
            aria-hidden="true"
            style={asset?.accent ? ({ '--club-tone': asset.accent } as CSSProperties) : undefined}
        >
            {!props.hideWhenMissing && <Placeholder {...props} />}
            {asset && state !== 'failed' && (
                <img
                    src={asset.url}
                    srcSet={asset.largeUrl ? asset.url + ' 1x, ' + asset.largeUrl + ' 2x' : undefined}
                    width={props.large ? 160 : 64}
                    height={props.large ? 160 : 64}
                    alt=""
                    loading="lazy"
                    decoding="async"
                    referrerPolicy="no-referrer"
                    data-state={matte ? 'loaded' : 'loading'}
                    data-matte={matte}
                    style={matte ? { backgroundColor: surfaces[matte] } : undefined}
                    onLoad={(e) => {
                        errors.delete(asset.url)
                        set(logoMatte(asset, e.currentTarget))
                    }}
                    onError={() => {
                        errors.set(asset.url, Date.now() + 300000)
                        set('failed')
                    }}
                />
            )}
        </span>
    )
}
export const TeamLogo = (props: Identity) => <EntityAvatar {...props} kind="team" />
export const PlayerPortrait = (props: Identity) => <EntityAvatar {...props} kind="player" />
export const AgentPortrait = (props: Identity) => <EntityAvatar {...props} kind="agent" />
export const AbilityIcon = (props: Identity) => <EntityAvatar {...props} kind="ability" />
export const MapThumbnail = (props: Identity) => <EntityAvatar {...props} kind="map" />
export const WeaponIcon = (props: Identity) => <EntityAvatar {...props} kind="weapon" />
export const TournamentLogo = (props: Identity) => <EntityAvatar {...props} kind="tournament" />

export function EntityName(props: Props) {
    const value =
        text(props.name) ||
        (['player', 'team', 'tournament'].includes(props.kind) ? text(props.id) : label(props.id))
    return value ? (
        <span className="entity-name">
            <EntityAvatar {...props} />
            <span>{value}</span>
        </span>
    ) : (
        <>—</>
    )
}
export function ResultIdentity({ row }: { row: Row }) {
    const kind = text(row.resource_type) as Kind
    return kinds.includes(kind) ? (
        <EntityName kind={kind} id={row.id} name={row.name} source={row.source_label} />
    ) : (
        <span>{text(row.name)}</span>
    )
}
// Exact structured fields only. Do not infer identity from prose or unstructured references.
export function FieldValue({ row, field }: { row: Row; field: string }) {
    const keys: Record<string, Kind> = {
        team: 'team',
        team1: 'team',
        team2: 'team',
        opponent: 'team',
        latest_team: 'team',
        player: 'player',
        target_player: 'player',
        map: 'map',
        ability: 'ability',
        weapon: 'weapon',
        tournament: 'tournament',
    }
    const prefix = field.replace(/_(id|name)$/, '')
    const kind = field === prefix ? undefined : keys[prefix]
    if (!kind || !text(row[field])) return <>{fmt(row[field])}</>
    return (
        <EntityName
            kind={kind}
            id={row[prefix + '_id']}
            name={row[field]}
            source={row.source_label}
            at={row.scheduled_start ?? row.occurred_at}
        />
    )
}
export function EntitySources() {
    const remote = useMarks()
    return (
        <section id="setting-4" tabIndex={-1} className="panel entity-settings">
            <div className="panel-head">
                <h2>Images and attribution</h2>
            </div>
            <label>
                <input
                    type="checkbox"
                    checked={remote}
                    onChange={(e) => {
                        localStorage.setItem('sx-external-marks', e.target.checked ? 'on' : 'off')
                        window.dispatchEvent(new Event('sx:images'))
                    }}
                />
                Load reviewed team logos from Wikimedia Commons
            </label>
            <p>
                Only visible team marks use the image host. It receives your IP address and the image path. No
                account, match, or player IDs are sent.
            </p>
            <small>
                Initials and outlined icons are placeholders. Team marks identify their owners and do not
                imply endorsement. Player photos from external sources are disabled for this dataset.
            </small>
            <details>
                <summary>Media sources and rights</summary>
                {assets.map((a, i) => (
                    <div className="credit-line" key={i}>
                        <a href={a.sourceUrl} target="_blank" rel="noopener noreferrer">
                            {a.attribution}
                        </a>
                        <small>
                            {a.license} ·{' '}
                            {a.usage === 'identification'
                                ? 'Identification only · Trademarks retained'
                                : 'Licensed'}{' '}
                            · Reviewed {a.lastVerified.slice(0, 10)}
                        </small>
                    </div>
                ))}
                {!assets.length && <p>No reviewed images are installed.</p>}
            </details>
        </section>
    )
}
