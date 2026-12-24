import { useState } from 'react'
import { ArrowUpRight, Check, ChevronRight, FileText, Search, Trophy } from 'lucide-react'
import { date, fmt, id, label, number, obj, rows, text, type Row } from '../domain'
import { Link, State, Status, useData, useDebounce } from '../core'
import {TeamLogo,EntityName} from './EntityAvatar'
import './records.css'

export function SquadSelect({select,compact=false}: {select:(id:string)=>void;compact?:boolean}){
 const [input,setInput]=useState('')
 const search=useDebounce(input.trim())
 const q=useData('/teams',{q:search,limit:compact?4:12})
 const teams=rows(q.data.items)
 return <div className={'squad-pick'+(compact?' small-set':'')}>
 <div className="find-record"><Search aria-hidden="true"/><input type="search" aria-label="Search opponents" placeholder="Search teams by name" value={input} onChange={e=>setInput(e.target.value)}/></div>
 <State q={q}>
 {teams.length?<div className="team-deck">{teams.map(x=><button key={text(x.team_id)} className="item team-select" disabled={search!==input.trim()} onClick={()=>select(text(x.team_id))}>
 <TeamLogo id={x.team_id} source={x.source_label} name={x.name}/><span><strong>{text(x.name)}</strong><small>{fmt(x.series_count)} series</small></span><ChevronRight/></button>)}</div>
 : <p role="status">No matching teams. Try a shorter name.</p>}
 </State></div>
}
export function MatchLine({match:r,game}:{match:Row;game?:Row}){
 const home=text(r.team1_name,'Unknown team'),away=text(r.team2_name,'Unknown team')
 const leader = game ? (number(game.team1_score)!=null&&number(game.team2_score)!=null ? Math.sign(Number(game.team1_score)-Number(game.team2_score)) : 0):
 r.winner_team_id==null?0:r.winner_team_id===r.team1_id?1:r.winner_team_id===r.team2_id?-1:0
 function side(name:string,first:boolean){
 const win=leader===(first?1:-1)
 return <span className="match-club" data-winner={win || undefined}>
 <TeamLogo id={first?r.team1_id:r.team2_id} name={name} at={r.scheduled_start} source={r.source_label} large={!!game}/><span>{name}{win&&<Trophy aria-label={game?'Higher score':'Series winner'} />}</span></span>
 }
 const line=<>{side(home,true)}{game?<span className="clash-score"><small>{label(game.map_id)}</small><b>{fmt(game.team1_score)} <em>–</em> {fmt(game.team2_score)}</b></span>:<span className="clash-vs">VS</span>}{side(away,false)}</>
 return game?<div className="match-line scoreboard">{line}</div>:<Link className="match-line" to={'/matches/'+id(r.series_id)} aria-label={home+' vs '+away}>{line}</Link>
}
export function ReportPreview({row:r}:{row:Row}){
 const body=obj(r.content)
 const summary=text(body.executive_summary)||text(r.markdown_text).split('\n').find(l=>l.trim()&&!l.startsWith('#'))?.trim()
 const count=number(r.evidence_count)??(Array.isArray(body.evidence_references)?body.evidence_references.length:undefined)
 return <Link className="report-preview" to={'/reports/'+id(r.report_id)}>
 {r.team_id!=null?<TeamLogo id={r.team_id} name={r.team_name} at={r.created_at} source={r.source_label}/>:<FileText/>}<span><small>{label(r.report_type||r.workflow_type)||'Scouting report'}{r.map_id?' / '+label(r.map_id):''}</small>
 <strong>{text(r.title,'Untitled report')}</strong>
 {summary&&<span className="abstract">{summary}</span>}
 <small>{[r.updated_at||r.created_at?date(r.updated_at??r.created_at):'',r.current_version?'Version '+fmt(r.current_version):'',count!=null?fmt(count)+' references':''].filter(Boolean).join(' · ')}</small>
 {r.verification_status!=null&&<Status value={r.verification_status}/>}</span><ArrowUpRight/></Link>
}
export function CoverageList({services}:{services:Row}){
 const list=Object.entries(services)
 if(!list.length)return <p>No service data was returned.</p>
 const status=(v:unknown)=>text(obj(v).status??v)
 const ok=list.filter(([,v])=>status(v)==='AVAILABLE').length
 return <div className="service-list"><div className="service-band" aria-hidden="true">{list.map(([k,v])=><i key={k} data-ready={status(v)==='AVAILABLE'}/>)}</div>
 <small>{ok} of {list.length} services available</small>
 {list.map(([k,v])=><div className="item" key={k}>{k==='ai_coaching'?'AI Coaching':label(k)}<Status value={status(v)}/></div>)}</div>
}
export function FormStrip({results}:{results:Row[]}) {
 if(!results.length)return <p>No series in this sample.</p>
 return <div className="form-strip">{results.map((r,i)=><Link key={i} to={'/matches/'+id(r.series_id)} data-outcome={r.won===true?'win':r.won===false?'loss':'other'}>
 {r.won===true&&<Check/>}<b>{r.won===true?'Win':r.won===false?'Loss':'Unknown'}</b>
 <EntityName kind="team" id={r.opponent_team_id??r.opponent_id} name={r.opponent_name||r.opponent_team_name} at={r.scheduled_start}/>
 <small>{date(r.scheduled_start)}</small></Link>)}</div>
}
