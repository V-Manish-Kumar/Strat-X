// This module is shared with the local import and audit tools. It never fetches anything.
import {text} from '../domain.ts'
export const kinds=['team','player','agent','ability','map','minimap','weapon','tournament'] as const
export type Kind=typeof kinds[number]
type Point=[number,number]
export type Calibration={
 patch:string
 units:'cm'
 origin:Point
 topRight:Point
 bottomLeft:Point
 verificationUrl:string
}
export type Asset={
 entityType:Kind
 id:string
 entityName:string
 source:string
 url:string
 largeUrl?:string
 sourceUrl:string
 attribution:string
 license:string
 usage:'identification'|'licensed'|'unapproved'
 verification:'verified'|'pending'|'withdrawn'
 lastVerified:string
 validFrom?:string
 validUntil?:string
 accent?:string
 matte?:'dark'|'light'
 calibration?:Calibration
}
export type Reference={kind:Kind;id:unknown;name?:unknown;at?:unknown;source?:unknown;patch?:unknown}
const local=/^\/entity-media\/[a-f0-9]{64}\.(?:png|webp|jpg)$/
const validDay=(date:string)=>/^\d{4}-\d\d-\d\d$/.test(date)&& Number.isFinite(Date.parse(date)) && new Date(date).toISOString().slice(0,10)===date
const nonempty=(v:unknown)=>typeof v==='string'&&v.trim().length>0
const https=(v:string)=>{try{const u=new URL(v);return u.protocol==='https:'&&!u.username&&!u.password}catch{return false}}
export function calibrated(c?:Calibration){
 if(!c||c.units!=='cm'||!nonempty(c.patch)||!https(c.verificationUrl))return false
 const {origin:a,topRight:b,bottomLeft:d}=c
 return [a,b,d].every(p=>Array.isArray(p)&&p.length===2&&p.every(Number.isFinite))&&
 Math.abs((b[0]-a[0])*(d[1]-a[1])-(b[1]-a[1])*(d[0]-a[0]))>1
}
export function admissible(a:Asset,approvedMarks:ReadonlySet<string>=new Set()){
 if(!a||!kinds.includes(a.entityType)||a.verification!=='verified'||
 ![a.id,a.entityName,a.attribution,a.license,a.source,a.lastVerified,a.url].every(nonempty)||
 !https(a.sourceUrl)||!Number.isFinite(Date.parse(a.lastVerified))||
 !validDay(a.lastVerified.slice(0,10))||Date.parse(a.lastVerified)>Date.now()||
 (a.validFrom!==undefined&&!validDay(a.validFrom))||
 (a.validUntil!==undefined&&!validDay(a.validUntil))||
 (a.validFrom&&a.validUntil&&a.validFrom>=a.validUntil)||
 (a.accent&&!/^#[a-f0-9]{6}$/i.test(a.accent)))return false
 // The starter licence restricts matching participants to external personal information.
 if(a.entityType==='player'&&a.source==='GRID_STL_OFFICIAL')return false
 if(a.entityType==='minimap'&&!calibrated(a.calibration))return false
 if(a.usage==='identification')return a.entityType==='team'&&a.license==='PD-textlogo'&&
 a.url.startsWith('https://thumb.wikimedia.org/wikipedia/commons/thumb/')&&approvedMarks.has(a.url)&& !a.largeUrl
 return a.usage==='licensed'&&local.test(a.url)&&(!a.largeUrl||local.test(a.largeUrl))
}
const key=(s:string,k:Kind,id:string)=>JSON.stringify([s,k,id])
export function registry(assets:Asset[],approvedMarks?:ReadonlySet<string>){
 const index=new Map<string,Asset[]>()
 for(const a of assets){
 if(!admissible(a,approvedMarks))continue
 const k=key(a.source,a.entityType,a.id)
 index.set(k,[...(index.get(k)??[]),a])
 }
 return function resolve({kind,id,name,source,at,patch}:Reference){
 const candidates=index.get(key(text(source)||'GRID_STL_OFFICIAL',kind,text(id)))
 if(!candidates?.length)return
 // Missing dates on current directory records refer to today's identity. A supplied
 // malformed date is never silently replaced by today's date.
 const day=at==null?new Date().toISOString().slice(0,10):text(at).slice(0,10)
 if(!validDay(day))return
 const matches=candidates.filter(a=>
 (!a.validFrom||day>=a.validFrom)&&(!a.validUntil||day<a.validUntil)&&
 (kind!=='minimap'||a.calibration?.patch===text(patch))&&
 (!['team','player','tournament'].includes(kind)||!text(name)||text(name)===text(id)||
 text(name).trim().toLowerCase()===a.entityName.trim().toLowerCase()))
 // An approved local copy takes precedence over a remote mark. Conflicts fail closed.
 const copies=matches.filter(a=>local.test(a.url))
 const available=copies.length?copies:matches
 return available.length===1?available[0]:undefined
 }
}
export function gridMatrix(c:Calibration,project:{x:(v:number)=>number;y:(v:number)=>number}){
 if(!calibrated(c))return
 const p=([x,y]:Point)=>[project.x(x),project.y(y)]
 const [a,b,d]=[p(c.origin),p(c.topRight),p(c.bottomLeft)]
 return [b[0]-a[0],b[1]-a[1],d[0]-a[0],d[1]-a[1],...a]
}
export function initials(name:unknown){
 const words=text(name).trim().split(/[\s_./-]+/).filter(Boolean)
 return (words.length>1?words.slice(0,3).map(w=>Array.from(w)[0]).join(''):Array.from(words[0]||'?').slice(0,2).join('')).toUpperCase()
}
