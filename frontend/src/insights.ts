import { number, strings, text, type Row } from './domain.ts'
import { probability } from './visuals.ts'

export function leadSeries(rounds:Row[],match:Row){
 let a=0,b=0
 const first=text(match.team1_id),second=text(match.team2_id)
 return rounds.map((row,index)=>{
 const winner=text(row.winner_team_id)
 if(winner&&first!==second){
 if(winner===first)a++
 else if(winner===second)b++
 }
 return {round:row.round_number??index+1,key:text(row.round_id),a,b,unknown:index+1-a-b,difference:a-b}
 })
}
export function rateRange(value:unknown,interval:unknown){
 const score=probability(value)
 if(score==null||!Array.isArray(interval)||interval.length!==2)return
 const low=probability(interval[0]),high=probability(interval[1])
 if(low==null||high==null||low>score||score>high)return
 return {low,score,high}
}
export function performancePoints(games:Row[]){
 return games.flatMap((game,index)=>{
 const kills=number(game.kills),deaths=number(game.deaths)
 if(kills==null||deaths==null||kills<0||deaths<0)return []
 return [{index,kills,deaths,game}]
 })
}
// Plan order is not evidence of a dependency. Draw only explicitly linked tasks.
export function taskLinks(tasks:Row[]){
 const ids=new Map(tasks.map((t,i)=>[text(t.task_id),i]))
 return tasks.flatMap((task,to)=>[...new Set(strings(task.dependencies))].flatMap(key=>{
 const from=ids.get(key)
 return !key||from==null||from===to?[]:[{from,to}]
 }))
}
