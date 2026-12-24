import {registry,type Asset} from './registry'
import marks from './marks.json'

// Public source records stay separate from restricted GRID identifier bindings.
const files=import.meta.glob('./*.local.json',{eager:true,import:'default'})
const ids=(files['./bindings.local.json']??{}) as Record<string,string>
const local=(files['./approved.local.json']??[]) as Asset[]
const markList=marks as Asset[]
const catalog=markList.flatMap(mark=>ids[mark.entityName]?[{...mark,id:ids[mark.entityName]} as Asset]:[])
export const assets=[...catalog,...local]
export const resolveAsset=registry(assets,new Set(markList.map(m=>m.url)))
