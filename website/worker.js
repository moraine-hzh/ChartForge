import {analyze} from './listen.js?v=10'
import {generate} from './map.js?v=10'

let track
self.onmessage=({data})=>{
 try{
  if(data.type==='analyze'){
   track=analyze(data.pcm,data.rate,data.bpm,progress=>self.postMessage({progress}))
   self.postMessage({result:track.summary})
  }else if(data.type==='generate'&&track){
   self.postMessage({result:generate(track,data.recipe)})
  }else throw Error('请重新选择音频。')
 }catch(e){self.postMessage({error:e.message})}
}
