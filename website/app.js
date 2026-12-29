import {$,icons,toast,time} from './icons.js?v=10'
import {mount,prepare,pause} from './player.js?v=10'
import {readScore} from './score.js?v=10'
import {selected,compose,onModelChange,modelName} from './model.js?v=10'

icons()
let difficulty='SPECIAL',tier='mid',file=null,decoded=null,project=null,summary=null,settings={bpm:'',wish:''}
let run=null,nextAction=null,download=null,revision=0
const message=(s='',err=false)=>{$('feedback').hidden=!s;$('feedback').textContent=s;$('feedback').classList.toggle('bad',err)}
const bigger=()=>['EXPERT','SPECIAL'].includes(difficulty)
function guide(){
 const hint=settings.bpm?settings.bpm+' BPM':selected()==='ai'?'生成时需复制节奏摘要给你的 AI':''
 $('hint').textContent=hint
 $('hint').hidden=!hint||!!run||!$('feedback').hidden
 if(!run&&!download)$('make').lastElementChild.textContent='生成谱面'
 $('importScore').disabled=!!run
}
for(const b of document.querySelectorAll('.suggest button'))b.onclick=()=>{
 const w=$('wish')
 if(!w.value.includes(b.textContent))w.value=(w.value+(w.value?'，':'')+b.textContent).slice(0,240)
 w.focus()
}
function state(){
 $('tiers').hidden=!bigger()
 for(const el of $('levels').children)el.ariaPressed=String(el.dataset.diff===difficulty)
 for(const el of $('tiers').children)el.ariaPressed=String(el.dataset.tier===tier)
}
function invalidate(){
 download=null;$('download').hidden=true;$('make').parentNode.classList.remove('result');message();guide()
}
for(const [i,name] of ['EASY','NORMAL','HARD','EXPERT','SPECIAL'].entries()){
 const el=document.createElement('button')
 el.dataset.diff=name;el.innerHTML='<span class="bars">'+Array.from({length:5},(_,n)=>n<=i?'<em class="on"></em>':'<em></em>').join('')+'</span>'+name
 el.onclick=()=>{if(difficulty!==name){difficulty=name;invalidate();state()}}
 $('levels').append(el)
}
for(const el of $('tiers').children)el.onclick=()=>{if(tier!==el.dataset.tier){tier=el.dataset.tier;invalidate();state()}}
onModelChange(invalidate);state();guide()
for(const b of document.querySelectorAll('[data-open]'))b.onclick=()=>
 $(b.dataset.open).showModal()
for(const b of document.querySelectorAll('dialog .x'))b.onclick=()=>b.closest('dialog').close()
$('mcpText').textContent=JSON.stringify({mcpServers:{chartforge:{command:'D:/ChartForge/.venv/Scripts/python.exe',args:['D:/ChartForge/run_mcp.py','--music-dir','D:/Music']}}},null,2)
$('copy').onclick=async()=>{try{await navigator.clipboard.writeText($('mcpText').textContent);$('copy').textContent='已复制'}catch{$('copy').textContent='请选中上方文字复制'}}
$('advForm').onsubmit=e=>{
 e.preventDefault()
 if(settings.bpm!==$('bpm').value)closeJob()
 settings={bpm:$('bpm').value,wish:$('wish').value.trim()}
 invalidate();$('advanced').close()
}
$('advanced').onclose=()=>{$('bpm').value=settings.bpm;$('wish').value=settings.wish}
function closeJob(){
 project?.terminate();project=null;summary=null
}
function runWorker(msg,signal,transfer=[]){
 if(signal.aborted)throw new Error('已取消')
 const target=project
 return new Promise((ok,fail)=>{
  function clear(){
   signal.removeEventListener('abort',cancel)
   target.onmessage=target.onerror=null
  }
  function cancel(){clear();fail(new Error('已取消'))}
  target.onerror=()=>{clear();closeJob();fail(Error('分析线程启动失败，请用新版浏览器重试。'))}
  target.onmessage=({data})=>{
   if(data.progress){$('operation').textContent=data.progress;return}
   clear()
   if(data.error)fail(new Error(data.error))
   else ok(data.result)
  }
  signal.addEventListener('abort',cancel,{once:true})
  target.postMessage(msg,transfer)
 })
}
window.addEventListener('pagehide',()=>{run?.abort();closeJob()})
function choose(f){
 if(!f||run)return
 if(!/\.(wav|mp3|m4a|flac|ogg|aac)$/i.test(f.name)||!f.size||f.size>41943040){toast('请选择支持的音频格式，最大 40 MB。');return}
 revision++;pause();closeJob();invalidate();decoded=null;file=f
 $('credits').textContent='支持导出 Bestdori JSON'
 $('filename').textContent=f.name;$('filesize').textContent=(f.size/1048576).toFixed(2)+' MB · 点击更换'
 $('chosen').hidden=false;$('empty').hidden=true
 guide()
}
function pick(action=null){nextAction=action;$('file').click()}
$('drop').onclick=()=>pick()
$('file').oncancel=()=>{nextAction=null}
$('file').onchange=e=>{
 const after=nextAction,original=revision
 nextAction=null;choose(e.target.files[0]);e.target.value=''
 if(original!==revision&&after)after()
}
$('drop').ondragover=e=>{e.preventDefault();$('drop').classList.add('drag')}
$('drop').ondragleave=()=>$('drop').classList.remove('drag')
$('drop').ondrop=e=>{e.preventDefault();$('drop').classList.remove('drag');choose(e.dataTransfer.files[0])}
const demo=Promise.all([fetch('orbit.json?v=10').then(r=>r.json()),fetch('orbit-rush.mp3').then(r=>r.blob())])
demo.then(([d,b])=>{if(!revision)mount(d,b,'Orbit Rush',true)}).catch(()=>toast('示例加载失败，请刷新页面。'))
$('try').onclick=async()=>{try{const [d,b]=await demo;choose(new File([b],'Orbit Rush.mp3',{type:'audio/mpeg'}));mount(d,b,'Orbit Rush',true)}catch{toast('无法读取示例。')}}
$('make').onclick=async()=>{
 if(!file){pick(()=>$('make').click());return}
 if(run)return
 pause();invalidate()
 const signal=(run=new AbortController()).signal
 const start=performance.now()
 function tick(){$('elapsed').textContent=file.name.slice(0,32)+'　'+time((performance.now()-start)/1000)}
 const t=setInterval(tick,500);tick()
 $('busy').hidden=false;$('cancel').hidden=false
 $('operation').textContent='正在读取音频'
 $('make').lastElementChild.textContent='生成中…';guide()
 for(const b of document.querySelectorAll('.builder button:not(#cancel),.desk button,#practice,#seek'))b.disabled=true
 try{
  if(!decoded)decoded=await prepare(file).catch(()=>null)
  if(signal.aborted)return
  if(!decoded)throw Error('当前浏览器没能解码这段音频，请换用 MP3 或 WAV。')
  if(decoded.duration<5||decoded.duration>480){decoded=null;throw Error('请选择 5 秒至 8 分钟的音频。')}
  if(!summary){
   $('operation').textContent='在本机提取节奏'
   const rate=12000,pcm=new Float32Array(Math.floor(decoded.duration*rate))
   const left=decoded.getChannelData(0),right=decoded.getChannelData(Math.min(1,decoded.numberOfChannels-1))
   const step=decoded.sampleRate/rate
   let index=0
   for(let i=0;i<pcm.length;i++){
    let sum=0,start=index,end=Math.min(Math.ceil((i+1)*step),left.length)
    while(index<end){sum+=(left[index]+right[index])*.5;index++}
    pcm[i]=sum/Math.max(1,end-start)
   }
   project=new Worker(new URL('./worker.js?v=10',import.meta.url),{type:'module'})
   summary=await runWorker({type:'analyze',pcm,rate,bpm:Number(settings.bpm)},signal,[pcm.buffer])
  }
  const recipe={difficulty,tier:bigger()?tier:null,sections:[]}

  if(selected()==='ai'){
   $('operation').textContent='AI 正在分段编排'
   const plan=await compose(summary,recipe,settings.wish,signal)
   recipe.sections=plan.sections
  }
  $('operation').textContent='生成七轨谱面'
  const d=await runWorker({type:'generate',recipe},signal)
  const title=file.name.replace(/\.[^.]+$/,'')
  mount(d,decoded,title)
  download={data:d.bestdori,name:[title,difficulty,recipe.tier].filter(Boolean).join('-')+'.bestdori.json'}
  $('make').lastElementChild.textContent='重新生成';$('make').parentNode.classList.add('result');$('download').hidden=false
  let msg=''
  if(summary.ambiguous)msg='节拍可能存在倍频，可在制谱设置中指定 BPM。'
  if(d.meta.hands.verdict!=='PASS')msg+=' 部分手位较紧，建议先试打。'
  const green=d.notes.filter(n=>n.type==='long').length
  const paired=d.notes.filter((n,i)=>i&&n.time_ms===d.notes[i-1].time_ms&&['slide','flick'].includes(n.type)&&['slide','flick'].includes(d.notes[i-1].type)).length
  message(msg)
  const rate=(1000*d.meta.judgement_points/d.meta.duration_ms).toFixed(2)
  $('credits').textContent=[modelName(),rate+' 音/秒',green?green+' 根绿条':'',d.meta.duets?d.meta.duets+' 组双手绿条':'',paired?paired+' 组双滑':''].filter(Boolean).join(' · ')
  if(innerWidth<=900)$('player').scrollIntoView({behavior:'smooth',block:'center'})
 }catch(e){
  if(!summary)closeJob()
  message(signal.aborted?'已取消制作。':e.message,true)
 }finally{
  clearInterval(t);run=null
  for(const b of document.querySelectorAll('.builder button,.desk button,#practice,#seek'))b.disabled=false
  $('busy').hidden=$('cancel').hidden=true
  guide()
 }
}
$('cancel').onclick=()=>{run?.abort();closeJob()}
$('download').onclick=()=>{
 if(!download)return
 const url=URL.createObjectURL(new Blob([JSON.stringify(download.data)],{type:'application/json'}))
 const a=document.createElement('a');a.href=url;a.download=download.name;document.body.append(a);a.click();a.remove()
 setTimeout(()=>URL.revokeObjectURL(url),30000)
 toast('下载后，在 Bestdori 社区制谱工具中导入 JSON，并配上同一份音频。')
}

$('importScore').onclick=()=>{
 if(!file){toast('先选原音频，再选对应的谱面 JSON。');pick(()=>$('scoreFile').click());return}
 $('scoreFile').click()
}
$('scoreFile').onchange=async e=>{
 const f=e.target.files[0],rev=revision
 e.target.value=''
 if(!f||run||!file)return
 pause()
 try{
  if(f.size>4*1024*1024)throw Error('谱面文件不能超过 4 MB。')
  const audio=decoded||await prepare(file)
  const data=readScore(JSON.parse(await f.text()),audio.duration)
  if(rev!==revision||run)return
  decoded=audio
  invalidate();mount(data,audio,file.name.replace(/\.[^.]+$/,''))
  message('已导入本地谱面，可播放或试打。')
  $('credits').textContent='本地 JSON · '+data.meta.judgement_points+' 个判定点'
  guide();$('player').scrollIntoView({behavior:'smooth',block:'center'})
 }catch{message('无法导入。请配对原音频与 本工具导出的固定 BPM 谱面。',true);guide()}
}
