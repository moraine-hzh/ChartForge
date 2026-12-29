import {$,toast} from './icons.js?v=10'

// No model URLs, credentials, cookies or remote requests. The model runs in
// the visitor's own client. Only a validated arrangement reaches the mapper.
let mode='engine',onchange=()=>{}
export function onModelChange(fn){onchange=fn}
export function selected(){return mode}
export function modelName(){return mode==='ai'?'自己的 AI':'内置模型'}
$('ai').dataset.info=$('modelInfo').textContent
function choose(next){
 mode=next
 $('modelLabel').textContent=next==='ai'?'我的 AI 客户端':'内置模型'
 $('modelInfo').textContent=next==='ai'?'制作时复制摘要，粘贴编排结果' :$('ai').dataset.info
 $('local').hidden=next==='engine'
 $('aiPrefs').hidden=next==='engine'
 $('practiceHelp').hidden=next!=='engine'
 $('switch').hidden=next!=='engine'
 $('ai').classList.add('connected')
 $('model').close();onchange()
}
$('pluginChoice').onclick=()=>{$('model').close();$('mcp').showModal()}
$('manualChoice').onclick=()=>choose('ai')
$('noKey').onclick=()=>choose('engine')
$('local').onclick=()=>mode==='engine'?$('model').showModal():choose('engine')

function parsePlan(text,size){
 const clean=text.split('</think>').pop().trim()
 const p=JSON.parse(clean.slice(clean.indexOf('{'),clean.lastIndexOf('}')+1))
 if(!Array.isArray(p.sections)||p.sections.length!==size)throw Error()
 const seen=new Set()
 return p.sections.map(section=>{
  const {id,focus,density,pattern}=section
  if(!Number.isInteger(id)||id<0||id>=size||seen.has(id)||!['rhythm','melody','sustain','balanced'].includes(focus)||
    !Number.isFinite(density)||density<.75||density>1.25||!/^[01]{8}$/.test(String(pattern)))throw Error()
  seen.add(id)
  return {id,focus,density,pattern:String(pattern)}
 })
}
const sensitive=/(?:\bsk-[\w-]{12,}|\bBearer\s+|__Secure-|\beyJ[\w-]{16,}\.|\b(?:password|api[_ -]?key|cookie|secret)\s*[:=])/i
for(const el of [$('wish'),$('answer')]){
 el.addEventListener('paste',e=>{
  if(sensitive.test(e.clipboardData?.getData('text')||'')){
   e.preventDefault()
   if(el===$('answer'))$('planError').textContent='请只粘贴模型的编排 JSON，不要输入任何凭据。'
   else el.setCustomValidity('请只输入编排偏好，切勿提供密钥。')
   el.reportValidity()
  }
 })
 el.addEventListener('input',()=>el.setCustomValidity(sensitive.test(el.value)?'切勿提供密钥或登录信息。':''))
}
$('copyPlan').onclick=async()=>{
 try{await navigator.clipboard.writeText($('prompt').value);$('copyPlan').textContent='已复制，粘贴给你的 AI'}
 catch{$('prompt').select();$('copyPlan').textContent='请复制上方选中的文字'}
}
export async function compose(summary,recipe,wish,signal){
 if(signal.aborted)throw Error('已取消')
 if(sensitive.test(wish))throw Error('请从编排偏好中移除敏感信息。')
 const dialog=$('plan')
 $('copyPlan').textContent='复制给 AI'
 $('answer').value='';$('answer').setCustomValidity('');$('planError').textContent=''
 $('prompt').value='请按以下音频摘要编排一张适合双指的七轨节奏谱。依据每段节奏和延音特征选择编排重心，保持左右交互，避免连续双押。只返回一个 JSON 对象。示例 {"sections":[{"id":0,"focus":"melody","density":1.05,"pattern":"10101010"}]}。所有段落都需返回，每个 id 恰好一次。focus 从 rhythm、melody、sustain、balanced 中任选其一，density 为 0.75 至 1.25，pattern 为八位 0/1 字符串，代表 4/4 拍八分音符的重音倾向。\n'+JSON.stringify({difficulty:recipe.difficulty,tier:recipe.tier,preferences:wish,...summary})
 return new Promise((ok,fail)=>{
  let result=null
  const cancel=()=>dialog.close()
  dialog.onclose=()=>{
   signal.removeEventListener('abort',cancel)
   dialog.onclose=null;$('applyPlan').onclick=null
   $('prompt').value='';$('answer').value=''
   if(result)ok({sections:result})
   else fail(Error('已取消编排，可改用内置模型。'))
  }
  $('applyPlan').onclick=()=>{
   try{
    if(sensitive.test($('answer').value))throw Error()
    result=parsePlan($('answer').value,summary.sections.length);dialog.close()
   }catch{$('planError').textContent='请粘贴完整 JSON，需要 '+summary.sections.length+' 段，包含正确的 id、focus、density 和 8 位 pattern。'}
  }
  signal.addEventListener('abort',cancel,{once:true})
  dialog.showModal()
 })
}
