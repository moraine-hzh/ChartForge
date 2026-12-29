export const $=id=>document.getElementById(id)
const paths={
 metronome:'M3 21 9 3h5l2 6m2 5 2 7H3Zm6-4L20 5m-5 2 3 3M5 17h13',
 score:'M14 3H6Q4 3 4 5V19Q4 21 6 21H18Q20 21 20 19V9ZM14 3V9H20M13 16A2 2 0 1 1 11 14H13V11L16 10',
 help:'M22 12A10 10 0 1 1 2 12A10 10 0 1 1 22 12M9 9a3 3 0 1 1 4 2.8Q12 12 12 14m0 3h.01',
 keys:'M4 5h16q2 0 2 2v10q0 2-2 2H4q-2 0-2-2V7q0-2 2-2M6 9h.01M10 9h.01M14 9h.01M18 9h.01M6 12h.01M10 12h.01M14 12h.01M18 12h.01M9 15h6',
 create:'M3 9v6m4-9v12m5-15v18m5-13v8m4-6v4',
 book:'M12 6Q6 3 2 5v14q5-2 10 1 5-3 10-1V5q-4-2-10 1v14',
 plug:'M8 9l7 7m-4 3-2 2-6-6 2-2m3-4L5 12l7 7 3-3m1-2 4-4-6-6-4 4m6-2 3-3m0 6 3-3',
 music:'M9 17a3 3 0 1 1-3-3h3V5l11-2v12a3 3 0 1 1-3-3h3M9 9l11-2',
 upload:'M12 17V3m-6 6 6-6 6 6M4 14v4q0 3 3 3h10q3 0 3-3v-4',
 cpu:'M7 5h10q2 0 2 2v10q0 2-2 2H7q-2 0-2-2V7q0-2 2-2M9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3M12 8q0 4 4 4-4 0-4 4 0-4-4-4 4 0 4-4',
 next:'m9 6 6 6-6 6',
 tune:'M3 6h8m4 0h6M3 12h3m4 0h11M3 18h9m4 0h5M11 4v4m-5 2v4m10 2v4',
 spark:'M10 4q1 8 9 9-8 1-9 9-1-8-9-9 8-1 9-9m9-3v6m-3-3h6m-2 13v4m-2-2h4',
 down:'M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4',
 wave:'M3 10v4m4-8v12m5-15v18m5-14v10m4-7v4',
 full:'M8 4H4v4m12-4h4v4M4 16v4h4m8 0h4v-4',
 play:'M8 4.5v15l12-7.5z',pause:'M7 5h3v14H7Zm7 0h3v14h-3Z',
 replay:'M3 10a9 9 0 1 1 1 7M3 4v6h6',
 bell:'M5 10q0-7 7-7 7 0 7 7v4l2 4H3l2-4zm5 11q2 2 4 0',
 settings:'M9 5 10 2h4l1 3 3 1 2 1 2 4-2 2v2l1 2-3 3-3-1-1 3h-4l-1-3-3 1-3-3 1-3v-2l-2-2 2-4 2 0Z M15.5 12a3.5 3.5 0 1 1-7 0 3.5 3.5 0 1 1 7 0',
 close:'M6 6l12 12M6 18 18 6', lock:'M5 11h14v10H5zM8 11V7a4 4 0 0 1 8 0v4m-4 4v2'
}
export const icons=()=>document.querySelectorAll('i[data-i]').forEach(el=>{
 const key=el.dataset.i
 el.innerHTML='<svg viewBox="0 0 24 24" aria-hidden="true" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.85" fill="'+(['play','pause'].includes(key)?'currentColor':'none')+'"><path d="'+paths[key]+'"/></svg>'
})
let timer
export function toast(msg){$('toast').hidden=false;$('toast').textContent=msg;clearTimeout(timer);timer=setTimeout(()=>$('toast').hidden=true,4800)}
export function time(s){return Math.floor(s/60)+':'+String(Math.floor(s%60)).padStart(2,'0')}
