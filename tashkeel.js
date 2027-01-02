// فحص التشكيل (تجريبي): Quran Muaalem FastConformer, QML 1.0. انظر LICENSE و NOTICE
(()=>{
const NOTICE='هذا المعلّم القرآني نموذج ذكاء اصطناعي قد يخطئ؛ فهو للإعانة فقط ولا يُعتمد عليه، وليس بديلاً عن معلّمٍ مُتقِنٍ مُجاز؛ لأنّ القرآن لا يُؤخذ إلا بالمشافهة.';
const WORKER=`import*as ort from'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.27.0/dist/ort.wasm.bundle.min.mjs';
ort.env.wasm.wasmPaths='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.27.0/dist/';ort.env.wasm.numThreads=1;
let M,A,V,loading,chain=Promise.resolve(),S;
async function file(u,done){let c;try{c=await caches.open('wird-mu1')}catch{}let r=c&&await c.match(u);if(!r){r=await fetch(u);if(!r.ok)throw Error(r.status+' '+u);if(c)try{await c.put(u,r.clone())}catch{}}const b=new Uint8Array(await r.arrayBuffer());done?.(b.length);return b}
async function load(base){let n=0;const parts=[];for(let i=0;i<5;i++)parts.push(await file(base+'mu.'+i,l=>{n+=l;postMessage({mb:Math.round(n/1e6)})}));const all=new Uint8Array(n);let o=0;for(const p of parts){all.set(p,o);o+=p.length}
M=await ort.InferenceSession.create(await file(base+'fc_mel.onnx'));A=await ort.InferenceSession.create(all);V=await(await fetch(base+'vocab.json')).json()}
const T=(t,d,s)=>new ort.Tensor(t,d,s);
function reset(){S={a:new Float32Array(320),f:0,mel:Array.from({length:80},()=>Array(5).fill(0)),prev:0,c:T('float32',new Float32Array(17*78*512),[17,1,78,512]),t:T('float32',new Float32Array(17*512*8),[17,1,512,8]),l:T('int32',new Int32Array(1),[1])}}
async function feed(x,last){const j=new Float32Array(S.a.length+x.length+(last?16000:0));j.set(S.a);j.set(x,S.a.length);S.a=j;
while(S.a.length>=8680){const m=(await M.run({audio:T('float32',S.a.slice(0,8680),[1,8680])})).mel.data;for(let b=0;b<80;b++)for(let k=2;k<52;k++)S.mel[b].push(m[b*55+k]);S.a=S.a.slice(8000)}
let out='';while(S.mel[0].length>=57){const d=new Float32Array(80*57);for(let b=0;b<80;b++)d.set(S.mel[b].slice(0,57),b*57);
const r=await A.run({mel:T('float32',d,[1,80,57]),cache_ch:S.c,cache_t:S.t,cache_len:S.l});S.c=r.cache_ch_out;S.t=r.cache_t_out;S.l=r.cache_len_out;
const y=r.logits.data;for(let i=0;i<13;i++){let k=0;for(let v=1;v<44;v++)if(y[i*44+v]>y[i*44+k])k=v;if(k&&k!==S.prev)out+=V[k];S.prev=k}for(const row of S.mel)row.splice(0,52)}
return out}
onmessage=({data:d})=>chain=chain.then(async()=>{try{if(d.load){await(loading||=load(d.load));reset();postMessage({ready:d.id})}else{postMessage({text:await feed(d.audio,d.last),id:d.id,last:d.last})}}catch(e){loading=null;postMessage({err:String(e)})}});`;
const base=native?'https://youssef-rar.github.io/wird/':new URL('./',location.href).href;
const norm2=s=>s.replace(/[^ء-ْ]/g,'').replace(/([اۥۦ])\1+/g,'$1').replace(/ـ/g,'');
const clean=s=>s.replace(/[ڇۜٲ۪ـؙ]/g,'').replace(/([اۥۦں۾])\1+/g,'$1');
const H='َُِ';
let wk,id=0,ref,R='',own=[],end=[],els=[],dec='',ri=0,di=0,node,stream,ac,ready=false;
const box=document.createElement('label');box.id='tk';box.innerHTML='<input type="checkbox"> فحص التشكيل (تجريبي)';$('dock').prepend(box);
const note=document.createElement('div');note.id='tkn';note.textContent=NOTICE;note.hidden=true;$('dock').prepend(note);
const chk=box.firstChild;
async function prepare(){ref||=await(await fetch('ref.json')).json();R='';own=[];end=[];els=[];dec='';ri=di=0;
for(const y of ayahs){const sp=[...new Set(words.filter(w=>w.a===y.numberInSurah).map(w=>w.el))],rw=ref[surah.number][y.numberInSurah-1].split(' ');
rw.forEach((w,i)=>{const el=sp[Math.floor(i*sp.length/rw.length)];if(els[els.length-1]!==el)els.push(el);const c=clean(w);R+=c;for(let k=0;k<c.length;k++)own.push(els.length-1);end[els.length-1]=R.length})}}
// align what was heard since the last judged word against the reference that follows it
// skip an opening isti'adha or basmala that is not part of the chosen ayat
function opening(final){if(ri||(surah.number===1&&ayahs[0].numberInSurah===1))return true;if(!final&&dec.length-di<45)return false;
for(const p of ['ءَعُۥذُ بِللَاهِ مِنَ ششَيطَانِ ررَجِۦم',ref[1][0]].map(x=>clean(x).replace(/ /g,''))){const h=dec.slice(di,di+p.length+6);let row=Array.from({length:h.length+1},(_,i)=>i);
for(let j=1;j<=p.length;j++){let d=row[0];row[0]=j;for(let i=1;i<=h.length;i++){const t=row[i];row[i]=Math.min(d+(h[i-1]!==p[j-1]),row[i-1]+1,t+1);d=t}}
const best=Math.min(...row);if(best<=p.length*.2)di+=row.lastIndexOf(best)}return true}
function judge(final){if(!opening(final))return;const h=dec.slice(di),r=R.slice(ri,ri+Math.ceil(h.length*1.4)+20),n=h.length,m=r.length;if(!n||!m)return;
const D=[];for(let i=0;i<=n;i++){D.push(new Int32Array(m+1));D[i][0]=i;for(let j=1;j<=m;j++)D[i][j]=i?Math.min(D[i-1][j-1]+(h[i-1]!==r[j-1]),D[i-1][j]+1,D[i][j-1]+1):j}
let J=0;for(let j=1;j<=m;j++)if(D[n][j]<D[n][J])J=j;
const ops=[],at=[];for(let i=n,j=J;i||j;){if(i&&j&&D[i][j]===D[i-1][j-1]+(h[i-1]!==r[j-1])){if(h[i-1]!==r[j-1])ops.push({t:'s',j:j-1,a:h[i-1],b:r[j-1]});at[j-1]=i;i--;j--}else if(j&&D[i][j]===D[i][j-1]+1){ops.push({t:'d',j:j-1,b:r[j-1]});at[j-1]=i;j--}else{ops.push({t:'i',j,a:h[i-1]});i--}}
let w=own[ri];while(w<els.length){const e=end[w]-ri,s=(w?end[w-1]:0)-ri;if(e>J||(!final&&e>J-8))break;
const mine=ops.filter(o=>o.t==='i'?o.j>s&&o.j<e:o.j>=s&&o.j<e);
// stopping drops a word's last vowel, and joining drops its opening hamza
const bad=mine.filter(o=>!(o.t==='d'&&o.j===e-1&&H.includes(o.b))&&!(o.j<s+2&&r[s]==='ء'&&o.t==='d'));
const miss=bad.filter(o=>o.t==='d').length>=(e-s)*.6,vow=bad.some(o=>H.includes(o.a||'-')||H.includes(o.b||'-')),let_=bad.filter(o=>!H.includes(o.a||'-')&&!H.includes(o.b||'-')).length;
const el=els[w],why=miss?'كلمة ناقصة':vow?'تشكيل':let_?'حرف':'';el.className=why?'w no':'w ok';
if(why){el.title=why;$('msg').textContent=`${why}: ${el.textContent}`;const l=get('log')||[];l.unshift({w:el.textContent,at:`${N[surah.number-1]} (${why})`});set('log',l.slice(0,200))}
ri=end[w];di+=at[e-1]||0;el.scrollIntoView({block:'nearest'});
if(w+1<els.length)return judge(final);w++}
if(w>=els.length){halt();$('msg').textContent=`خلصت. كلمات فيها ملاحظة: ${els.filter(e=>e.classList.contains('no')).length}`}}
function worker(){if(wk)return;wk=new Worker(URL.createObjectURL(new Blob([WORKER],{type:'text/javascript'})),{type:'module'});
const box_=t=>{$('msg').textContent=t;$('msg').className='box'};
wk.onmessage=({data:d})=>{if(d.mb){if(!ready)box_(`بيجهّز فحص التشكيل: ${ar(d.mb)} ميجا (أول مرة بس، حوالي ${ar(117)} ميجا)`)}
else if(d.ready){ready=true;if(d.ready===id&&on){$('msg').className='';$('msg').textContent='اتفضل اقرأ'}}
else if(d.err){console.error(d.err);halt();ready=false;box_('فحص التشكيل ما اشتغلش. اتأكد من النت وجرب تاني.')}
else if(d.id===id){dec+=clean(d.text);if(els.length)judge(d.last)}}}
function release(){node?.disconnect();stream?.getTracks().forEach(t=>t.stop());ac?.close();node=stream=ac=null}
function halt(){if(!on)return;on=false;if(node)wk.postMessage({audio:new Float32Array(0),last:true,id});release();$('mic').firstChild.data='سمّع'}
async function begin(){if(!words.length)return;audio?.pause();render();on=true;ready=false;$('mic').firstChild.data='وقف';$('msg').textContent='لحظة…';const me=++id;
try{await prepare();const m=await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:false,noiseSuppression:false}});if(me!==id||!on){m.getTracks().forEach(t=>t.stop());return}
stream=m;ac=new AudioContext({sampleRate:16000});ac.resume();worker();wk.postMessage({load:base,id});node=ac.createScriptProcessor(4096,1,1);
node.onaudioprocess=e=>{if(!on||!ready||me!==id)return;const x=new Float32Array(e.inputBuffer.getChannelData(0));wk.postMessage({audio:x,id},[x.buffer])};ac.createMediaStreamSource(m).connect(node);node.connect(ac.destination)}
catch(e){console.error(e);halt();$('msg').textContent=`الميكروفون ما فتحش (${e.name})`}}
const start0=start,stop0=stop,render0=render;
start=()=>chk.checked?begin():start0();stop=()=>chk.checked?halt():stop0();
render=()=>{id++;els=[];release();$('msg').className='';render0()};
chk.onchange=()=>{const v=chk.checked;chk.checked=!v;stop();chk.checked=v;note.hidden=!v;render()};
window.onBackground=()=>stop();
})();
