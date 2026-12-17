(() => {
'use strict';
const names={sea:'海的记忆',ant:'黑与白',goodall:'致敬',city:'城市',machine:'摩登之摩登时代'};
const ids=Object.keys(names), $=s=>document.getElementById(s), main=document.querySelector('main');
const art=$('art'),film=$('film'),cast=$('cast'),frame=$('frame'),slider=$('time');
const glyph={
 prev:'M15 5l-7 7 7 7',next:'M9 5l7 7-7 7',
 primary:'M2 5h20v14H2zM2 15l6-5 5 4 3-2 6 4M16 9h.3',
 scale:'M17 10a7 7 0 1 0-14 0 7 7 0 0 0 14 0ZM15 15l6 6M7 10h6m-3-3v6',
 collection:'M12 2l9 5v10l-9 5-9-5V7zM3 7l9 5 9-5M12 12v10',
 play:'M6 3.5l14 8.5-14 8.5Z',pause:'M8 5v14m8-14v14',
 replay:'M4 10a8 8 0 1 1 .6 6M4 4v6h6',
 full:'M3 9V4h5m8 0h5v5m0 6v5h-5M8 20H3v-5',
 restore:'M8 4v5H3m18 0h-5V4M3 15h5v5m8 0v-5h5',
 less:'M5 12h14',more:'M5 12h14M12 5v14',
 flip:'M3 8C6 3 18 3 21 8m0 0V4m0 4h-4M21 16C18 21 6 21 3 16m0 0v4m0-4h4M12 9v6',reset:'M12 2v5m0 10v5M2 12h5m10 0h5M20 12a8 8 0 1 0-16 0 8 8 0 0 0 16 0Z'
};
function icon(id,type=id,label){
 const b=$(id);
 if(label)b.setAttribute('aria-label',label);
 b.title=b.getAttribute('aria-label');
 b.innerHTML='<svg viewBox="0 0 24 24" stroke="currentColor" fill="'+(type==='play'?'currentColor':'none')+'" stroke-width="'+(type==='pause'?2.8:1.45)+'" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+glyph[type]+'"/></svg>';
}
for(const id of Object.keys(glyph))if($(id))icon(id);
let key,mode,step=0,reverse=false,version=0,movie='',timer,ready=false;
const title=document.querySelector('h1');
const visited=new Set();
const note=t=>{$('message').textContent=t;$('message').hidden=!t;};
function work(delta){location.hash=ids[(ids.indexOf(key)+delta+ids.length)%ids.length]}
for(const id of ids){
 const a=document.createElement('a');a.href='#'+id;a.setAttribute('aria-label',names[id]);a.title=names[id];
 a.onclick=e=>{if(key===id&&!e.metaKey&&!e.ctrlKey&&!e.shiftKey&&!e.altKey){e.preventDefault();view('primary')}};
 $('works').append(a);
}
function enter(){
 key=ids.includes(location.hash.slice(1))?location.hash.slice(1):ids[0];
 title.textContent=names[key];document.title=names[key]+' · CG-Is-Art 体素世界';
 for(const a of $('works').children)a.setAttribute('aria-current',String(a.hash==='#'+key));
 reverse=false;view('primary');
}
function still(tag){return key+'/'+tag+'.'+edition.ext}
function image(path,alt){
 const v=version;art.alt=alt;art.hidden=false;art.src=path;
 art.decode().then(()=>{if(v===version)ready=true;}).catch(()=>{if(v===version&&art.naturalWidth===0)note('图像未能打开')});
}
function controls(){
 let primary=mode==='primary', group=mode==='collection', single=mode==='single', zoom=mode==='scale';
 for(const id of ['primary','scale','collection'])$(id).setAttribute('aria-pressed',String(mode===id||(id==='collection'&&single)));
 $('play').hidden=!movie;slider.hidden=!movie||!film.hasAttribute('src');
 $('less').hidden=$('more').hidden=$('steps').hidden=!(zoom||single);
 $('reset').hidden=!single;$('flip').hidden=!(zoom&&key==='machine');
 frame.dataset.touch=zoom?'zoom':movie&&!group?'play':primary?'zoom':'';
 if(zoom||single){
  const n=zoom?plates[key].length:edition.works[key].group.length;
  icon('less',zoom?'less':'prev',zoom?'退后':'上一个模型');
  icon('more',zoom?'more':'next',zoom?'靠近':'下一个模型');
  $('less').disabled=zoom&&step===0;$('more').disabled=zoom&&step===n-1;
  if($('steps').childElementCount!==n||$('steps').dataset.kind!==mode){
   $('steps').dataset.kind=mode;$('steps').setAttribute('aria-label',zoom?'距离':'基本元素');
   $('steps').replaceChildren();
   for(let i=0;i<n;i++){
    const b=document.createElement('button');
    b.setAttribute('aria-label',(zoom?'取景 ':'模型 ')+(i+1));b.title=b.getAttribute('aria-label');
    b.onclick=()=>view(mode,i);$('steps').append(b);
   }
  }
  for(const [i,b] of [...$('steps').children].entries())b.setAttribute('aria-current',String(i===step));
  const nav=$('steps');nav.scrollLeft=(step+.5)*nav.scrollWidth/n-nav.clientWidth/2;
  if(zoom)icon('flip','flip',reverse?'翻回正面':'翻到另一面');
 }
 if(movie)icon('play','play',group?'观看展台旋转':'播放');
}
function view(next,i=0){
 const v=++version;
 ready=false;note('');film.pause();film.hidden=art.hidden=cast.hidden=$('models').hidden=$('aim').hidden=true;
 if(film.hasAttribute('src')){film.removeAttribute('src');film.load()}
 if(next!=='single'&&mode==='single')disposeSpecimen();
 mode=next;step=i;frame.classList.toggle('square',mode==='scale'||mode==='single');
 const data=edition.works[key], type={primary:'main',collection:'elements'}[mode];
 movie=data.movies.includes(type)?'https://media.gao-duan.com/voxel-art/'+key+'/'+type+'.mp4':'';
 controls();
 if(mode==='primary'){
  image(still(key==='ant'?'detail':'wide'),names[key]);
 }else if(mode==='scale'){
  const id=key+(reverse?'-back':'');const seq=plates[id];
  image('scale/'+id+'-'+step+'.jpg',names[key]+' · '+(step+1));
  const [width,u,v1]=seq[step];
  if(step<seq.length-1 && !(key==='ant'&&step===4)){
   Object.assign($('aim').style,{width:100*seq[step+1][0]/width+'%',left:u*100+'%',top:v1*100+'%'});
   $('aim').hidden=false;
  }
  if(step===seq.length-1)frame.dataset.touch='';
 }else if(mode==='collection'){
  image(still('group'),names[key]+' · 基本元素');
  const models=$('models');models.replaceChildren();models.hidden=false;
  models.style.setProperty('--hit',(data.group.length===6?20:data.group.length===15?13:14)+'%');
  data.group.forEach(([x,y],j)=>{
   const b=document.createElement('button');b.style.left=x*100+'%';b.style.top=y*100+'%';
   b.setAttribute('aria-label','旋转查看模型 '+(j+1));b.onclick=()=>view('single',j);
   models.append(b);
  });
 }else{
  cast.hidden=false;cast.setAttribute('aria-label',names[key]+' · 拖动旋转，滚动缩放');
  viewSpecimen(cast,key,i).then(meta=>{if(v===version&&meta)ready=true}).catch(()=>{
   if(v===version){view('collection');note('此设备未能打开三维模型，已返回展台')}
  });
 }
}
function change(d){
 if(mode==='scale'){
  const n=plates[key].length;
  if(step+d>=0&&step+d<n)view('scale',step+d);
 }else if(mode==='single'){
  const n=edition.works[key].group.length;view('single',(step+d+n)%n);
 }else work(d);
}
async function play(){
 if(!movie)return;
 if(!film.paused){film.pause();return}
 const v=version;
 if(!film.hasAttribute('src')){
  film.poster=art.src;film.hidden=false;film.src=movie;film.setAttribute('aria-label',names[key]);slider.value=0;slider.style.setProperty('--progress','0%');
 }
 try{await film.play()}catch(e){if(version===v&&e.name!=='AbortError'){film.hidden=true;art.hidden=false;note('影片暂时无法播放')}}
}
function arrived(){return key==='ant'&&!visited.has(key)}
function zoom(){
 if(mode==='scale')view('primary');else {reverse=false;view('scale',arrived()?5:0)}
}
film.onplaying=()=>{
 if(!film.hasAttribute('src'))return;
 note('');art.hidden=true;film.hidden=false;slider.hidden=false;$('models').hidden=true;
 frame.dataset.touch='play';icon('play','pause','暂停');
};
film.onpause=()=>{if(movie&&film.hasAttribute('src'))icon('play','play','继续播放')};
film.onended=()=>{
 if(!movie)return;
 if(mode==='collection'){view('collection');return}
 icon('play','replay','重看');visited.add(key);
};
film.ontimeupdate=()=>{
 if(!isFinite(film.duration))return;
 slider.value=Math.round(film.currentTime/film.duration*1000);slider.style.setProperty('--progress',slider.value/10+'%');
 if(mode==='primary'&&film.currentTime>20)visited.add(key);
};
slider.oninput=()=>{if(isFinite(film.duration))film.currentTime=film.duration*slider.value/1000;};
$('primary').onclick=()=>view('primary');$('scale').onclick=zoom;
$('collection').onclick=()=>view(mode==='collection'?'primary':'collection');
$('more').onclick=()=>change(1);$('less').onclick=()=>change(-1);
$('flip').onclick=()=>{reverse=!reverse;view('scale',step)};
$('reset').onclick=()=>resetSpecimen();
$('play').onclick=play;
$('prev').onclick=()=>work(-1);$('next').onclick=()=>work(1);
film.onclick=play;
let down=null,swiped=false;
art.onpointerdown=e=>{down=[e.clientX,e.clientY];swiped=false};
art.onpointerup=e=>{
 if(!down)return;
 const dx=e.clientX-down[0],dy=e.clientY-down[1];down=null;
 if(Math.abs(dx)>42&&Math.abs(dx)>Math.abs(dy)*1.6){swiped=true;change(dx>0?-1:1)}
};
art.onclick=()=>{
 if(swiped||!ready)return;
 if(mode==='primary'){if(movie)play();else zoom()}
 else if(mode==='scale')change(1);
 else if(mode==='collection'&&movie)play();
};
function wake(){main.classList.add('awake');clearTimeout(timer);timer=setTimeout(()=>main.classList.remove('awake'),2200)}
function fullstate(){const active=document.fullscreenElement||main.classList.contains('expanded');icon('full',active?'restore':'full',active?'退出全屏':'全屏');wake()}
$('full').onclick=async()=>{
 if(document.fullscreenElement){await document.exitFullscreen();return}
 if(main.classList.contains('expanded'))main.classList.remove('expanded');
 else {try{await main.requestFullscreen()}catch{main.classList.add('expanded')}}
 fullstate();
};
document.addEventListener('fullscreenchange',fullstate);
main.addEventListener('pointermove',wake);main.addEventListener('pointerdown',wake);
document.addEventListener('keydown',e=>{
 if(e.ctrlKey||e.metaKey||e.altKey||e.target===slider&&e.key!=='Escape')return;
 if(e.key==='Escape'){
   if(main.classList.contains('expanded')){main.classList.remove('expanded');fullstate()}
   else if(mode!=='primary')view(mode==='single'?'collection':'primary');
   else if(!film.hidden)view('primary');
 }else if(e.key==='ArrowRight'||e.key==='ArrowLeft'){e.preventDefault();change(e.key==='ArrowRight'?1:-1)}
 else if(e.key===' '&&!e.target.closest('a,button')&&movie){e.preventDefault();play()}
 else if((e.key==='+'||e.key==='=')&&mode!=='single'){if(mode==='scale')change(1);else zoom()}
 else if(e.key==='-'&&mode==='scale')change(-1);
});
document.addEventListener('visibilitychange',()=>{if(document.hidden)film.pause()});
window.addEventListener('hashchange',enter);
enter();
})();
