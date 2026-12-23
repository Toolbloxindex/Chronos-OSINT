'use strict';
const $=id=>document.getElementById(id);
const token=document.querySelector('meta[name=chronos]').content;
const icons={
  globe:'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0ZM3 12h18M12 3c5 4 5 14 0 18M12 3c-5 4-5 14 0 18',
  help:'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0ZM9.4 9a2.7 2.7 0 1 1 4.2 2.3c-1.1.7-1.6 1-1.6 2.2M12 17h.01',
  lock:'M5 10h14v10H5zM8 10V7a4 4 0 0 1 8 0v3M12 14v2',
  play:'M20 12 6.5 20V4Z',
  pause:'M8 5v14M16 5v14',
  upload:'M4 14v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4M7 8.5 12 3l5 5.5M12 3v12',
  download:'M4 15v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3M7 10l5 5 5-5M12 15V3',
  add:'M5 12h14M12 5v14',close:'M6 6l12 12M6 18 18 6',stop:'M6 6h12v12H6z',
  reset:'M4 5v5h5M4.6 9a8 8 0 1 1-.2 5',
  swap:'M4 8h15l-4-4M20 16H5l4 4',
  down:'M6 9l6 6 6-6',right:'M4 12h16M14 6l6 6-6 6',left:'M20 12H4M10 6l-6 6 6 6',
  layers:'M3 8l9-5 9 5-9 5zM3 12l9 5 9-5M3 16l9 5 9-5',
  audio:'M3 10v4M7.5 6v12M12 3v18M16.5 8v8M21 10v4',
  video:'M3 6h12v12H3zM15 10l6-3v10l-6-3',
  clock:'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0ZM12 7v5l3 2',
  calendar:'M5 5h14a1 1 0 0 1 1 1v13a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1ZM8 3v4M16 3v4M4 10h16',
  bulb:'M9 17c0-3-3-3.5-3-8a6 6 0 1 1 12 0c0 4.5-3 5-3 8ZM10 21h4',
  shield:'M12 3l8 3v5c0 5-3.4 8.4-8 10-4.6-1.6-8-5-8-10V6zM8.6 12l2.4 2.4 4.6-4.8',
  info:'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0ZM12 8h.01M12 11v5',
  check:'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0ZM8 12l2.8 2.8L16 9'
};
function icon(key,el) {
  const box=el||document.createElement('i');
  box.dataset.icon=key;
  box.setAttribute('aria-hidden','true');
  const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
  const path=document.createElementNS(svg.namespaceURI,'path');
  const props={viewBox:'0 0 24 24',fill:'none',stroke:'currentColor','stroke-width':'1.8','stroke-linecap':'round','stroke-linejoin':'round'};
  for(const [k,v] of Object.entries(props))svg.setAttribute(k,v);
  path.setAttribute('d',icons[key]);svg.append(path);box.replaceChildren(svg);
  return box;
}
function make(tag,text,className) {
  const e=document.createElement(tag);
  if(text!==undefined)e.textContent=text;
  if(className)e.className=className;
  return e;
}
document.querySelectorAll('i[data-icon]').forEach(i=>icon(i.dataset.icon,i));
$('error').querySelector('button').append(icon('close'));
const text=(id,value)=>{$(id).textContent=value;};
const show=(id,on=true)=>{$(id).hidden=!on;};
const number=x=>new Intl.NumberFormat('en-US').format(x);
const size=n=>n>=1024**3?(n/1024**3).toFixed(1)+' GB':n>=1024**2?(n/1024**2).toFixed(1)+' MB':Math.ceil(n/1024)+' KB';
const north=['ei','we','tx','qc'];
const inAmerica=key=>key==='na'||north.includes(key);
const gridName={eu:'All European grids',de:'Continental Europe',gb:'Great Britain',nordic:'Nordic grid',ie:'Island of Ireland',kr:'Korea · study set',
  na:'North America · sample',ei:'Eastern Interconnection',we:'Western Interconnection',tx:'Texas · ERCOT',qc:'Québec',mx:'Mexico · Acoculco study'};
const kinds={audio:'Audio',video:'Video',both:'Audio and video'};
const six=s=>s===1?'second':'seconds';
let config, files=[],busy=false, active=null, upload=null, lastResult=null, showing=null, currentDemo=null;
let displayLocal=false, modePicked=false, cancelled=false;
const mode=()=>$('settings').elements.mode.value;
// Some pickers call a MOV with multiple sound tracks audio/quicktime.
// The decoder inspects the actual streams. Keep Video available here.
const isMovie=f=>/\.(mov|mp4|m4v|mkv|avi|webm|mts|m2ts|3gp|mpg|mpeg)$/i.test(f.name);
const summaries=new WeakMap();
const isSound=f=>summaries.get(f)?.video?false:summaries.get(f)?.audio?true:
  !isMovie(f)&&(f.type.startsWith('audio/')||/\.(wav|mp3|m4a|aac|flac|aiff?|opus|ogg|wma|amr|aifc|ac3|caf)$/i.test(f.name));
const fmtDate=(d,opts,local=false)=>new Intl.DateTimeFormat('en-GB',{...opts,...local?{}:{timeZone:'UTC'}}).format(new Date(d));
const date=d=>fmtDate(d,{day:'numeric',month:'short',year:'numeric'});
const timeOf=(d,local)=>typeof d==='string'&&d.length===17&&d.endsWith('Z')
  ?'≈ '+fmtDate(d,{hour:'2-digit',minute:'2-digit',hourCycle:'h23'},local)
  :fmtDate(d,{hour:'2-digit',minute:'2-digit',second:'2-digit',hourCycle:'h23'},local);
const stamp=d=>date(d)+' · '+timeOf(d,false)+' UTC';
const sleep=ms=>new Promise(resolve=>setTimeout(resolve,ms));
function error(message='') {
  show('error',Boolean(message));$('error').querySelector('span').textContent=message;
  if(message)$('error').scrollIntoView({block:'nearest'});
}
$('error').querySelector('button').onclick=()=>error();
function dialog(id) {
  const d=$(id);
  if(!d.open)d.showModal();
  if(id==='examples')loadExamples();
  d.scrollTop=0;
}
// Preview only on demand. A local blob lets the native players seek without
// a second download. The search reads the original files independently.
let loadingExamples=false;
async function loadExamples(){
  if(loadingExamples)return;
  loadingExamples=true;
  show('sample-error',false);
  const media=Array.from($('examples').querySelectorAll('[data-src]'));
  await Promise.all(media.map(async player=>{
    if(player.src)return;
    try {
      const response=await fetch(player.dataset.src);
      if(!response.ok)throw Error('Missing example');
      const blob=await response.blob();
      player.preload='metadata';
      player.src=URL.createObjectURL(blob);
      player.onplay=()=>media.forEach(other=>{if(other!==player)other.pause();});
      if(player.tagName==='AUDIO'){
        ChronosDraw.waveform($('examples').querySelector('canvas'),await blob.arrayBuffer());
      }
    }catch{show('sample-error');}
  }));
  loadingExamples=false;
}
$('examples').addEventListener('close',()=>{
  for(const player of $('examples').querySelectorAll('[data-src]'))player.pause();
});
document.querySelectorAll('.close').forEach(b=>b.onclick=()=>b.closest('dialog').close());
document.querySelectorAll('dialog').forEach(d=>d.addEventListener('click',ev=>{
  if(ev.target===d)d.close();
}));
$('guide').onclick=()=>dialog('guide-dialog');
$('privacy').onclick=$('foot-about').onclick=()=>dialog('privacy-dialog');
$('coverage').onclick=()=>{
  if(!config){error('Coverage is loading. Try again in a moment.');return;}
  const key=$('grid').value;
  coverage(archiveKeys(key)[0]||Object.keys(config.coverage)[0]);
  dialog('coverage-dialog');
};
$('more-coverage').onclick=()=>$('coverage').click();
document.querySelectorAll('.example-open').forEach(b=>b.onclick=()=>{if(!busy)dialog('examples');});
document.querySelectorAll('[data-demo]').forEach(b=>b.onclick=()=>{
  $('examples').close();
  if(!busy)start(b.dataset.demo);
});
async function api(url,options={}) {
  const r=await fetch(url,{...options,headers:{'X-Chronos':token,...options.headers}});
  let body;
  try {body=await r.json();} catch {throw Error('The local engine sent an unreadable response.');}
  if(!r.ok)throw Error(body.error||'Could not reach the local engine.');
  return body;
}
async function configure() {
  try {
    config=await api('/api/config');
    for(const link of document.querySelectorAll('a[href^="/benchmarks"]'))link.hidden=!config.benchmarks;
    $('mx-group').hidden=$('mx-group').disabled=!config.coverage.mx;
    const hasNorth=north.some(g=>config.coverage[g]);
    $('na-group').hidden=$('na-group').disabled=!hasNorth;
    for(const g of [...north,'de','gb','ie','nordic','kr'])$('grid').querySelector('[value="'+g+'"]').disabled=!config.coverage[g];
    text('formats','MP4, MOV, WAV, MP3 and more'+(config.sparse?'':' · '+size(config.max_bytes)+' max'));
    text('service',config.practice?'Starter archive · 4 months':config.native?'Local engine ready':'Local engine ready · standard speed');
    if(!config.max_bytes)error('Local storage is low. Free some space before selecting a recording.');
    refresh();
  } catch {
    text('service','Engine unavailable');
    document.querySelector('.live').style.background='#c56730';
    error('The local engine is unavailable. Restart Chronos and refresh this tab.');
  }
}
function refresh() {
  const available=files.length>0;
  $('drop').dataset.state=busy?'working':available?'ready':'idle';
  $('drop').classList.toggle('can-drop',!busy&&!available);
  const key=$('grid').value,kr=key==='kr',mx=key==='mx',na=inAmerica(key);
  text('carrier',busy&&currentDemo?'50 Hz':kr||mx||na?'60 Hz':'50 Hz');
  show('empty',!busy&&!available);show('selected',!busy&&available);show('running',busy);
  $('fields').disabled=busy;$('reset').disabled=busy;
  for(const el of $('dates').querySelectorAll('input,button'))el.disabled=busy;
  $('coverage').disabled=busy;
  $('settings').hidden=busy;
  $('run').disabled=busy||!config||!available;
  $('run').querySelector('span').textContent=busy?'Analyzing…':'Analyze recording';
  document.querySelectorAll('.example-open').forEach(b=>b.disabled=busy||!config);
  const audioOnly=available&&isSound(files[0]);
  const paired=files.length===2;
  const pictureOnly=!paired&&summaries.get(files[0])?.audio===false;
  if((pictureOnly&&mode()==='audio')||(audioOnly&&mode()==='video'))$('settings').elements.mode.value='auto';
  for(const input of document.querySelectorAll('input[name=mode]')) {
    input.disabled=paired&&input.value!=='auto'||audioOnly&&input.value==='video'||pictureOnly&&input.value==='audio';
  }
  show('add',available&&!audioOnly&&!paired&&mode()==='auto');
  show('align-note',paired);
  const custom=$('length').value==='custom';
  show('custom',custom);
  $('skip').disabled=$('seconds').disabled=!custom;
  updateExcerpt();
  renderArchive(key);
  show('reference',!busy&&!!config);
  text('advice',available?(mode()==='auto'?'Auto checks both sound and light when available.':mode()==='audio'?'Audio checks for power grid hum and ignores the picture.':'Video checks for light flicker and ignores the sound.'):'For best results, use two uninterrupted minutes with original sound and steady electric light.');
  show('settings-note',(kr||mx||na||config?.practice)&&!busy);
  if($('settings-note').hidden)$('run').removeAttribute('aria-describedby');
  else $('run').setAttribute('aria-describedby','settings-note');
  text('settings-note',config?.practice?'Starter coverage includes Ireland in July 2015, Great Britain in March 2018 and March 2025, and continental Europe in May 2019.':
    mx?'Experimental Acoculco measurements for parts of May 2018 only. Check coverage before searching. Times are approximate.':
    kr?'Korea covers only 17, 19, 21, 23 and 25 September 2021 in Korean local time.':
    na?'20 March – 12 May 2026 only, with gaps. Times from archived gauge plots are approximate.':'');
  if(!busy)ChronosDraw.status(available?'ready':'idle');
}
function elapsed(seconds) {
  const total=Math.max(0,Math.round(seconds)),hr=Math.floor(total/3600),min=Math.floor(total/60)%60;
  const two=x=>String(x).padStart(2,'0');
  return (hr?hr+':'+two(min):String(min))+':'+two(total%60);
}
function updateExcerpt() {
  const meta=summaries.get(files[0]), d=meta?.duration;
  const primary=$('length').querySelector('[value="180"]');
  primary.textContent=d&&d<=180?'Entire clip · '+elapsed(d):'First 3 minutes';
  show('timeline',!!d&&!busy);
  show('clip-window',!!d&&!busy);
  if(!d)return;
  const {offset,seconds}=settings(), start=Math.min(d,Math.max(0,offset));
  const stop=Math.max(start,Math.min(d,start+Math.max(0,seconds)));
  const other=summaries.get(files[1])?.duration;
  const whole=start===0&&stop>=d;
  text('clip-times',elapsed(start)+' – '+elapsed(stop));
  text('clip-extent',whole?'Entire clip':elapsed(stop-start)+' of '+elapsed(d));
  const seek=$('clip-seek');
  const canSeek=seconds>=8&&seconds<=900&&(Math.floor(d)>seconds||offset>0);
  show('clip-seek',canSeek);
  seek.max=Math.max(1,Math.floor(d));seek.value=Math.floor(start);
  seek.style.setProperty('--clip-from',100*start/d+'%');
  seek.style.setProperty('--clip-to',100*stop/d+'%');
  seek.setAttribute('aria-valuetext',elapsed(start)+' to '+elapsed(stop));
  const hint=stop-start<8?'Chronos needs at least 8 seconds of continuous recording.':
    other&&other<stop-.5?'Matching audio ends at '+elapsed(other)+'.':
    canSeek?'Drag to move the excerpt.':'';
  $('clip-hint').dataset.tone=stop-start<8?'error':'info';
  show('clip-hint',!!hint);
  if($('clip-hint').textContent!==hint)text('clip-hint',hint);
}
$('edit-clip').onclick=()=>{
  const d=summaries.get(files[0])?.duration;
  if(!d||busy)return;
  const {offset,seconds}=settings();
  $('length').value='custom';
  $('skip').value=offset;
  $('seconds').value=Math.max(8,Math.min(seconds,Math.floor(d)-offset));
  refresh();
  $('skip').focus();
};
$('clip-seek').oninput=e=>{
  const d=summaries.get(files[0])?.duration;
  if(!d||busy)return;
  const n=settings().seconds;
  $('skip').value=Math.min(86399,Math.max(0,Math.floor(d)-n),Number(e.target.value));
  $('length').value='custom';$('seconds').value=n;
  error();refresh();
};
$('skip').oninput=$('seconds').oninput=updateExcerpt;
async function fileSummary(f,i,desc,glyph) {
  if(!summaries.has(f))summaries.set(f,await ChronosExcerpt.probe(f));
  const m=summaries.get(f);
  if(!m||files[i]!==f||!desc.isConnected)return;
  const tracks=i===1?'Matching audio':m.video?(m.audio?'Video + audio':'Video only'):'Audio only';
  desc.replaceChildren(make('span',tracks),' · ',make('span',elapsed(m.duration)),' · ',make('span',size(f.size)));
  if(m.movie&&i===0) {
    const showPreview=make('button',undefined,'peek-file');
    showPreview.title='Preview video without sound';showPreview.type='button';
    showPreview.setAttribute('aria-label',showPreview.title);
    showPreview.setAttribute('aria-haspopup','dialog');
    showPreview.append(icon('play'));
    showPreview.onclick=()=>openPreview(f,m);
    glyph.replaceWith(showPreview);
  }else glyph.replaceChildren(icon(m.video?'video':'audio'));
  if(!busy) {
    refresh();
    if(document.activeElement===$('run'))$('run').scrollIntoView({block:'nearest'});
  }
}
// No frame is loaded in the page until the viewer is explicitly opened.
// The local blob has no URL outside this document and is released on close.
let releasePreview=null;
function openPreview(file,meta) {
  if(busy||files[0]!==file||!meta.movie)return;
  releasePreview?.();
  const player=$('preview-image'),learn=$('preview-use'),play=$('preview-play'),bar=$('preview-time');
  const url=URL.createObjectURL(file.slice(0,file.size,'video/mp4'));
  const stop=()=>{player.pause();};
  const length=meta.duration;
  const start=()=>Math.min(Math.max(0,Math.floor(player.currentTime||0)),Math.floor(length));
  const at=t=>{
    const ok=t<=86399&&length-t>=8;
    text('preview-clock',elapsed(t)+' / '+elapsed(length));
    bar.setAttribute('aria-valuetext',elapsed(t)+' of '+elapsed(length));
    learn.disabled=!ok;
    text('preview-use','Start at '+elapsed(t));
    const msg=ok?'Muted preview. Choose a continuous section under electric lights.':
      t>86399?'Choose a start within the first day.':'Choose an earlier start to include at least 8 seconds.';
    if($('preview-note').textContent!==msg)text('preview-note',msg);
  };
  const state=()=>{
    play.replaceChildren(icon(player.paused?'play':'pause'));
    play.setAttribute('aria-label',player.paused?'Play preview':'Pause preview');
  };
  const failed=()=>{
    show('preview-image',false);show('preview-controls',false);show('preview-use',false);
    text('preview-note','The browser could not preview this file. You can still analyze it with the local decoder.');
  };
  let ready=false;
  const timer=setTimeout(()=>{if(!ready)failed();},12000);
  player.muted=true;
  bar.value=0;bar.max=Math.floor(length);
  show('preview-image');show('preview-controls');show('preview-use');
  learn.disabled=true;play.disabled=bar.disabled=true;state();
  text('preview-note','Opening local preview…');text('preview-use','Choose start');text('preview-clock',elapsed(length));
  player.onloadedmetadata=()=>{
    if(!player.videoWidth||!player.videoHeight)return failed();
    ready=true;clearTimeout(timer);
    show('preview-image');show('preview-controls');show('preview-use');
    const t=Math.floor(Math.min(Math.max(0,settings().offset),Math.max(0,length-8)));
    bar.value=t;player.currentTime=t;play.disabled=bar.disabled=false;at(t);
  };
  player.onplay=player.onpause=state;
  player.onerror=failed;
  player.ontimeupdate=()=>{if(ready){bar.value=start();at(start());}};
  play.onclick=()=>{if(player.paused)player.play().catch(()=>{if(releasePreview===release)failed();});else stop();};
  bar.oninput=()=>{stop();player.currentTime=Number(bar.value);at(Number(bar.value));};
  learn.onclick=()=>{
    if(!ready||learn.disabled||files[0]!==file)return;
    stop();
    const t=start(),n=Math.max(8,Math.min(900,Math.trunc(settings().seconds)||120));
    $('length').value='custom';$('skip').value=t;$('seconds').value=Math.min(n,Math.floor(length-t));
    $('preview').close();error();refresh();
    $('skip').focus({preventScroll:true});$('clip-window').scrollIntoView({block:'nearest'});
  };
  function release() {
    clearTimeout(timer);
    player.onloadedmetadata=player.onplay=player.onpause=player.ontimeupdate=player.onerror=null;
    play.onclick=bar.oninput=learn.onclick=null;
    stop();player.removeAttribute('src');player.load();URL.revokeObjectURL(url);
    releasePreview=null;
  }
  releasePreview=release;
  dialog('preview');
  player.src=url;
}
$('preview').addEventListener('close',()=>releasePreview?.());
window.addEventListener('pagehide',()=>{if($('preview').open)$('preview').close();releasePreview?.();});
function listFiles() {
  const list=$('filelist');list.replaceChildren();
  files.forEach((f,i)=>{
    const row=make('div',undefined,'file-item');
    const glyph=make('div');glyph.append(icon(isSound(f)?'audio':'video'));
    const name=make('span');
    const title=make('strong',f.name);title.title=f.name;
    const desc=make('small',size(f.size)+(i===1?' · Matching audio':''));
    name.append(title,desc);
    const remove=make('button',undefined,'icon-btn');
    remove.type='button';remove.setAttribute('aria-label','Remove '+f.name);remove.append(icon('close'));
    remove.onclick=()=>choose(files.filter((_,j)=>i!==j));
    row.append(glyph,name,remove);list.append(row);
    fileSummary(f,i,desc,glyph);
  });
}
function choose(input) {
  if(busy)return;
  if($('preview').open)$('preview').close();
  const next=Array.from(input);
  if(next.length>2)return error('Choose one recording, or one video and one matching audio file.');
  if(next.some(f=>!f.size))return error('This file is empty. Choose another recording.');
  if(next.length===2) {
    if(isSound(next[0])===isSound(next[1]))return error('Select a video and a matching audio track for the same recording.');
    next.sort((a,b)=>Number(isSound(a))-Number(isSound(b)));
  }
  if(config&&!config.sparse&&next.reduce((s,f)=>s+f.size,0)>config.max_bytes)
    return error('Select a smaller file. The current local upload limit is '+size(config.max_bytes)+'.');
  files=next;
  if(files.length===2 || (files.length&&isSound(files[0])&&mode()==='video'))$('settings').elements.mode.value='auto';
  if(!modePicked)$('settings').elements.mode.value='auto';
  error();listFiles();refresh();
  if(files.length) {
    $('run').focus({preventScroll:true});
    if(matchMedia('(max-width:830px)').matches)$('drop').scrollIntoView({block:'start'});
    $('run').scrollIntoView({block:'nearest'});
  }else if(!$('workspace').hidden)$('browse').focus({preventScroll:true});
}
$('browse').onclick=$('change').onclick=()=>$('files').click();
$('add').onclick=()=>$('companion').click();
$('drop').onclick=e=>{
  if(busy||files.length||e.target.closest('button,input'))return;
  if(e.target.closest('.scope,.sample'))dialog('examples');
  else $('files').click();
};
$('files').onchange=e=>{if(e.target.files.length)choose(e.target.files);e.target.value='';};
$('companion').onchange=e=>{if(e.target.files.length)choose([...files,e.target.files[0]]);e.target.value='';};
let drags=0;
const overlay=on=>{document.querySelector('.drop-focus').hidden=!on;};
document.addEventListener('dragover',e=>{e.preventDefault();});
document.addEventListener('dragenter',e=>{
  if(!e.dataTransfer.types.includes('Files')||busy||$('workspace').hidden)return;
  e.preventDefault();drags++;overlay(true);
});
document.addEventListener('dragleave',()=>{drags=Math.max(0,drags-1);if(drags===0)overlay(false);});
document.addEventListener('drop',e=>{
  e.preventDefault();drags=0;overlay(false);
  if(!busy&&!$('workspace').hidden&&e.dataTransfer.files.length)choose(e.dataTransfer.files);
});
function dateToggle(on) {
  show('dates',on);
  $('date-toggle').setAttribute('aria-expanded',String(on));
  const applied=on&&($('from').value||$('to').value);
  $('date-toggle').classList.toggle('active',Boolean(applied));
  $('date-toggle').querySelector('span').textContent=applied?'Date filter applied':on?'Set date range':'Any date';
}
$('date-toggle').onclick=()=>dateToggle($('dates').hidden);
$('clear-dates').onclick=()=>{$('from').value=$('to').value='';dateToggle(false);};
$('from').onchange=$('to').onchange=()=>dateToggle(true);
$('length').onchange=$('grid').onchange=()=>{error();refresh();};
$('modes').onchange=()=>{modePicked=true;refresh();};
$('reset').onclick=()=>{
  HTMLFormElement.prototype.reset.call($('settings'));modePicked=false;dateToggle(false);error();refresh();
};
function settings() {
  const custom=$('length').value==='custom';
  const dateOn=!$('dates').hidden;
  return {grid:$('grid').value,mode:mode(),offset:custom?Number($('skip').value):0,
          seconds:custom?Number($('seconds').value):Number($('length').value),
          from:dateOn?$('from').value:'',to:dateOn?$('to').value:'',
          companion_bytes:files.length===2?files[1].size:0};
}
function progress(fraction,label) {
  const f=Math.max(.005,Math.min(1,fraction));
  $('progress').value=f;text('percent',Math.round(100*f)+'%');
  if($('task').textContent!==label)text('task',label);
  ChronosDraw.status('working',f);
}
function send(path,options,body) {
  return new Promise((resolve,reject)=>{
    const xhr=new XMLHttpRequest();
    upload=xhr;
    xhr.open('POST',path);
    xhr.setRequestHeader('X-Chronos',token);
    xhr.setRequestHeader('X-Options',JSON.stringify(options));
    xhr.upload.onprogress=e=>{
      if(e.lengthComputable)progress(.065*e.loaded/Math.max(1,e.total),'Reading file locally');
    };
    xhr.onload=()=>{
      if(xhr.status===202)resolve();
      else {
        let message='File transfer failed. Try a smaller recording.';
        try{message=JSON.parse(xhr.responseText).error||message;}catch{}
        reject(Error(message));
      }
    };
    xhr.onabort=()=>reject(Error('Cancelled'));
    xhr.onerror=()=>reject(Error('The local connection was interrupted.'));
    xhr.send(body);
  });
}
async function forget() {
  if(!active)return;
  const path=active;active=null;
  try{await api(path,{method:'DELETE',keepalive:true});}catch{}
}
async function start(demo=null) {
  if(busy||(!demo&&!files.length)||!config)return;
  const options=demo?{demo,mode:'auto',grid:'eu',seconds:demo==='pub'?180:90}:settings();
  if(options.from&&options.to&&options.from>options.to)return error('Choose an end date on or after the start date.');
  error();busy=true;cancelled=false;currentDemo=demo;refresh();
  $('cancel').disabled=false;
  progress(.005,demo?'Opening example':'Reading file locally');
  await forget();
  const id=Array.from(crypto.getRandomValues(new Uint8Array(16)),b=>b.toString(16).padStart(2,'0')).join('');
  const path='/api/jobs/'+id;
  active=path;
  try {
    if(cancelled)return;
    let body=null;
    if(!demo) {
      if(files.some(f=>f.size>=32*1024**2))progress(.01,'Finding the selected excerpt');
      const inputs=await Promise.all(files.map(f=>config.sparse
        ?ChronosExcerpt.prepare(f,options,config.max_bytes/files.length):{body:f}));
      if(cancelled)return;
      options.ranges=inputs[0].ranges;
      options.companion_ranges=inputs[1]?.ranges;
      options.companion_bytes=inputs[1]?.body.size||0;
      body=inputs.length===1?inputs[0].body:new Blob(inputs.map(item=>item.body));
      if(body.size>config.max_bytes) {
        throw Error('This selection needs '+size(body.size)+' of temporary space. '+size(config.max_bytes)+
                    ' is available. Try a shorter section or choose a trimmed file.');
      }
    }
    await send(path,options,body);
    upload=null;
    for(;;) {
      if(cancelled&&active!==path)break;
      const job=await api(path);
      if(job.state==='done') {
        if(!cancelled)present(job.result);
        break;
      }
      if(job.state==='error')throw Error(job.message);
      if(job.state==='cancelled')break;
      progress(.065+.925*job.share,job.message);
      await sleep(220);
    }
  } catch(e) {
    if(!cancelled)error(e.message||'Could not finish the search.');
    await forget();
  } finally {
    busy=false;upload=null;cancelled=false;refresh();
  }
}
$('settings').onsubmit=e=>{e.preventDefault();start();};
$('cancel').onclick=async()=>{
  if(!busy)return;
  cancelled=true;$('cancel').disabled=true;text('task','Stopping analysis');
  if(upload)upload.abort();
  if(active) {
    try{await api(active,{method:'DELETE'});}catch{}
  }
};
window.addEventListener('pagehide',()=>{if(active)forget();});
function clockReading(iso) {
  const local=displayLocal;
  text('outcome',fmtDate(iso,{day:'numeric',month:'long',year:'numeric'},local));
  const time=timeOf(iso,local);
  const zone=local?new Intl.DateTimeFormat('en-GB',{timeZoneName:'short'}).formatToParts(new Date(iso)).find(x=>x.type==='timeZoneName')?.value:'UTC';
  const button=make('button',local?'Show UTC':'Show local time');
  button.onclick=()=>{displayLocal=!local;clockReading(iso);$('start-time').querySelector('button').focus();};
  $('start-time').replaceChildren(make('span',time+' '+(zone||'local')),button);
}
function details(label,value) {
  $('readout').append(make('dt',label),make('dd',value));
}
function inspectPlot(key,difference=false) {
  showing=key;
  const row=lastResult.channels[key];
  const ok=lastResult.decision.verdict==='candidate'&&row?.passed;
  document.querySelectorAll('.plot-switch').forEach(button=>{
    const active=button.dataset.channel===key;
    button.setAttribute('aria-expanded',String(active));
    button.textContent=active?'Hide plot':button.dataset.rejected==='yes'?'View rejected plot':'View plot';
    button.setAttribute('aria-label',button.textContent+' · '+kinds[button.dataset.channel]);
  });
  if(!row?.plot) {show('chart-wrap',false);ChronosDraw.showPlot(null);return;}
  show('chart-wrap');
  $('chart-legend').firstElementChild.textContent=difference?'Recording minus reference':'Recording';
  $('chart-legend').lastElementChild.hidden=difference;
  $('overlay').setAttribute('aria-pressed',String(!difference));
  $('difference').setAttribute('aria-pressed',String(difference));
  text('chart-title',!ok?'Rejected comparison':difference?'Frequency difference':'Frequency comparison');
  const normal=row.relative?'Scaled changes in frequency, shown against elapsed time.':'Deviation from '+lastResult.nominal_hz+' Hz in millihertz (mHz), shown against elapsed time.';
  const delta=row.relative?'Recording minus reference after scaling each curve to unit variance.':'Recording minus reference, in millihertz. Recorder drift can shift the whole curve.';
  text('chart-hint',(ok?'':'This interval failed the checks. Unrelated signals can look very similar in a large search. ')+(difference?delta:normal));
  const cc='Correlation '+row.checks.correlation.toFixed(3);
  const gap='Gap '+row.checks.separation.toFixed(2)+' / '+row.required_gap.toFixed(2)+' required';
  text('chart-caption',[kinds[key],gridName[row.grid],ok?cc:gap,row.seconds+' s analyzed'].join('  /  '));
  ChronosDraw.showPlot(row,difference);
}
$('overlay').onclick=()=>inspectPlot(showing,false);
$('difference').onclick=()=>inspectPlot(showing,true);
function signals(result) {
  const box=$('signals');box.replaceChildren();
  const keys=['audio','video','both'];
  for(const key of keys) {
    const channel=result.channels[key];
    const meta=result.diagnostics[key];
    const status=result.track_status?.[key];
    const disabled=result.media.streams?.includes(key)&&result.options.mode!=='auto'&&result.options.mode!==key;
    const skipped=status?.detail||result.skipped[key]||(disabled?'Track detected but excluded by your signal setting. Choose Auto to check both tracks.':'');
    if(!channel&&!meta&&!skipped)continue;
    const row=make('div',undefined,'signal-row');
    const words=make('div');
    let desc='';
    if(meta) {
      const bits=[meta.method];
      if(meta.line_hz)bits.push(meta.line_hz+' Hz');
      if(meta.db!=null&&!skipped.includes('dB'))bits.push(meta.db.toFixed(1)+' dB contrast');
      if(key==='audio'&&Number.isInteger(meta.supported_harmonics)){
        const n=meta.supported_harmonics;
        bits.push(n+' coherent '+(n===1?'tone':'tones'));
      }
      if(meta.fps)bits.push(meta.fps.toFixed(2)+' fps');
      if(key==='video'&&result.media.frame_count)bits.push(number(result.media.frame_count)+' frames');
      bits.push(meta.seconds+' s');
      desc=bits.join(' · ')+'.';
      if(meta.notes.length&&(!skipped||channel))desc+=' '+meta.notes.join(' ');
      if(!channel&&!skipped)desc+=' No eligible reference search.';
    }else if(channel) {
      desc=channel.relative?'Light-band matches checked against the microphone trend.':'The analysis combined consistent sound and light measurements.';
    }else if(key==='video'&&result.media.frame_count) {
      desc=number(result.media.frame_count)+' frames decoded.';
    }
    const label=key==='both'?'Combined evidence':kinds[key];
    const heading=make('div',undefined,'signal-head');
    heading.append(make('strong',label));
    if(status)heading.append(make('span',status.label,'signal-state'+(channel?.passed&&result.decision.verdict==='candidate'?' supported':'')));
    words.append(heading,make('p',[desc,skipped].filter(Boolean).join(' ')));
    row.append(icon(key==='both'?'layers':key),words);
    if(channel) {
      const button=make('button','View plot','plot-switch');
      button.dataset.channel=key;
      button.dataset.rejected=channel.passed&&result.decision.verdict==='candidate'?'no':'yes';
      button.setAttribute('aria-controls','chart-wrap');
      button.onclick=()=>{
        inspectPlot(showing===key?null:key);
        if(showing)$('chart-wrap').scrollIntoView({block:'nearest'});
      };
      row.append(button);
    }
    box.append(row);
  }
  if(result.audio_video_correlation!=null) {
    const cc=result.audio_video_correlation;
    const lead=cc<.3?'The tracks show little agreement. ':cc<.8?'The tracks agree on some changes. ':'The tracks show similar changes. ';
    const p=make('p',lead+'Sound and light correlation '+cc.toFixed(3)+'.','extra');
    box.append(p);
  }
}
function audit(result) {
  const best=result.channels[result.decision.leading_channel];
  const accepted=result.decision.verdict==='candidate';
  show('audit',Boolean(best));
  $('audit').open=false;
  const box=$('audit-content');box.replaceChildren();
  if(!best)return;
  const s=best.checks;
  function item(label,value) {
    const div=make('div',undefined,'audit-row');div.append(make('span',label),make('span',value));box.append(div);
  }
  box.append(make('p','A high correlation can occur by chance. Chronos also checks the signal, the shape of the changes and the gap to the next distinct recording time.'));
  item('Measured interval',best.excerpt_start+'–'+(best.excerpt_start+best.seconds)+' s');
  if(accepted)item('Matched excerpt begins',stamp(result.decision.matched_excerpt_utc));
  item('Reference spacing',best.reference_step_s+' s');
  if(s.alignment_step_s!=null)item('Finer timing check',s.alignment_step_s+' s');
  if(best.rapid_check)item('Fast hum changes','Half-second detail agrees');
  if(s.area_support!=null) {
    item('Comparison','Distant Nordic station');
    box.append(make('p','Rapid fluctuations can move in opposite directions across the Nordic grid. This model checks that pattern at half-second intervals. The score gaps below compare Nordic candidates, with a separate check for the size of the full search.'));
  }
  if(s.carrier_support!=null) {
    item('Regional hum check',best.regional_carrier_check?'Supports this interval':'No extra support');
    item('Regional score after search penalty',s.carrier_support.toFixed(2));
    item('Regional score gap',s.carrier_gap.toFixed(2));
    box.append(make('p','This additional check uses simultaneous grid measurements from mainland Europe to model how hum can vary between sites. Two noise settings must favor the same time. The scores use the same recording and are not probabilities.'));
  }
  if(s.wide_support!=null) {
    item('Distant grid monitors',best.distant_carrier_check?'Both models agree':'No extra support');
    item('Lower score after search penalty',s.wide_support.toFixed(2));
    box.append(make('p','Grid fluctuations can vary over long distances. This check compares the hum with two patterns measured between European stations. Both use the same recording.'));
  }
  if(s.initial_gap!=null) {
    item('Strong microphone harmonics',String(s.strong_orders));
    item('Frequency-only gap',s.initial_gap.toFixed(2));
    if(best.multiline_check)box.append(make('p','Separate checks of hum frequency and carrier phase favor this interval. Both checks use the same microphone.'));
  }
  item('Curve correlation',s.correlation.toFixed(3));
  item('Change correlation',s.changes.toFixed(3));
  if(s.rotation_gap!=null) {
    item('Moving camera','Local flicker check');
    item('Lowest change correlation',s.lowest_changes.toFixed(3));
    item('Change correlation by half',s.slope_halves.map(v=>v.toFixed(3)).join(' / '));
    box.append(make('p','Chronos compared the timing of light changes in small areas of the frame. The camera moved between views, so the frequency curves may separate for part of the clip. This reading relies on the same video throughout.'));
  }
  if(s.shape_budget!=null) {
    item('Short pattern check',s.shape_budget>0?'Passed':'Repetition risk');
    box.append(make('p','On short excerpts, rounded measurements can repeat. This check compares the variety of frequency changes with the number of possible starts.'));
  }
  if(s.lag_correlation!=null) {
    item('Light phase correlation',s.lag_correlation.toFixed(3));
    item('Light phase changes',s.lag_changes.toFixed(3));
    if(s.fluctuations!=null)item('Correlation after removing the slow trend',s.fluctuations.toFixed(3));
    const support=result.diagnostics.video?.scan_support;
    if(support!=null)item('Intervals with consistent light bands',Math.round(support*100)+'%');
    box.append(make('p','For moving cameras, Chronos checks the result a second way using the timing of the flicker. Both checks use the same light signal.'));
  }
  item('Score gap / required',s.separation.toFixed(3)+' / '+best.required_gap.toFixed(3));
  item('Gap to the wider field / required',s.tail_gap.toFixed(3)+' / '+best.required_tail_gap.toFixed(3));
  if(best.corroborated)box.append(make('p','Separate sound and light searches chose the same interval. The required gaps include a '+(best.gap_reduction_pct??30)+'% reduction for that agreement.'));
  if(!best.relative)item('Residual spread',s.fit.toFixed(2)+' mHz');
  const opts=result.options;
  if(opts.from||opts.to)item('Date restriction (UTC)',(opts.from||'Earliest')+' to '+(opts.to||'Latest'));
  for(const [grid,counts] of Object.entries(result.starts_by_grid)) {
    const count=counts[best.kind]??counts.video??0;
    item(gridName[grid],number(count)+' starts');
  }
  const slow=result.four_second_starts||{};
  const samples=slow[best.kind]??slow.video??0;
  if(samples)item('Continental Europe · 4 s',number(samples)+' additional starts');
  box.append(make('p','The gaps compare search scores. Larger gaps mean a more distinct match. The JSON includes ranked alternatives for inspection, even when Chronos withholds a time.'));
  if(!accepted) {
    const button=make('button','Inspect the rejected match');
    button.onclick=()=>{
      button.remove();
      box.append(make('p','Rejected comparison only. This time did not pass the evidence checks.'));
      item(gridName[best.grid],stamp(best.leading_start_utc));
    };
    box.append(button);
  }
}
function present(result) {
  lastResult=result;
  const d=result.decision, ok=d.verdict==='candidate';
  const row=result.channels[d.leading_channel];
  const title=$('finding');
  $('summary').classList.toggle('weak',!ok);
  title.replaceChildren(icon(ok?'check':'info'),make('span',ok?'Estimated file start':'Time withheld'));
  displayLocal=false;
  show('start-time',ok);
  if(ok)clockReading(d.candidate_start_utc);
  else text('outcome','Insufficient evidence');
  const bothPassed=result.channels.audio?.passed&&result.channels.video?.passed;
  const matchInfo=d.independent_agreement?(bothPassed?'Sound and light both passed the checks for this interval. ':row?.corroborated?'The microphone and camera ranked this interval first. It passed with support from both tracks. ':'Both tracks ranked this interval first. Only the '+(result.channels.audio?.passed?'audio':'video')+' passed the checks on its own. '):d.leading_channel==='audio'?'The electrical hum matches a pattern in the archive. ':d.leading_channel==='video'?'Changes in the light match a pattern in the archive. ':'Sound and light support this candidate. ';
  let explanation=ok?matchInfo+(d.clock_note||'Allow for recorder drift and local variation of several seconds or more.'):d.reasons.slice(0,2).join(' ');
  if(ok&&result.options.offset>0)explanation+=' The estimate includes the '+result.options.offset+' s skipped at the start.';
  if(!ok) {
    if(Object.keys(result.starts_by_grid).length&&!d.eligible_starts)explanation+=' Check grid coverage or widen the date range.';
    else if(result.options.mode==='audio'&&result.media.streams.includes('video'))explanation+=' You selected Audio only. Choose Auto to include the lighting in the video.';
    else if(result.options.mode==='video'&&result.media.streams.includes('audio'))explanation+=' You selected Video only. Choose Auto to include the sound.';
    else if(!Object.keys(result.channels).length&&result.media.streams.length===1)explanation+=result.media.streams[0]==='audio'?' Try a longer section with a steady electrical hum and little speech or music.':' Try a steadier shot of a room lit by mains-powered lamps.';
    else explanation+=' Try a longer, uninterrupted excerpt with the original sound or steadier electric lighting.';
  }
  text('explanation',explanation);
  show('warning',ok);
  const demo=result.media.demo;
  show('demo-note',Boolean(demo));
  text('demo-note',demo==='pub'?'Toby Cottrell recorded this conversation at The Mole Trap. The contributor reported the date. The exact second is unverified.':demo==='film'?'This silent recording was dated from changes in light alone. Camera and grid clocks can differ by several seconds.':'');
  $('readout').replaceChildren();
  details(ok?'Grid':'Search',gridName[ok?d.grid:result.options.grid]);
  const inspected=result.media.streams.filter(k=>result.options.mode==='auto'||result.options.mode===k);
  if(inspected.length)details('Checked',inspected.length===2?kinds.both:kinds[inspected[0]]);
  if(row&&inspected.length>1)details('Leading signal',kinds[row.kind]);
  const duration=row?.seconds||Math.floor(result.media.audio_seconds||result.media.video_seconds||0);
  details('Excerpt',number(duration)+' '+six(duration));
  if(d.eligible_starts)details('Starts checked',number(d.eligible_starts));
  details('Processing',result.seconds_spent.total.toFixed(2)+' s');
  const more=!ok&&!demo&&files.length&&result.options.seconds<900&&(!result.media.duration||result.media.duration>result.options.offset+result.options.seconds+5);
  show('extend',more);
  show('check-both',!demo&&files.length===1&&result.options.mode!=='auto'&&result.media.streams.includes('audio')&&result.media.streams.includes('video'));
  signals(result);audit(result);
  text('caveat','Missing references, editing, recorder drift and unrelated tones can produce false matches. Times refer to the current file, which may have been trimmed.');
  show('workspace',false);show('results');
  inspectPlot(ok?d.leading_channel:null);
  window.scrollTo(0,0);$('outcome').focus({preventScroll:true});
}
function returnToForm(resetFiles=false) {
  show('results',false);show('workspace');ChronosDraw.showPlot(null);
  if(resetFiles) {
    forget();lastResult=null;choose([]);$('reset').click();
    $('filelist').replaceChildren();$('audit-content').replaceChildren();$('signals').replaceChildren();
    for(const id of ['outcome','start-time','explanation','readout','chart-tip','chart-caption'])$(id).replaceChildren();
  }
  currentDemo=null;error();refresh();window.scrollTo(0,0);
}
$('back').onclick=()=>returnToForm();
$('new').onclick=()=>returnToForm(true);
$('check-both').onclick=()=>{
  returnToForm();
  modePicked=false;
  $('settings').elements.mode.value='auto';
  refresh();start();
};
$('extend').onclick=()=>{
  const opt=lastResult.options;
  returnToForm();
  $('length').value='custom';
  $('skip').value=opt.offset;
  $('seconds').value=Math.min(900,Math.max(120,2*opt.seconds));
  refresh();start();
};
$('export').onclick=()=>{
  if(!lastResult)return;
  const row=lastResult.channels[lastResult.decision.leading_channel];
  document.querySelector('[data-format="csv"]').hidden=!row?.plot;
  dialog('save-dialog');
};
document.querySelectorAll('[data-format]').forEach(button=>button.onclick=()=>{
  if(!lastResult)return;
  ChronosReport.save(button.dataset.format,lastResult,{
    longDate:d=>fmtDate(d,{day:'numeric',month:'long',year:'numeric'}),
    clock:d=>timeOf(d,false),grids:gridName,kinds,stamp,number
  });
  $('save-dialog').close();
});
const zones={
  de:'The interconnected continental grid, including Portugal, Spain, France, Germany, Italy and Poland.',
  gb:'England, Scotland and Wales. For Northern Ireland choose Island of Ireland.',
  ie:'The Republic of Ireland and Northern Ireland. Measurements from University College Dublin, with gaps.',
  nordic:'Norway, Sweden, Finland and eastern Denmark. Western Denmark uses the continental grid.',
  mx:'Acoculco, Puebla. Experimental 60 Hz estimates from electric fields on the Mexican mainland. Excludes the Baja California peninsula. Survey clocks are approximate.',
  kr:'A 60 Hz research sample covering five days in September 2021, each starting at midnight in Korea. Times in this view use UTC.',
  ei:'Eastern Interconnection, including parts of the US and Canada.',
  we:'Western Interconnection, including parts of the US and Canada.',
  tx:'ERCOT covers most of Texas. Areas outside ERCOT may use the Eastern or Western Interconnection.',
  qc:'Québec Interconnection in eastern Canada.'
};
// Monthly fractions are shared by the timeline and month picker. Missing
// samples remain blank even within an otherwise continuous run of months.
const byMonth=new WeakMap();
function calendar(record){
  if(byMonth.has(record))return byMonth.get(record);
  const months={};
  for(const block of record.blocks) {
    const start=Date.parse(block.block);
    block.days.forEach((v,i)=>{
      const day=new Date(start+i*86400000);
      const key=day.toISOString().slice(0,7);
      if(!months[key])months[key]={valid:0,days:0};
      if(v&&block.four_second_samples)months[key].sparse=true;
      if(v&&block.clock_estimated)months[key].corrected=true;
      months[key].valid+=v;
      if(v>0)months[key].days++;
    });
  }
  byMonth.set(record,months);
  return months;
}
let shownRegion;
function archiveKeys(region){
  return (region==='eu'?['de','gb','nordic','ie']:region==='na'?north:[region])
    .filter(k=>config.coverage[k]);
}
function renderArchive(region){
  if(!config||region===shownRegion)return;
  shownRegion=region;
  const keys=archiveKeys(region);
  const list=$('spans');
  list.replaceChildren();
  if(!keys.length){text('span-caption','No local references are installed for this grid.');return;}
  const year=iso=>new Date(iso).getUTCFullYear();
  const first=Math.min(...keys.map(k=>year(config.coverage[k].first)));
  const last=Math.max(...keys.map(k=>year(config.coverage[k].last)));
  const count=last-first+1;
  list.style.setProperty('--year',100/(count===1?12:count)+'%');
  const head=make('div',undefined,'axis');
  const step=Math.ceil(count/9);
  for(let i=0;i<count*12;i++){
    const label=count===1?'JFMAMJJASOND'[i]:String(first+i/12);
    if(count>1&&i%(12*step))continue;
    const t=make('span',label);
    t.style.left='min('+100*i/(count*12)+'%, 100% - '+(count===1?7:27)+'px)';head.append(t);
  }
  list.append(head);
  for(const key of keys){
    const record=config.coverage[key], months=calendar(record);
    const button=make('button',undefined,'span-grid');
    const label=gridName[key].split(' · ')[0];
    const span=date(record.first)+' – '+date(record.last);
    button.title=span;
    button.setAttribute('aria-description',span+', inspect monthly coverage');
    button.setAttribute('aria-haspopup','dialog');
    const strip=make('span',undefined,'months');
    strip.setAttribute('aria-hidden','true');
    for(let i=0;i<12*count;i++){
      const y=first+Math.floor(i/12),m=i%12;
      const month=y+'-'+String(m+1).padStart(2,'0');
      const c=months[month];
      const frac=(c?.valid||0)/(new Date(Date.UTC(y,m+1,0)).getUTCDate()*86400);
      const a=make('i');
      a.dataset.month=month;
      a.title=month+' · '+(c?.days||0)+' days with measurements';
      if(frac)a.style.opacity=.32+.68*frac;
      strip.append(a);
    }
    button.append(make('span',label),strip,make('span',number(record.days)+' days'));
    button.onclick=event=>{
      coverage(key,event.target.dataset.month);
      dialog('coverage-dialog');
    };
    list.append(button);
  }
  text('span-caption',keys.length===1?date(config.coverage[keys[0]].first)+' – '+date(config.coverage[keys[0]].last)+'. Gaps are possible.':'Each mark represents a month with measurements. Individual days can have gaps.');
}

function coverage(grid,focusMonth) {
  const tabs=$('coverage-tabs'),heat=$('heat'),detail=$('month-detail');
  tabs.replaceChildren();heat.replaceChildren();detail.replaceChildren();
  for(const [key,label] of Object.entries({de:'Continental',gb:'Britain',nordic:'Nordic',ie:'Ireland',kr:'Korea',ei:'Eastern',we:'Western',tx:'ERCOT',qc:'Québec',mx:'Mexico'})) {
    if(!config.coverage[key])continue;
    const button=make('button',label);
    button.setAttribute('aria-pressed',String(key===grid));
    button.onclick=()=>{
      coverage(key);
      tabs.querySelector('[aria-pressed=true]').focus();
    };
    tabs.append(button);
  }
  const record=config.coverage[grid];
  text('zone-desc',zones[grid]+(inAmerica(grid)?' This 60 Hz sample uses FNET gauge images with approximate capture times.':''));
  $('use-grid').disabled=!record;
  $('use-grid').onclick=()=>applyGrid(grid);
  if(!record){text('zone-summary','No local references are installed for this grid.');return;}
  const first=new Date(record.first),last=new Date(record.last);
  text('zone-summary',date(first)+' – '+date(last)+' · '+number(record.days)+' days with data');
  const months=calendar(record);
  const cells=[];
  heat.append(make('span'));
  for(const letter of 'JFMAMJJASOND')heat.append(make('span',letter));
  for(let y=first.getUTCFullYear();y<=last.getUTCFullYear();y++) {
    heat.append(make('span',String(y)));
    for(let i=0;i<12;i++) {
      const key=y+'-'+String(i+1).padStart(2,'0');
      const days=new Date(Date.UTC(y,i+1,0)).getUTCDate();
      const m=months[key]||{valid:0,days:0};
      const frac=m.valid/(days*86400);
      const pct=frac===1?'100%':frac===0?'0%':frac>.9999?'>99.99%':frac<.0001?'<0.01%':(100*frac).toFixed(2)+'%';
      const desc=fmtDate(key+'-01T00:00:00Z',{year:'numeric',month:'long'})+' · '+pct+' measured · '+m.days+' of '+days+' days'+(m.sparse?' · 4 s samples · use at least 2 min':'')+(m.corrected?' · Some times approximate':'');
      const b=make('button');
      const index=cells.push(b)-1;
      b.tabIndex=index===0?0:-1;
      b.dataset.v=frac===1?'3':frac>=.8?'2':frac>0?'1':'0';
      b.title=desc;b.setAttribute('aria-label',desc);b.setAttribute('aria-pressed','false');
      function select() {
        const stop=heat.querySelector('[tabindex="0"]');
        if(stop)stop.tabIndex=-1;
        b.tabIndex=0;
        const previous=heat.querySelector('[aria-pressed=true]');
        if(previous)previous.setAttribute('aria-pressed','false');
        b.setAttribute('aria-pressed','true');
        detail.replaceChildren(make('span',desc));
        if(frac) {
          const btn=make('button','Search month');
          btn.onclick=()=>applyGrid(grid,key+'-01',key+'-'+days);
          detail.append(btn);
        }
      }
      b.onclick=select;b.onfocus=select;
      b.onkeydown=e=>{
        const step={ArrowLeft:-1,ArrowRight:1,ArrowUp:-12,ArrowDown:12}[e.key];
        if(!step)return;
        e.preventDefault();
        cells[index+step]?.focus();
      };
      heat.append(b);
      if(focusMonth===key)select();
    }
  }
  if(!detail.childElementCount)detail.append(make('span','Select a month or use the arrow keys to inspect coverage.'));
}
function applyGrid(grid,from='',to='') {
  if(busy)return;
  if(!$('results').hidden)returnToForm();
  $('grid').value=grid;$('from').value=from;$('to').value=to;
  dateToggle(Boolean(from||to));$('coverage-dialog').close();refresh();$('grid').focus();
}
refresh();configure();
