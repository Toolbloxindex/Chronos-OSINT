'use strict';
(()=>{
const $=id=>document.getElementById(id);
const set=(id,value)=>{$(id).textContent=value;};
function el(tag,body,cls){
  const node=document.createElement(tag);
  if(body!==undefined)node.textContent=body;
  if(cls)node.className=cls;
  return node;
}
const sum=(list,key)=>list.reduce((a,x)=>a+Number(x[key]),0);
const measures=['total','agree','disagree','withheld','after_exclusion','exclusion_trials'];
const combine=items=>Object.fromEntries(measures.map(key=>[key,sum(items,key)]));
const fieldNames=[
  ['everyday','Everyday iPhone videos'],['commons','Earlier iPhone videos'],
  ['aporee','Phone soundscapes'],['handheld','Moving iPhone'],
  ['vision','Indoor phones'],['vigo','Fixed-camera clips']
];
const members={
  handheld:['handheld','outdoor','motiondev'], vision:['vision','visiondev','visionextra']
};
let active='field',data=[];
const settings={mode:'auto',scope:'eu',seconds:120,tolerance:'5 s',camera:'kr_phones',source:'auto'};
function query(filters){
  return data.filter(r=>Object.entries(filters).every(([key,v])=>r[key]===v));
}
function single(filters){
  const list=query(filters);
  if(list.length!==1)throw new Error('Expected one benchmark condition.');
  return list[0];
}
function picker(key,label,choices){
  const field=el('label',label);
  const select=el('select');
  choices.forEach(([value,text])=>{
    const option=el('option',text);
    option.value=String(value);
    option.selected=settings[key]===value;
    select.append(option);
  });
  select.onchange=()=>{
    settings[key]=choices[select.selectedIndex][0];
    chart();
  };
  field.append(select);
  $('settings').append(field);
}
function row(name,r){
  const item=el('div',undefined,'data-row');
  item.setAttribute('role','listitem');
  const outcome=r.agree+' agree, '+r.disagree+' disagree, '+r.withheld+' withheld out of '+r.total+'.';
  item.title=outcome;
  const label=el('span',name,'item-name');
  const track=el('span',undefined,'track');
  track.setAttribute('role','img');
  track.setAttribute('aria-label',outcome);
  for(const [kind,key] of [['yes','agree'],['no','disagree'],['hold','withheld']]){
    const bar=el('span',undefined,kind);
    bar.style.width=(100*r[key]/r.total)+'%';
    track.append(bar);
  }
  const value=el('span',undefined,'value');
  value.setAttribute('aria-hidden','true');
  value.append(el('b',r.agree),' / '+r.total);
  item.append(label,track,value);
  $('columns').append(item);
}
const channels=[['auto','Auto'],['audio','Audio'],['video','Video']];
function chart(){
  const s=settings;
  let outline='',title='',unit='',take='',kind='',items=[];
  const series=(label,r)=>items.push([label,r]);
  const count=(r)=>r.agree+' of '+r.total;
  if(active==='field'){
    const get=cohort=>single({cohort,phase:'current',mode:s.mode,condition:s.scope});
    for(const [key,name] of fieldNames)series(name,combine((members[key]||[key]).map(get)));
    title='Recordings with a matching grid and month';
    unit='Grid and calendar month · '+(s.scope==='eu'?'All four European grids':'Region supplied')+' · Latest retest';
    take='All 24 everyday videos came from one photographer. The 24 soundscapes came from 16 contributors. All 23 walks were filmed on the same phone.';
    outline='Each recording counts once, including clips without the selected track. Auto can use hum, flicker or both. Moving iPhone clips have no sound. The first runs appear below. These retests include development material.';
    kind='month';
  } else if(active==='mic'){
    const rows=query({cohort:'microphones',phase:'current',criterion:s.tolerance,condition:''});
    rows.forEach(r=>series(r.seconds+' seconds',r));
    title='Longer clips reveal more of the pattern';
    unit='88 microphone recordings · '+(s.tolerance==='day file'?'Correct day file':'Within '+s.tolerance)+' · 28-day search';
    const a=rows.find(r=>r.seconds===60),b=rows.find(r=>r.seconds===120);
    take='At one minute, '+count(a)+' met the target. At two minutes, '+b.agree+' did. These research recordings contain electrical hum by design.';
    outline='Each row reuses the start of the same 88 microphone recordings across nine days. A separate voltage signal supplied the day and offset. More audio can also introduce changes in the room or recorder.';
    kind='day file';
  } else if(active==='crowd'){
    const rows=query({cohort:'mixtures',seconds:s.seconds});
    for(const r of rows)series(({'unmixed':'Original recording','-6 dB':'Quieter crowd  −6 dB','0 dB':'Equal levels  0 dB','6 dB':'Louder crowd  +6 dB'})[r.condition],r);
    title='Can the hum survive a crowd?';
    unit='Controlled mixes · Within 5 seconds · 28-day search';
    take='At equal levels, Chronos found the time for '+count(rows[2])+' recordings. These software mixes cannot predict how a particular phone will filter a noisy room.';
    outline='Each of the 88 original recordings was mixed with one of three real soundscapes. The decibels compare the average power of the two recordings, including all sounds in each. The hum itself can be far quieter. The same background and excerpt were used at every level.';
    kind='day file';
  } else {
    const rows=query({cohort:s.camera,phase:'current',mode:s.source});
    for(const r of rows)series(r.seconds+' seconds',r);
    title='Short excerpts under study lights';
    unit='Within 5 seconds · Five-day Korean archive · Latest retest';
    const n=rows.find(r=>r.seconds===15);
    take='At 15 seconds, '+count(n)+' excerpts agreed with the label. '+(s.camera==='kr_phones'?'All excerpts come from just four stationary phone videos.':'All excerpts come from six other study cameras.')+' Results at different lengths overlap.';
    outline='Each duration starts two seconds into the original and uses consecutive windows. Each row uses the same scene repeatedly. Both the lighting and the small search archive make this an easier task than most casual videos.';
    kind='day';
  }
  set('chart-title',title);set('unit',unit);
  $('columns').replaceChildren();
  for(const [label,r] of items)row(label,r);
  const totals=combine(items.map(pair=>pair[1]));
  const falseCount=totals.after_exclusion;
  set('takeaway',take);
  set('outline',outline);
  const wrong=totals.disagree;
  const found=wrong===0?'all issued estimates met the target.':wrong+' '+(wrong===1?'estimate fell':'estimates fell')+' outside the target.';
  const summary=wrong+totals.agree?found:'all estimates were withheld.';
  set('removed','Chronos issued '+falseCount+' '+(falseCount===1?'reading':'readings')+' in '+totals.exclusion_trials+' tests without the labeled '+kind+'. With the reference present, '+summary+(active==='field'?'':' Repeated trials share recordings.'));
}
function switchTo(next){
  active=next;
  document.querySelectorAll('#groups button').forEach(button=>button.setAttribute('aria-pressed',String(button.dataset.panel===next)));
  $('settings').replaceChildren();
  if(next==='field'){
    picker('scope','Search',[['eu','All grids'],['known','Known grid']]);
    picker('mode','Track',channels);
  }
  if(next==='mic')picker('tolerance','Target',[['5 s','Within 5 s'],['10 s','Within 10 s'],['day file','Same day']]);
  if(next==='crowd')picker('seconds','Excerpt',[[60,'60 seconds'],[90,'90 seconds'],[120,'120 seconds']]);
  if(next==='phone'){
    picker('camera','Source',[['kr_phones','Four phones'],['kr_other','Six other cameras']]);
    picker('source','Track',channels);
  }
  chart();
}
function table(){
  const table=el('table'),caption=el('caption','Matching grid and month using Auto across Europe. Each fraction includes withheld results in the denominator.','caption');
  const head=el('thead'),body=el('tbody'),top=el('tr');
  for(const title of ['Recording group','First run','Retest']){
    const h=el('th',title);h.scope='col';top.append(h);
  }
  head.append(top);table.append(caption,head,body);
  const groups=[
    ['Everyday iPhone videos',['everyday']],['Earlier iPhone videos',['commons']],
    ['Phone soundscapes',['aporee']],['Fixed cameras',['vigo']],
    ['Walking · first group',['handheld','outdoor']],['Walking · development',['motiondev']],
    ['Indoor phones · first group',['vision']],['Indoor phones · development',['visiondev']],
    ['Indoor phones · later group',['visionextra']]
  ];
  for(const [title,cohorts] of groups){
    const tr=el('tr'),h=el('th',title);h.scope='row';tr.append(h);
    for(const phase of ['initial','current']){
      const rows=cohorts.flatMap(cohort=>query({cohort,phase,mode:'auto',condition:'eu'}));
      const r=combine(rows);
      tr.append(el('td',r.total?(r.agree+' / '+r.total):'—'));
    }
    body.append(tr);
  }
  $('field-table').append(table);
  const cuts=el('table'),columns=el('tr'),labels=el('thead'),samples=el('tbody');
  for(const name of ['Length','iPhone video','Phone audio','Fixed camera']){
    const h=el('th',name);h.scope='col';columns.append(h);
  }
  labels.append(columns);
  cuts.append(el('caption','Matching grid and month using Auto across Europe.','caption'),labels,samples);
  for(const seconds of [15,30,45,60,90,120]){
    const tr=el('tr'),h=el('th',seconds+' s');h.scope='row';tr.append(h);
    for(const groups of [['everyday','commons'],['aporee'],['vigo']]){
      const r=combine(groups.flatMap(cohort=>query({cohort,phase:'duration',mode:'auto',seconds})));
      tr.append(el('td',r.total?(r.agree+' / '+r.total):'—'));
    }
    samples.append(tr);
  }
  $('short-field').append(cuts);
  const none=query({cohort:'no_hum',phase:'current',condition:''});
  set('nohum','The final microphone check also used ten recordings labeled as having no hum. Across '+sum(none,'total')+' overlapping excerpts, Chronos issued '+sum(none,'disagree')+' estimates.');
  const us=query({cohort:'north_america',seconds:'primary'})[0];
  if(us)set('gauge','In a separate North American test, '+us.agree+' of '+us.total+' recordings matched the labeled day. Five clips supplied three minutes and one lasted 121 seconds. The grid readings cover parts of March to May 2026. Timing is approximate to the minute.');
}
function art(){
  // Abstract marks only. The comparison above is drawn from actual counts.
  for(const [i,name] of ['room-art','light-art'].entries()){
    const paths=[];
    for(let n=0;n<118;n++){
      const x=n*4+1.5;
      const amp=i?(.7+.3*Math.cos(.15*n))*(.5+.5*Math.sin(.85*n+.18*Math.sin(n*.08))):Math.pow(.5+.5*Math.sin(.38*n)*Math.cos(.1*n),2)*(.6+.4*Math.cos(1.7*n))+.09;
      const h=2+amp*22;
      paths.push('<path d="M'+x+' '+(28-h).toFixed(2)+'v'+(2*h).toFixed(2)+'"/>');
    }
    const svg='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 472 56" preserveAspectRatio="none" stroke="'+(i?'#dd5725':'#1a8b6a')+'" stroke-linecap="round" stroke-width="2.1">'+paths.join('')+'</svg>';
    const img=el('img');img.alt='';img.src='data:image/svg+xml;charset=utf-8,'+encodeURIComponent(svg);
    $(name).append(img);
  }
}
async function initialize(){
  const embedded=$('bench-data');
  const json=embedded?JSON.parse(embedded.textContent):await (await fetch('/benchmarks.json')).json();
  data=json.rows;
  if(embedded){
    const csv=$('bench-csv').textContent;
    $('download').href=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));
  }
  set('fingerprint','Archive SHA-256 · '+json.volume_sha256);
  const buttons=Array.from(document.querySelectorAll('#groups button'));
  function fromLink(){
    const b=buttons.find(button=>button.dataset.panel===location.hash.slice(1));
    switchTo(b?b.dataset.panel:'field');
  }
  for(const b of buttons)b.onclick=()=>{
    if(b.dataset.panel!==active)location.hash=b.dataset.panel;
  };
  window.addEventListener('hashchange',fromLink);
  table();art();fromLink();
  $('explorer').hidden=false;
  $('pending').hidden=true;
}
initialize().catch(()=>{
  set('pending','The comparison could not load. Download the counts below for the full table.');
});
})();
