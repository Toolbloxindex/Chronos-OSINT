'use strict';
const ChronosDraw = (() => {
  const tau = 2 * Math.PI;
  const $ = id => document.getElementById(id);
  const scope = $('scope'), chart = $('chart'), tip = $('chart-tip');
  let state = 'idle', currentPlot = null, focusIndex = null;
  let coords;

  function surface(el) {
    const {width:w, height:h} = el.getBoundingClientRect();
    if (!w || !h) return null;
    const dpr = Math.min(3, Math.max(el===scope?2:1,window.devicePixelRatio||1));
    const width = Math.round(dpr*w), height = Math.round(dpr*h);
    if (el.width !== width || el.height !== height) {
      el.width = width;
      el.height = height;
    }
    const c = el.getContext('2d');
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, w, h);
    return {c, w, h};
  }
  function line(c,x1,y1,x2,y2,stroke,width=1) {
    c.beginPath();c.moveTo(x1,y1);c.lineTo(x2,y2);
    c.lineWidth=width;c.strokeStyle=stroke;c.stroke();
  }
  function dot(c,x,y,r,color) {
    c.beginPath();c.arc(x,y,r,0,tau);c.fillStyle=color;c.fill();
  }
  // A waterfall of spectra from the bundled tone. This preview never
  // decodes a user's recording or supplies observations to the matcher.
  let spectra=null;
  async function calibration(){
    const response=await fetch('/examples/tone.wav');
    if(!response.ok)return;
    const pcm=new DataView(await response.arrayBuffer());
    if(pcm.byteLength!==44+24*16000*2 || pcm.getUint32(24,true)!==16000)return;
    const rows=57, frames=128, samples=241;
    const window=new Float64Array(frames);
    const coefs=Array.from({length:samples},(_,i)=>2*Math.cos(tau*(30+i)/2000));
    spectra=Array.from({length:rows},(_,j)=>{
      const offset=Math.floor((24*16000-frames*8)*j/(rows-1));
      for(let t=0;t<frames;t++){
        let y=0;
        for(let k=0;k<8;k++)y+=pcm.getInt16(44+2*(offset+t*8+k),true);
        window[t]=y*(1-Math.cos(tau*t/(frames-1)))/(8*65536);
      }
      return coefs.map(k=>{
        let a=0,b=0;
        for(const y of window){const v=y+k*a-b;b=a;a=v;}
        return Math.sqrt(Math.max(0,a*a+b*b-k*a*b));
      });
    });
    standby();
  }
  function standby(){
    if(!spectra||state!=='idle')return;
    const s=surface(scope);
    if(!s)return;
    const {c,w,h}=s, small=w<430;
    const ink='#242320', orange='#df4417', paper='#f8f7f3';
    const pad=small?16:30;
    const width=w-2*pad, length=width*.735, depth=width-length;
    const x=(t,f)=>pad+depth*t+length*f;
    const y=(t,f)=>h*(.86-(small?.39:.43)*t+.017*f);
    const amp=a=>h*(small?.26:.292)*Math.pow(a/1.26,.65);
    c.font=(small?'10':'11')+'px Plex, monospace';
    c.textAlign='center';c.textBaseline='middle';
    c.lineJoin='round';
    for(let i=spectra.length-1;i>=0;i--){
      const t=i/(spectra.length-1), row=spectra[i];
      c.beginPath();
      for(let j=0;j<row.length;j++){
        const f=j/(row.length-1);
        c.lineTo(x(t,f),y(t,f)-amp(row[j]));
      }
      c.lineTo(x(t,1),y(t,1)+2);
      c.lineTo(x(t,0),y(t,0)+2);
      c.fillStyle=paper;c.fill();
      for(const [a,b,color] of [[0,120,ink],[120,220,orange],[220,240,ink]]){
        c.beginPath();
        for(let j=a;j<=b;j++){
          const f=j/240;
          c.lineTo(x(t,f),y(t,f)-amp(row[j]));
        }
        c.strokeStyle=color;
        c.lineWidth=(i===0?1.5:small?.63:.94);
        c.stroke();
      }
    }
    for(const [hz,color] of [[100,ink],[200,orange]]){
      const f=(hz-30)/240, px=x(1,f), py=y(1,f)-amp(spectra.at(-1)[hz-30]);
      const labelY=Math.max(8,py-Math.min(h*.122,24));
      line(c,px,py-4,px,labelY+8,color);
      c.fillStyle=color;c.fillText(hz+' Hz',px,labelY);
    }
    for(let j=0;j<=48;j++){
      const f=j/48;
      line(c,x(0,f),y(0,f)+4,x(0,f),y(0,f)+(j%10===4?10:6),'#807f78',.8);
    }
    if(!small){
      for(const sec of [0,12,24]){
        const t=sec/24;
        c.fillStyle='#565651';c.textAlign='left';
        c.fillText(sec+'s',x(t,1)+6,y(t,1));
      }
    }
  }
  function status(mode){
    if(mode===state)return;
    state=mode;
    if(mode==='idle')standby();
  }
  calibration().catch(()=>{scope.hidden=true;});

  const dec=x=>Math.abs(x)<.005?'0.00':(x>0?'+':'')+x.toFixed(2);
  function normalize(values) {
    const mean=values.reduce((a,b)=>a+b,0)/values.length;
    const std=Math.sqrt(values.reduce((a,b)=>a+(b-mean)**2,0)/values.length);
    return values.map(x=>(x-mean)/Math.max(std,1e-5));
  }
  // Round the bounds, never the observations. The print export shares these
  // scales so an excerpt starting between ticks keeps its actual offset.
  function scale(lo,hi,divisions) {
    const raw=Math.max(.001,hi-lo)/divisions;
    const power=10**Math.floor(Math.log10(raw));
    const step=[1,2,2.5,4,5,10].map(n=>n*power)
      .reduce((a,b)=>Math.abs(a-raw)<Math.abs(b-raw)?a:b);
    const first=Math.floor(lo/step),last=Math.max(first+1,Math.ceil(hi/step));
    const ticks=Array.from({length:last-first+1},(_,i)=>+((first+i)*step).toFixed(6));
    return {ticks,position:v=>(v-first*step)/((last-first)*step)};
  }
  function axes(plot,a,b,columns,difference=false) {
    const peak=Math.max(.05,...a.map(Math.abs));
    const lo=difference?-peak:Math.min(...a,...b);
    const hi=difference?peak:Math.max(...a,...b);
    const pad=Math.max(.01,(hi-lo)*.03);
    const seconds=scale(plot.start,plot.start+(a.length-1)*plot.step,columns);
    const values=scale(lo-pad,hi+pad,5);
    return {seconds,values};
  }
  function drawChart() {
    if (!currentPlot) return;
    const s=surface(chart);
    if(!s)return;
    const {c,w,h}=s, {plot,relative,difference}=currentPlot;
    const observed=relative ? normalize(plot.measured):plot.measured;
    const b=relative ? normalize(plot.reference):plot.reference;
    const a=difference?observed.map((v,i)=>v-b[i]):observed;
    const n=a.length;
    const {seconds,values}=axes(plot,a,b,w<460?3:6,difference);
    const left=w<470 ? 43 : 54, right=w-12, up=10, down=h-27;
    const time=t=>left+(right-left)*seconds.position(t);
    const x=i=>time(plot.start+i*plot.step);
    const y=v=>down-(down-up)*values.position(v);
    coords={left:x(0),right:x(n-1),n};
    c.font='11px Plex, monospace';c.textBaseline='middle';
    c.fillStyle='#54534e';c.textAlign='right';
    for(const tick of values.ticks) {
      const yy=y(tick);
      line(c,left,yy,right,yy,tick===0?'rgba(48,45,36,.36)':'rgba(48,45,36,.13)');
      c.fillText(String(tick),left-10,yy);
    }
    for(const tick of seconds.ticks){
      line(c,time(tick),up,time(tick),down,'rgba(48,45,36,.09)');
      c.textAlign=tick===seconds.ticks[0]?'left':tick===seconds.ticks.at(-1)?'right':'center';
      c.fillText(tick+'s',time(tick),h-9);
    }
    function trace(arr,color,dashes,weight) {
      c.lineJoin='round';c.lineCap='round';c.beginPath();c.setLineDash(dashes);
      arr.forEach((v,i)=>i===0?c.moveTo(x(i),y(v)):c.lineTo(x(i),y(v)));
      c.strokeStyle=color;c.lineWidth=weight;c.stroke();c.setLineDash([]);
    }
    trace(a,'#dc4517',[],2.75);
    if(!difference)trace(b,'#23221f',[5,5],1.6);
    if(focusIndex===null){tip.hidden=true;return;}
    const i=Math.max(0,Math.min(n-1,focusIndex)),px=x(i);
    line(c,px,up,px,down,'rgba(22,22,18,.5)');
    const markers=[[a[i],'#dc4517']];
    if(!difference)markers.push([b[i],'#23221f']);
    for(const [v,color] of markers) {
      dot(c,px,y(v),4.8,'#fff');dot(c,px,y(v),3.2,color);
    }
    const units=relative?' σ':' mHz';
    const value=(plot.start+i*plot.step).toFixed(1)+' s'+(difference?
      '\nDifference  '+dec(a[i])+units:'\nRecording  '+dec(a[i])+units+'\nReference  '+dec(b[i])+units);
    tip.textContent=value;tip.hidden=false;
    const width=tip.offsetWidth;
    tip.style.left=Math.max(0,Math.min(w-width-3,px+width+18<w?px+12:px-width-12))+'px';
    tip.style.top='12px';
    chart.setAttribute('aria-label','Frequency comparison. '+value.replaceAll('\n',', '));
  }
  function showPlot(row,difference=false) {
    currentPlot=row?{...row,difference}:null;focusIndex=null;coords=null;tip.hidden=true;
    chart.setAttribute('aria-label',(difference?'Recording minus reference. ':'Recording and reference. ')+'Use arrow keys to inspect samples.');
    if(row)drawChart();
  }
  chart.addEventListener('pointermove',ev=>{
    if(!coords)return;
    const v=ev.clientX-chart.getBoundingClientRect().left;
    focusIndex=Math.round((v-coords.left)/Math.max(.001,coords.right-coords.left)*(coords.n-1));
    focusIndex=Math.min(coords.n-1,Math.max(0,focusIndex));
    drawChart();
  });
  chart.addEventListener('pointerleave',()=>{focusIndex=null;drawChart();});
  chart.addEventListener('keydown',e=>{
    if(!coords || !['ArrowRight','ArrowLeft','Home','End','Escape'].includes(e.key))return;
    e.preventDefault();
    focusIndex=e.key==='Home'?0:e.key==='End'?coords.n-1:e.key==='Escape'?null:
      Math.max(0,Math.min(coords.n-1,(focusIndex??0)+(e.key==='ArrowRight'?1:-1)));
    drawChart();
  });
  chart.addEventListener('blur',()=>{focusIndex=null;drawChart();});
  new ResizeObserver(()=>standby()).observe(scope);
  new ResizeObserver(()=>drawChart()).observe(chart);
  document.fonts.ready.then(()=>{standby();drawChart();});
  // Peak envelope of the bundled 16-bit mono PCM excerpt. Skip RIFF
  // metadata so each bar covers an equal span of recorded sound.
  function waveform(canvas,buffer){
    const wav=new DataView(buffer);
    let offset=12;
    while(offset+8<=buffer.byteLength&&wav.getUint32(offset)!==0x64617461){
      const length=wav.getUint32(offset+4,true);
      offset+=8+length+(length%2);
    }
    if(offset+8>buffer.byteLength)return;
    const count=Math.floor(Math.min(buffer.byteLength-offset-8,wav.getUint32(offset+4,true))/2);
    const c=canvas.getContext('2d'),n=144,step=canvas.width/n;
    c.fillStyle='#ff784a';
    for(let i=0;i<n;i++){
      let peak=0;
      for(let j=Math.floor(i*count/n);j<Math.floor((i+1)*count/n);j++){
        peak=Math.max(peak,Math.abs(wav.getInt16(offset+8+j*2,true)));
      }
      const h=Math.max(2,canvas.height*Math.sqrt(peak/32768));
      c.fillRect(Math.round(i*step),(canvas.height-h)/2,3,h);
    }
  }
  return {status,showPlot,axes,waveform};
})();
