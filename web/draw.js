'use strict';
const ChronosDraw = (() => {
  const tau = 2 * Math.PI;
  const $ = id => document.getElementById(id);
  const scope = $('scope'), chart = $('chart'), tip = $('chart-tip');
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)');
  let state = 'idle', meter = 0, currentPlot = null, focusIndex = null;
  let raf = 0, last = 0, coords;

  function surface(el) {
    const {width:w, height:h} = el.getBoundingClientRect();
    if (!w || !h) return null;
    const dpr = Math.min(3, window.devicePixelRatio || 1);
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
  function cursor(c,x,y,h) {
    line(c,x,0,x,h,'rgba(249,231,201,.33)');
    c.fillStyle='#ffae82';
    c.beginPath();c.moveTo(x-3.5,0);c.lineTo(x+3.5,0);c.lineTo(x,5);c.fill();
    dot(c,x,y,5.25,'rgba(255,132,73,.23)');
    dot(c,x,y,2.7,'#fff0d9');
  }

  // This is an illustration of the two channels. Only the result graph
  // draws measured values. Keep the standby screen still on idle devices.
  function standby(now=0) {
    const s = surface(scope);
    if (!s) return;
    const {c,w,h} = s;
    const y0 = h*.565;
    const unit = w < 480 ? 31 : 37;
    const drift = state === 'working' && !reduce.matches ? now*.00052 : 0;
    for (let x=w/2-Math.ceil(w/2/unit)*unit;x<w;x+=unit) {
      line(c,x,0,x,h,'rgba(167,213,198,.070)');
      for(let y=y0%unit;y<h;y+=unit)dot(c,x,y,.95,'rgba(193,225,212,.165)');
    }
    for (let y=y0%unit; y<h; y+=unit) line(c,0,y,w,y,'rgba(167,213,198,.070)');
    line(c,0,y0,w,y0,'rgba(168,222,202,.13)');
    for(let x=w/2-Math.ceil(w/2/unit)*unit;x<w;x+=unit/5) {
      const l = Math.abs(Math.round((x-w/2)*5/unit))%5 ? 2 : 4.5;
      line(c,x,y0-l,x,y0+l,'rgba(206,232,224,.19)');
    }
    const glow=c.createRadialGradient(.5*w,y0,10,.5*w,y0,.5*w);
    glow.addColorStop(0,'rgba(68,142,113,.14)');glow.addColorStop(1,'rgba(47,103,84,0)');
    c.fillStyle=glow;c.fillRect(0,0,w,h);
    const bump=(u,m,s)=>Math.exp(-((u-m)**2)/(2*s*s));
    const wave=(u,band,r)=>{
      const a=band===0 ? 1 : -1;
      const shape=.045+.18*bump(u,.18,.044)+.32*bump(u,.315,.058)+
        .93*bump(u,.525,.073)+.37*bump(u,.702,.037)+.15*bump(u,.825,.055);
      const envelope=shape*(1+.095*Math.sin(13*u+band));
      const f=6.5*u+.53*Math.sin(4.4*u)+.175*Math.sin(18*u+.36)+.035*Math.sin(u*48);
      const angle=tau*f+band*2.15+drift+r*(1.6+1.15*Math.sin(14*u+band));
      const z= Math.sin(angle)+.26*Math.sin(1.84*angle+.1*u*40+2*band)
             +.09*Math.sin(3.75*angle+drift)+.047*Math.sin(5.43*angle);
      return y0+h*.266*envelope*z*(1-.46*r)+h*.024*a*Math.sin(u*28-3*r+band+drift);
    };
    c.lineJoin='round';
    for (let band of [1,0]) {
      const rgb = band===0 ? '255,128,73' : '100,220,193';
      for(let k=18;k>=0;k--) {
        const r=k/18;
        c.beginPath();
        for(let x=-1; x<=w+1; x+=.86) {
          const y=wave(x/w,band,r);
          x<0 ? c.moveTo(x,y) : c.lineTo(x,y);
        }
        c.strokeStyle='rgba('+rgb+','+(k===0?.97:.075+(1-r)*.18)+')';
        c.lineWidth=k===0 ? 1.75 : .75;
        c.shadowBlur=k===0 ? 9 : 0;c.shadowColor='rgba('+rgb+',.42)';
        c.stroke();
      }
    }
    c.shadowBlur=0;
    const pos = state==='working' ? Math.min(.985,Math.max(.015,meter)) : .50;
    cursor(c,w*pos,wave(pos,0,0),h);
    const fade=c.createLinearGradient(0,0,0,h);
    fade.addColorStop(0,'rgba(20,28,26,.77)');
    fade.addColorStop(.24,'rgba(20,28,26,0)');fade.addColorStop(.77,'rgba(18,25,23,0)');
    fade.addColorStop(1,'rgba(18,24,23,1)');
    c.fillStyle=fade;c.fillRect(0,0,w,h);
  }

  function tick(now) {
    if (state !== 'working' || reduce.matches || document.hidden) {raf=0;return;}
    if (now-last>66) {standby(now);last=now;}
    raf=requestAnimationFrame(tick);
  }
  function status(mode,progress=0) {
    meter=progress;
    const change=state!==mode;
    state=mode;
    if(change || !raf)standby();
    if(mode==='working' && !reduce.matches && !raf && !document.hidden)raf=requestAnimationFrame(tick);
    if(mode!=='working' && raf) {cancelAnimationFrame(raf);raf=0;}
  }

  const dec=x=>Math.abs(x)<.005?'0.00':(x>0?'+':'')+x.toFixed(2);
  function normalize(values) {
    const mean=values.reduce((a,b)=>a+b,0)/values.length;
    const std=Math.sqrt(values.reduce((a,b)=>a+(b-mean)**2,0)/values.length);
    return values.map(x=>(x-mean)/Math.max(std,1e-5));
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
    const absMax=Math.max(.05,...a.map(Math.abs));
    const low=difference?-absMax:Math.min(...a,...b),high=difference?absMax:Math.max(...a,...b);
    const range=Math.max(.1,high-low), top=high+range*.1, bottom=low-range*.1;
    const left=w<470 ? 43 : 54, right=w-12, up=8, down=h-27;
    const x=i=>left+(right-left)*i/Math.max(1,n-1);
    const y=v=>down-(down-up)*(v-bottom)/(top-bottom);
    coords={left,right,n,x};
    c.font='11px Plex, monospace';c.textBaseline='middle';
    c.fillStyle='#a5b3ac';c.textAlign='right';
    for(let j=0;j<=4;j++) {
      const tick=bottom+(top-bottom)*j/4;
      const yy=y(tick);
      line(c,left,yy,right,yy,'rgba(178,219,207,.13)');
      c.fillText(tick.toFixed(range<.6?2:range<6?1:0).replace(/^-0(\.0+)?$/,'0$1'),left-10,yy);
    }
    if(bottom<0&&top>0)line(c,left,y(0),right,y(0),'rgba(178,219,207,.2)');
    const columns=w<460 ? 3:6;
    for(let j=0;j<=columns;j++){
      const i=Math.round(j*(n-1)/columns);
      line(c,x(i),up,x(i),down,'rgba(178,219,207,.075)');
      c.textAlign=j===0?'left':j===columns?'right':'center';
      c.fillText(Number((plot.start+plot.step*i).toFixed(1))+'s',x(i),h-9);
    }
    function trace(arr,color,dashes,weight) {
      c.lineJoin='round';c.lineCap='round';c.beginPath();c.setLineDash(dashes);
      arr.forEach((v,i)=>i===0?c.moveTo(x(i),y(v)):c.lineTo(x(i),y(v)));
      c.strokeStyle=color;c.lineWidth=weight;c.stroke();c.setLineDash([]);
    }
    trace(a,'#ff8757',[],2.45);
    if(!difference)trace(b,'#81eed5',[6,5],2.1);
    if(focusIndex===null){tip.hidden=true;return;}
    const i=Math.max(0,Math.min(n-1,focusIndex)),px=x(i);
    line(c,px,up,px,down,'rgba(241,245,242,.5)');
    const markers=[[a[i],'#ff8757']];
    if(!difference)markers.push([b[i],'#81eed5']);
    for(const [v,color] of markers) {
      dot(c,px,y(v),4.8,'#111817');dot(c,px,y(v),3.2,color);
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
    focusIndex=Math.round((v-coords.left)/(coords.right-coords.left)*(coords.n-1));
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
  document.addEventListener('visibilitychange',()=>status(state,meter));
  new ResizeObserver(()=>standby()).observe(scope);
  new ResizeObserver(()=>drawChart()).observe(chart);
  document.fonts.ready.then(()=>{standby();drawChart();});
  return {status,showPlot};
})();
