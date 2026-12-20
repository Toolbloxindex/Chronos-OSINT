'use strict';
// Self-contained exports. Build text nodes even for local error messages.
// No session key, media identifier, source path or browser state is copied.
window.ChronosReport=(()=>{
  const style=[
    '*{box-sizing:border-box}body{max-width:880px;margin:0 auto;padding:36px 5%;font:15px/1.55 system-ui,-apple-system,sans-serif;color:#1d1d1b;background:#f8f7f3}',
    'header,footer,.row{display:flex;align-items:baseline;justify-content:space-between;gap:14px;flex-wrap:wrap}',
    'header{padding-bottom:18px;border-bottom:1px solid #1d1d1b;margin-bottom:32px}',
    'header b{display:flex;align-items:center;gap:8px;font:700 26px/1 "Helvetica Neue",Arial,sans-serif;letter-spacing:-1.45px}header img{width:34px;height:31px}',
    '.tag,header span,.mono{font:13px/1.4 ui-monospace,Menlo,monospace}.tag{color:#17604d;letter-spacing:1.2px;text-transform:uppercase}.weak{color:#983812}',
    'h1,h2,p{margin:0}h1{font-size:clamp(30px,5vw,47px);letter-spacing:-.04em;line-height:1.16;margin:9px 0 12px}',
    '.clock{font:25px/1.2 ui-monospace,Menlo,monospace}p,small,footer,header span{color:#504f49}p{margin-top:8px}small,footer{font-size:13px}',
    'h2{font-size:19px;letter-spacing:-.5px;margin:24px 0 6px}dl{margin:18px 0;display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:16px}',
    'dt{font-size:12px;color:#63635e}dd{font-weight:620;font-size:15px;margin:1px 0}.row{align-items:flex-start;border-top:1px solid #d5d4ce;padding:9px 0}.row b{font-weight:600}.row span{max-width:100%;overflow-wrap:anywhere}',
    'figure{margin:24px 0 12px;border-block:1px solid #bfbeb6;padding:18px 0;break-inside:avoid}figcaption{font-size:13px;display:flex;gap:20px;align-items:center;flex-wrap:wrap}figcaption strong{font-size:16px;margin-right:auto}',
    'figcaption span:before{display:inline-block;content:"";width:20px;border-top:3px solid #d23b10;margin-right:7px;vertical-align:middle}figcaption span:last-child:before{border-top:3px dashed #242320}',
    'svg{width:100%;display:block;margin:10px auto}svg text{font:13px ui-monospace,Menlo,monospace;fill:#585750}',
    'section,dl,.row,footer{break-inside:avoid}footer{margin-top:24px;border-top:1px solid #bfbeb6;padding-top:14px}',
    '@media(max-width:500px){body{padding:20px}figure{padding:12px 0}figcaption strong{width:100%}.row{gap:4px}}',
    '@media print{@page{margin:12mm}body{background:white;padding:0;font-size:9.5pt;line-height:1.35}header{margin-bottom:16px;padding-bottom:10px}h1{font-size:25pt;margin:6px 0}.clock{font-size:17pt}dl{margin:13px 0;gap:8px}figure{padding:8px 12px;margin:12px 0}svg{max-height:40mm;margin:4px auto}h2{margin:13px 0 4px;font-size:13pt}.row{padding:4px 0;gap:2px}.mono,header span{font-size:9pt}small,footer{font-size:8.5pt}footer{margin-top:12px;padding-top:10px}*{print-color-adjust:exact}}'
  ].join('\n');

  function normalized(values) {
    const mean=values.reduce((a,b)=>a+b)/values.length;
    const spread=Math.sqrt(values.reduce((a,b)=>a+(b-mean)**2,0)/values.length);
    return values.map(x=>(x-mean)/Math.max(spread,1e-5));
  }

  function curves(row) {
    const {measured,reference}=row.plot;
    return row.relative?[normalized(measured),normalized(reference)]:[measured,reference];
  }
  function csv(row) {
    const [a,b]=curves(row);
    const unit=row.relative?'normalized':'mHz';
    const rows=['elapsed_seconds,measured_'+unit+',reference_'+unit];
    a.forEach((v,i)=>rows.push([(row.plot.start+i*row.plot.step).toFixed(3),v.toFixed(5),b[i].toFixed(5)].join(',')));
    return rows.join('\r\n')+'\r\n';
  }
  function plot(doc,row) {
    const svgNS='http://www.w3.org/2000/svg';
    const tag=(name,attrs,label)=>{
      const el=doc.createElementNS(svgNS,name);
      for(const [k,v] of Object.entries(attrs))el.setAttribute(k,String(v));
      if(label!==undefined)el.textContent=label;
      return el;
    };
    const chart=tag('svg',{viewBox:'0 0 760 208',role:'img','aria-label':'Measured and reference traces against elapsed recording time'});
    const [a,b]=curves(row);
    const {seconds,values}=ChronosDraw.axes(row.plot,a,b,6);
    const time=t=>62+666*seconds.position(t);
    const x=i=>time(row.plot.start+i*row.plot.step);
    const y=v=>167-158*values.position(v);
    for(const v of values.ticks){
      const pos=y(v);
      chart.append(tag('line',{x1:62,x2:728,y1:pos,y2:pos,stroke:v===0?'#aaa89f':'#deddd6'}),
        tag('text',{x:50,y:pos+4,'text-anchor':'end'},String(v)));
    }
    for(const t of seconds.ticks){
      chart.append(tag('text',{x:time(t),y:193,'text-anchor':'middle'},t+'s'));
    }
    const points=arr=>arr.map((v,i)=>x(i).toFixed(2)+','+y(v).toFixed(2)).join(' ');
    chart.append(tag('polyline',{points:points(a),fill:'none',stroke:'#d23b10','stroke-width':2.3}),
                 tag('polyline',{points:points(b),fill:'none',stroke:'#242320','stroke-width':2,'stroke-dasharray':'7 4'}));
    return chart;
  }
  function html(r,ui) {
    const doc=document.implementation.createHTMLDocument('Chronos recording time report');
    doc.documentElement.lang='en';
    const meta=doc.createElement('meta');
    meta.setAttribute('charset','utf-8');doc.head.prepend(meta);
    const viewport=doc.createElement('meta');
    viewport.name='viewport';viewport.content='width=device-width, initial-scale=1';doc.head.append(viewport);
    const put=(parent,name,content,cls)=>{
      const el=doc.createElement(name);
      if(cls)el.className=cls;
      if(content!==undefined)el.textContent=content;
      parent.append(el);
      return el;
    };
    put(doc.head,'style',style);
    const body=doc.body;
    const d=r.decision,ok=d.verdict==='candidate',best=r.channels[d.leading_channel];
    const head=put(body,'header');
    const brand=put(head,'b','Chronos');
    const mark=doc.createElement('img');
    mark.alt='';
    mark.src='data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCA0MCAzNiIgZmlsbD0ibm9uZSI+CiAgPGcgc3Ryb2tlPSIjZGU0MTE1IiBzdHJva2Utd2lkdGg9IjMuMSI+CiAgICA8cGF0aCBkPSJNMzMuMSA4LjgyYTE2IDE2IDAgMSAwIDAgMTguMzYiLz4KICAgIDxwYXRoIGQ9Ik0yOC42IDExLjk4YTEwLjUgMTAuNSAwIDEgMCAwIDEyLjA0Ii8+CiAgICA8cGF0aCBkPSJNMjQuMSAxNS4xM2E1IDUgMCAxIDAgMCA1Ljc0Ii8+CiAgICA8cGF0aCBkPSJNMjAgMThoMTgiLz4KICA8L2c+Cjwvc3ZnPgo=';
    brand.prepend(mark);
    put(head,'span','RECORDING TIME REPORT  /  v'+r.version);
    put(body,'div',ok?'Estimated file start':'Time withheld',ok?'tag':'tag weak');
    put(body,'h1',ok?ui.longDate(d.candidate_start_utc):'Insufficient evidence');
    if(ok){
      put(body,'div',ui.clock(d.candidate_start_utc)+' UTC','clock');
      put(body,'p',d.independent_agreement?'The microphone and camera each ranked this interval first.':'The leading trace passed the signal, fit and separation checks.');
      if(d.clock_note)put(body,'p',d.clock_note,'weak');
    }else{
      put(body,'p',d.reasons.join(' '));
    }
    const example={
      pub:'The Mole Trap pub, recorded by Toby Cottrell. The contributor reported the date. The exact second is unverified.',
      film:'Silent excerpt from the ENF Moving Video Database by Samuel Fernández-Menduiña and Fernando Pérez-González (CC BY 4.0, doi.org/10.5281/zenodo.3549379). Only the picture was used.',
      tone:'Generated example using a British grid record.',
      room:'Example using brightness measurements from a research camera in Spain.'
    };
    if(example[r.media.demo])put(body,'p',example[r.media.demo]);
    const summary=put(body,'dl');
    const fact=(key,value)=>{const entry=put(summary,'div');put(entry,'dt',key);put(entry,'dd',value);};
    fact(ok?'Grid':'Search',ui.grids[ok?d.grid:r.options.grid]);
    if(best)fact('Leading signal',ui.kinds[best.kind]);
    if(best)fact('Measured interval',best.excerpt_start+'–'+(best.excerpt_start+best.seconds)+' s');
    fact('Processing time',r.seconds_spent.total.toFixed(2)+' s');
    if(ok&&best?.plot) {
      const figure=put(body,'figure');
      const cap=put(figure,'figcaption');
      put(cap,'strong','Frequency comparison');
      put(cap,'span','Recording');put(cap,'span','Reference');
      figure.append(plot(doc,best));
      put(figure,'small',(best.relative?'Normalized changes in grid frequency.':'Deviation from '+r.nominal_hz+' Hz in millihertz.')+' The horizontal axis shows seconds from the beginning of the file.');
    }
    const section=put(body,'section');
    put(section,'h2','Signal details');
    for(const k of ['audio','video','both']){
      const m=r.diagnostics[k],channel=r.channels[k],status=r.track_status?.[k];
      if(!m&&!r.skipped[k]&&!channel&&!status)continue;
      const row=put(section,'div',undefined,'row');
      put(row,'b',ui.kinds[k]);
      const desc=((!channel||!ok||!channel.passed)&&status?.detail)||r.skipped[k]||[channel?.method||m?.method,m?.line_hz?m.line_hz+' Hz':'',m?.fps?m.fps.toFixed(2)+' fps':'',
        channel?'Correlation '+channel.checks.correlation.toFixed(3):'No eligible match'].filter(Boolean).join(' · ');
      put(row,'span',[status?.label,desc].filter(Boolean).join(' · '));
    }
    const audit=put(body,'section');
    put(audit,'h2','Archive search');
    const item=(key,value)=>{
      const row=put(audit,'div',undefined,'row');put(row,'span',key);put(row,'span',value,'mono');
    };
    if(ok)item('Matched excerpt begins',ui.stamp(d.matched_excerpt_utc));
    item('Date range (UTC)',(r.options.from||'Earliest')+' to '+(r.options.to||'Latest'));
    if(best){
      item('Eligible starts for this search',ui.number(d.eligible_starts));
      item('Reference spacing',best.reference_step_s+' s');
      if(best.checks.alignment_step_s!=null)item('Finer timing check',best.checks.alignment_step_s+' s');
      if(best.rapid_check)item('Fast hum changes','Half-second detail agrees');
      if(best.checks.area_support!=null)item('Comparison','Distant Nordic station · gaps within grid');
      if(best.regional_carrier_check)item('Regional hum check','Both noise settings support the same interval');
      if(best.distant_carrier_check)item('Distant grid monitors','Both models support this interval using the same recording');
      if(best.checks.rotation_gap!=null)item('Moving camera','Compared local flicker and frequency changes in both halves');
      if(best.multiline_check)item('Microphone harmonics',best.checks.strong_orders+' strong orders with frequency and phase support');
      item('Score gap / required',best.checks.separation.toFixed(3)+' / '+best.required_gap.toFixed(3));
      item('Wider gap / required',best.checks.tail_gap.toFixed(3)+' / '+best.required_tail_gap.toFixed(3));
      put(audit,'small','Score gaps measure how well the leading interval separates from competitors. A high correlation alone can occur by chance.'+(best.corroborated?' Agreement between sound and light reduced the required gaps by '+(best.gap_reduction_pct??30)+'%.':''));
    }
    const credits=r.reference_credits||{};
    const source=ok?credits[d.grid]:null;
    const ack=source?' Grid sources include '+source:credits.gb?' Supported by National Energy SO Open Data.':'';
    put(body,'footer',r.caveat+' Times refer to the current file, which may have been trimmed.'+(d.clock_note?'':' Allow for several seconds of uncertainty or more.')+ack);
    return '<!doctype html>\n'+doc.documentElement.outerHTML;
  }
  function content(format,r,ui) {
    if(format==='html')return html(r,ui);
    if(format==='csv')return csv(r.channels[r.decision.leading_channel]);
    return JSON.stringify(r,null,2);
  }
  function save(format,r,ui) {
    const type={html:'text/html',csv:'text/csv',json:'application/json'}[format];
    const blob=new Blob([content(format,r,ui)],{type:type+';charset=utf-8'});
    const link=document.createElement('a');
    link.href=URL.createObjectURL(blob);
    link.download='Chronos-'+r.decision.verdict+'.'+format;
    link.click();
    setTimeout(()=>URL.revokeObjectURL(link.href),3000);
  }
  return {save};
})();
