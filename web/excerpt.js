/* Read ordinary unfragmented MP4/MOV excerpts using only the file selected by
 * the operator. File.slice preserves the original bytes. Keep container tables,
 * probe data and whole chunks around a seek point. Never re-encode or re-time
 * samples. Unsupported layouts use the ordinary local transfer. */
'use strict';
const ChronosExcerpt = (() => {
  const MiB=1024**2, maxFile=128*1024**3, maxTable=24*MiB;
  const check=value=>{if(!value)throw Error('Use full input');};
  const u32=(v,k)=>v.getUint32(k);
  function u64(v,k) {
    const n=Number(v.getBigUint64(k));
    check(Number.isSafeInteger(n));
    return n;
  }
  const bytes=(v,k,n)=>new DataView(v.buffer,v.byteOffset+k,n);
  const read=async(blob,a,b)=>new DataView(await blob.slice(a,b).arrayBuffer());
  function header(v,k,left) {
    const type=String.fromCharCode(v.getUint8(k+4),v.getUint8(k+5),v.getUint8(k+6),v.getUint8(k+7));
    const size=u32(v,k), skip=size===1?16:8;
    const length=size===1?u64(v,k+8):size||left;
    check(length>=skip&&length<=left);
    return {type,length,skip};
  }
  function boxes(v) {
    const out=new Map();
    for(let i=0,n=0;i<v.byteLength;) {
      const {type,length,skip}=header(v,i,v.byteLength-i);
      check(++n<=128);
      if(!out.has(type))out.set(type,[]);
      out.get(type).push(bytes(v,i+skip,length-skip));
      i+=length;
    }
    return out;
  }
  function one(map,key) {
    const items=map.get(key);
    check(items?.length===1);
    return items[0];
  }
  function count(table,step,start=8) {
    const n=u32(table,start-4);
    check(n>0&&n<=2500000&&start+n*step<=table.byteLength);
    return n;
  }
  function track(trak,offset,seconds,mdat,master) {
    const root=boxes(trak), media=boxes(one(root,'mdia'));
    const handler=u32(one(media,'hdlr'),8);
    if(handler!==0x76696465&&handler!==0x736f756e)return null; // vide, soun
    const clock=one(media,'mdhd'), scale=u32(clock,clock.getUint8(0)===1?20:12);
    check(scale>0);
    // Allow a simple encoder delay. Complex edit lists and long timing
    // offsets need the complete source, including discontinuities.
    if(root.has('edts')) {
      const edits=one(boxes(one(root,'edts')),'elst');
      const v1=edits.getUint8(0)===1;
      const step=v1?20:12, n=count(edits,step), k=(n-1)*step;
      check(n<=2);
      if(n===2) {
        // Phone audio sometimes begins with a very short empty edit.
        check((v1?edits.getBigInt64(16)===-1n:edits.getInt32(12)===-1));
        check((v1?u64(edits,8):u32(edits,8))<=master);
      }
      const shift=v1?u64(edits,k+16):u32(edits,k+12);
      check(shift<=scale&&u32(edits,k+(v1?24:16))===65536);
    }
    const tables=boxes(one(boxes(one(media,'minf')),'stbl'));
    if(tables.has('ctts')) {
      const c=one(tables,'ctts'), n=count(c,8);
      for(let j=0;j<n;j++)check(Math.abs(c.getInt32(12+j*8))<=scale);
    }
    // Query decode-time intervals generously on both sides to cover frame
    // reordering, decoder look-ahead and the container's own pre-roll.
    const ticks=one(tables,'stts'), runs=count(ticks,8);
    const begin=Math.max(0,offset-6)*scale, end=(offset+seconds+5)*scale;
    let first=0, stop=0, total=0, time=0;
    for(let j=0;j<runs;j++) {
      const n=u32(ticks,8+j*8), dt=u32(ticks,12+j*8);
      check(n&&dt&&Number.isSafeInteger(time+n*dt));
      first+=Math.min(n,Math.max(0,Math.floor((begin-time)/dt)));
      stop+=Math.min(n,Math.max(0,Math.ceil((end-time)/dt)));
      total+=n;time+=n*dt;
    }
    check(first<stop&&total<=6000000);
    if(tables.has('stss')) {
      const sync=one(tables,'stss'), n=count(sync,4);
      let before=0;
      for(let j=0;j<n;j++) {
        const sample=u32(sync,8+4*j)-1;
        if(sample<=first)before=sample;
      }
      first=before;
    } else if(handler===0x76696465) {
      // The tables cannot rule out a missing sync index. Keep the prefix.
      first=0;
    }
    const sizes=one(tables,'stsz'), fixed=u32(sizes,4);
    check(count(sizes,fixed?0:4,12)===total);
    const positions=one(tables,tables.has('co64')?'co64':'stco');
    const wide=tables.has('co64'), chunks=count(positions,wide?8:4);
    const entries=one(tables,'stsc'), switches=count(entries,12);
    check(u32(entries,8)===1);
    let change=0, sample=0, a=Infinity, b=-1;
    for(let i=1;i<=chunks&&sample<stop;i++) {
      if(change+1<switches&&u32(entries,8+(change+1)*12)===i)change++;
      const n=u32(entries,12+change*12);
      check(n>0&&sample+n<=total);
      if(sample+n>first) {
        const pos=wide?u64(positions,8+(i-1)*8):u32(positions,8+(i-1)*4);
        let size=fixed*n;
        if(!fixed)for(let f=sample;f<sample+n;f++)size+=u32(sizes,12+4*f);
        check(pos>=mdat[0]&&pos+size<=mdat[1]&&size>0);
        a=Math.min(a,pos);b=Math.max(b,pos+size);
      }
      sample+=n;
    }
    check(sample>=stop&&a<b);
    return [a,b];
  }
  function merge(ranges) {
    const out=[];
    for(const [a,b] of ranges.sort((x,y)=>x[0]-y[0])) {
      const prev=out.at(-1);
      if(prev&&a<=prev[1]+65536)prev[1]=Math.max(prev[1],b);
      else out.push([a,b]);
    }
    return out;
  }
  async function movieTable(file) {
    let mdat=null, meta=null;
    for(let i=0,n=0;i<file.size;) {
      check(++n<=48);
      const h=await read(file,i,i+16);
      const {type,length,skip}=header(h,0,file.size-i);
      if(type==='mdat') {
        check(!mdat);
        mdat=[i+skip,i+length];
      } else if(type==='moov') {
        check(!meta&&length<=maxTable);
        meta=await read(file,i+skip,i+length);
      } else check(type!=='moof'&&type!=='sidx');
      i+=length;
    }
    check(meta&&mdat&&file.size-mdat[1]+mdat[0]<96*MiB);
    const table=boxes(meta), tracks=table.get('trak');
    check(!table.has('mvex')&&tracks?.length&&tracks.length<=12);
    const mv=one(table,'mvhd'), master=u32(mv,mv.getUint8(0)===1?20:12);
    return {tracks,master,mdat,mv};
  }
  async function movie(file,offset,seconds) {
    const {tracks,master,mdat}=await movieTable(file);
    const windows=tracks.map(t=>track(t,offset,seconds,mdat,master)).filter(Boolean);
    check(windows.length);
    // Keep probes at the beginning and the end, and all non-media boxes.
    return merge([[0,Math.min(file.size,mdat[0]+2*MiB)],
                  [Math.max(0,mdat[1]-512*1024),file.size],...windows]);
  }
  async function waveTable(file) {
    const header=await read(file,0,Math.min(file.size,MiB));
    check(u32(header,0)===0x52494646&&u32(header,8)===0x57415645); // RIFF WAVE
    let rate=0;
    for(let i=12;i<header.byteLength-8;) {
      const tag=u32(header,i), size=header.getUint32(i+4,true);
      if(tag===0x666d7420) {
        check([1,3].includes(header.getUint16(i+8,true))&&size>=16);
        rate=header.getUint32(i+16,true);
      }
      if(tag===0x64617461) {
        check(rate>0&&size&&i+8+size<=file.size);
        const a=i+8, b=a+size;
        return {a,b,rate};
      }
      i+=8+size+(size&1);
    }
    throw Error('Use full input');
  }
  async function wave(file,offset,seconds) {
    const {a,b,rate}=await waveTable(file);
    return merge([[0,Math.min(file.size,a+MiB)],
                  [Math.min(b,a+Math.max(0,offset-3)*rate),Math.min(b,a+(offset+seconds+3)*rate)],
                  [Math.max(0,b-65536),file.size]]);
  }
  // Read only track types and elapsed time. The recording date is never
  // requested. This summary stays in the page and cannot affect ranking.
  async function probe(file) {
    if(file.size<16||file.size>maxFile)return null;
    try {
      const start=await read(file,0,16), magic=u32(start,0);
      if(magic===0x52494646&&u32(start,8)===0x57415645) {
        const {a,b,rate}=await waveTable(file);
        return {audio:true,video:false,duration:(b-a)/rate};
      }
      if([0x66747970,0x6d6f6f76,0x6d646174,0x77696465,0x66726565].includes(u32(start,4))) {
        const {mv,master,tracks}=await movieTable(file);
        const ticks=mv.getUint8(0)===1?u64(mv,24):u32(mv,16);
        const kinds=tracks.map(t=>u32(one(boxes(one(boxes(t),'mdia')),'hdlr'),8));
        const audio=kinds.includes(0x736f756e),video=kinds.includes(0x76696465);
        const duration=ticks/master;
        check((audio||video)&&duration>0&&duration<7*86400);
        return {audio,video,duration,movie:video};
      }
      // Only ask the browser for the running time of known binary audio.
      // Do not open arbitrary file URIs or playlists.
      const mime=(magic>>>8)===0x494433||(magic>>>20)===0xfff?'audio/mpeg':
        magic===0x664c6143?'audio/flac':
        magic===0x464f524d&&[0x41494646,0x41494643].includes(u32(start,8))?'audio/aiff':null;
      if(mime)return await new Promise(resolve=>{
        const el=document.createElement('audio');
        const url=URL.createObjectURL(file.slice(0,file.size,mime));
        const done=()=>{
          clearTimeout(timer);
          const d=el.duration;
          el.onloadedmetadata=el.onerror=null;
          el.removeAttribute('src');el.load();URL.revokeObjectURL(url);
          resolve(Number.isFinite(d)&&d>0?{audio:true,video:false,duration:d}:null);
        };
        const timer=setTimeout(done,4500);
        el.onloadedmetadata=el.onerror=done;
        el.muted=true;el.preload='metadata';el.src=url;
      });
    } catch { /* Leave identification of other inputs to the decoder. */ }
    return null;
  }
  async function prepare(file,{offset,seconds},limit) {
    if(file.size>maxFile||file.size<Math.min(32*MiB,limit))return {body:file};
    try {
      const wav=(await read(file,0,4)).getUint32(0)===0x52494646;
      const ranges=await (wav?wave:movie)(file,offset,seconds);
      check(ranges.length>=2&&ranges.length<=16&&ranges.every(([a,b])=>b>a));
      const body=new Blob(ranges.map(([a,b])=>file.slice(a,b)));
      if(body.size<file.size*.94||body.size<=limit&&file.size>limit)return {body,ranges};
    } catch { /* Standard upload handles other formats, including WebM. */ }
    return {body:file};
  }
  return {prepare,probe};
})();
if(typeof module!=='undefined')module.exports=ChronosExcerpt;
