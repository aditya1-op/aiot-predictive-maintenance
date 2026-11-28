'use strict';
const $ = id => document.getElementById(id);
let fleet, selected, timer, busy = false, detailVersion = 0, ticketAsset;
const text = (id, value) => { $(id).textContent = value; };
async function api(path, method='GET', body) {
  const response = await fetch('/api/' + path, {method, headers: method === 'GET' ? {} : {'Content-Type':'application/json'}, body: body === undefined ? undefined : JSON.stringify(body)});
  if (!response.ok) { let message = `Request failed (${response.status})`; try { message = (await response.json()).error || message; } catch {} throw new Error(message); }
  return response.json();
}
function fail(error) { $('error').hidden=false; text('error',error.message); stop(); }
function badge(status) { const el=document.createElement('span'); el.className='badge '+status; el.textContent=status.replace('_',' '); return el; }
function draw(cycles, values) {
  const svg=$('chart'), ns='http://www.w3.org/2000/svg'; svg.replaceChildren();
  const add=(tag,attrs,content)=>{const el=document.createElementNS(ns,tag); for(const [k,v] of Object.entries(attrs))el.setAttribute(k,v); if(content!==undefined)el.textContent=content;svg.append(el);return el;};
  const y=v=>140-v/125*125, x=i=>35+i/Math.max(1,values.length-1)*380;
  [0,30,75,125].forEach(v=>{add('line',{x1:35,x2:415,y1:y(v),y2:y(v),class:'chart-grid'});add('text',{x:2,y:y(v)+4,class:'chart-text'},v);});
  const points=values.map((v,i)=>`${x(i)},${y(v)}`).join(' ');
  add('polygon',{points:`35,140 ${points} ${x(values.length-1)},140`,class:'chart-area'});
  add('polyline',{points,class:'chart-path'});
  add('circle',{cx:x(values.length-1),cy:y(values.at(-1)),r:4,class:'chart-point'});
  add('text',{x:35,y:162,class:'chart-text'},'Cycle '+cycles[0]);
  add('text',{x:415,y:162,'text-anchor':'end',class:'chart-text'},'Cycle '+cycles.at(-1));
}
function renderRows() {
  const rows=fleet.assets.filter(a=>(a.name+' '+a.code).toLowerCase().includes($('search').value.toLowerCase()) && ($('filter').value==='all'||a.status===$('filter').value));
  $('assets').replaceChildren();
  for(const a of rows){
    const tr=document.createElement('tr');tr.className=a.id===selected?'selected':'';
    const cell=document.createElement('td'), button=document.createElement('button');button.className='row-button';button.setAttribute('aria-label','Inspect '+a.name);button.setAttribute('aria-pressed',String(a.id===selected));
    const name=document.createElement('strong'),code=document.createElement('small');name.textContent=a.name;code.textContent=a.code;button.append(name,code);button.onclick=()=>{selected=a.id;renderRows();renderDetail().catch(fail);};cell.append(button);tr.append(cell);
    const state=document.createElement('td');state.append(badge(a.status));tr.append(state);
    for(const value of [a.rul.toFixed(1),a.ended?'Replay ended':a.cycle]){const td=document.createElement('td');td.textContent=value;tr.append(td);}$('assets').append(tr);
  }
  if(!rows.length){const tr=document.createElement('tr'),td=document.createElement('td');td.colSpan=4;td.textContent='No machines match these filters.';tr.append(td);$('assets').append(tr);}
}
async function renderDetail() {
  const version=++detailVersion, a=fleet.assets.find(a=>a.id===selected);
  text('selected-code',a.code+' / CYCLE '+a.cycle);text('selected-name',a.name);text('selected-status',a.status);$('selected-status').className='badge '+a.status;
  text('rul',a.rul.toFixed(1));text('temperature',a.sensors.temperature.toFixed(1));text('vibration',a.sensors.vibration.toFixed(2));
  const active=fleet.tickets.some(t=>t.asset_id===selected && t.status!=='completed');$('inspect').disabled=active;text('inspect',active?'Active inspection ticket exists':'+ Create inspection ticket');
  const detail=await api('assets/'+a.id);if(version===detailVersion)draw(detail.cycles,detail.predictions);
}
function renderTickets() {
  $('tickets').replaceChildren();
  if(!fleet.tickets.length){const empty=document.createElement('div');empty.className='empty';empty.textContent='No work orders yet. Select a machine and create its first inspection ticket.';$('tickets').append(empty);return;}
  for(const t of fleet.tickets){
    const row=document.createElement('div');row.className='ticket';const body=document.createElement('div'),title=document.createElement('strong'),sub=document.createElement('small');title.textContent=t.title;sub.textContent=`WO-${String(t.id).padStart(3,'0')} · ${fleet.assets.find(a=>a.id===t.asset_id).code} · ${t.assignee || 'Unassigned'} · ${new Date(t.created_at).toLocaleDateString()}`;body.append(title,sub);row.append(body,badge(t.status));
    if(t.status!=='completed'){const button=document.createElement('button');button.textContent=t.status==='open'?'Start work':'Complete';button.onclick=()=>action(async()=>{await api('tickets/'+t.id,'PATCH',{status:t.status==='open'?'in_progress':'completed'});});row.append(button);}$('tickets').append(row);
  }
}
async function refresh(){fleet=await api('fleet'); selected ??= fleet.assets.find(a=>a.status==='critical')?.id ?? fleet.assets[0].id;text('count',fleet.assets.length);text('attention',fleet.assets.filter(a=>a.status!=='normal').length);text('critical',fleet.assets.filter(a=>a.status==='critical').length);text('orders',fleet.tickets.filter(t=>t.status!=='completed').length);text('model-name',fleet.model.name);text('rmse',fleet.model.test_rmse.toFixed(2)+' cycles');text('version',fleet.model.version);renderRows();renderTickets();await renderDetail();if(fleet.assets.every(a=>a.ended)){stop();text('replay-label','Replay complete · reset to explore again');}}
async function action(fn){if(busy)return;busy=true;['step','reset','play'].forEach(id=>$(id).disabled=true);$('error').hidden=true;try{await fn();await refresh();}catch(e){fail(e);}finally{busy=false;['step','reset','play'].forEach(id=>$(id).disabled=false);}}
function stop(){clearInterval(timer);timer=null;text('play','▶ Start replay');text('replay-label','Paused · replay advances every 2 seconds');}
$('play').onclick=()=>{if(timer){stop();return;}text('play','Ⅱ Pause replay');text('replay-label','Running · +5 cycles every 2 seconds');timer=setInterval(()=>action(()=>api('replay/step','POST',{})),2000);};
$('step').onclick=()=>action(()=>api('replay/step','POST',{}));
$('reset').onclick=()=>{stop();action(()=>api('replay/reset','POST',{}));};
$('search').oninput=renderRows;$('filter').onchange=renderRows;
$('inspect').onclick=()=>{stop();ticketAsset=selected;text('dialog-title','Inspect '+fleet.assets.find(a=>a.id===ticketAsset).name);text('form-error','');$('ticket-dialog').showModal();};
$('cancel').onclick=()=>$('ticket-dialog').close();
$('ticket-form').onsubmit=async e=>{e.preventDefault();const button=e.submitter;button.disabled=true;const values=new FormData(e.target);try{await api('tickets','POST',{asset_id:ticketAsset,title:values.get('title'),assignee:values.get('assignee')});$('ticket-dialog').close();await refresh();}catch(error){text('form-error',error.message);}finally{button.disabled=false;}};
refresh().catch(fail);
