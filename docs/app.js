"use strict";

const $ = id => document.getElementById(id);
const svgNS = "http://www.w3.org/2000/svg";
const finite = Number.isFinite;
const time = value => typeof value === "string" ? Date.parse(value) : NaN;
const stationRows = new Map();
const modes = ["live", "replay"];
const initial = new URLSearchParams(location.search);
let airports = [], records = [], selected = "", mode = "replay", unit = initial.get("unit") === "F" ? "F" : "C";
let caseIndex = 0, cases = [], revealed = false, regional = true;

function element(tag, text, cls) {
  const item = document.createElement(tag);
  if (text !== undefined) item.textContent = text;
  if (cls) item.className = cls;
  return item;
}
function svg(tag, attrs) {
  const node = document.createElementNS(svgNS, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  return node;
}
function temp(value, asDelta = false) {
  if (!finite(value)) return "—";
  const degrees = unit === "F" ? value * 1.8 + (asDelta ? 0 : 32) : value;
  return degrees.toFixed(1) + "°" + unit;
}
function utc(value, short = false) {
  if (!finite(time(value))) return "Unknown time";
  const date = new Date(value).toISOString();
  return (short ? date.slice(5,10) : date.slice(0,10)) + " " + date.slice(11,16) + " UTC";
}
function safeLink(value) {
  try {
    const u = new URL(value);
    return u.protocol === "https:" && !u.username && !u.password ? u.href : null;
  } catch { return null; }
}
function verifyLock(row) {
  return finite(time(row.locked_at)) && time(row.locked_at) <= time(row.issue);
}
function eligible(row) {
  return row && modes.includes(row.mode) && typeof row.station === "string" &&
    finite(time(row.issue)) && time(row.valid) > time(row.issue) &&
    Math.abs((time(row.valid) - time(row.issue)) / 3600000 - 6) < .02 &&
    (row.mode !== "live" || verifyLock(row));
}
function project(lon, lat) {
  const r = Math.PI / 180, n = (Math.sin(29.5*r) + Math.sin(45.5*r))/2;
  const c = Math.cos(29.5*r)**2 + 2*n*Math.sin(29.5*r);
  const rho = Math.sqrt(c-2*n*Math.sin(lat*r))/n;
  const rho0 = Math.sqrt(c-2*n*Math.sin(38*r))/n;
  const theta = n*(lon+96)*r;
  return [538+1390*rho*Math.sin(theta),336+1390*(rho*Math.cos(theta)-rho0)];
}
function updateMap() {
  const choices = airports.filter(a => stationRows.has(mode + "/" + a.id));
  $("map-count").textContent = choices.length + (choices.length === 1 ? " airport" : " airports");
  const points = choices.filter(a => finite(a.lon) && finite(a.lat)).map(a => ({a, p:project(a.lon,a.lat)}));
  const xs = points.map(v => v.p[0]), ys = points.map(v => v.p[1]);
  let width = 1080, left = 0, top = 0;
  const fit = Math.max(295, (Math.max(...xs) - Math.min(...xs)) * 1.38,
    (Math.max(...ys) - Math.min(...ys)) * 1.38 * 1080 / 680);
  $("extent").hidden = !points.length || fit > 1020;
  if (regional && !$("extent").hidden) {
    width = fit;
    left = Math.min(1080 - fit, Math.max(0, (Math.min(...xs) + Math.max(...xs) - fit)/2));
    top = Math.min(680 - fit*680/1080, Math.max(0, (Math.min(...ys) + Math.max(...ys) - fit*680/1080)/2));
  }
  $("extent").textContent = regional ? "US map" : "Fit stations";
  $("map").setAttribute("viewBox", [left,top,width,width*680/1080].join(" "));
  $("pins").replaceChildren();
  points.sort((one,two) => Number(one.a.id === selected) - Number(two.a.id === selected));
  for (const {a, p} of points) {
    const active = a.id === selected;
    const g = svg("g", {class:active ? "pin on":"pin",role:"button",tabindex:"0","aria-label":"Select "+a.name+" ("+a.id+")",
      "aria-pressed":String(active),transform:"translate("+p.join(" ")+") scale("+width/1080+")"});
    const title = svg("title",{}); title.textContent=a.id+" · "+a.name;
    g.append(title,svg("circle",{r:19,class:"target"}),svg("circle",{r:13,class:"halo"}),svg("circle",{r:active ? 6.5:5.5,class:"dot"}));
    if (active) {
      const right = (p[0]-left)/width < .88;
      const text = svg("text",{x:right?19:-19,y:6,"text-anchor":right?"start":"end"});text.textContent=a.id;g.append(text);
    }
    g.addEventListener("click", () => selectAirport(a.id));
    g.addEventListener("keydown", e => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault();selectAirport(a.id);$("airport").focus(); }
    });
    $("pins").append(g);
  }
}
function scoreboard() {
  const group=records.filter(r=>r.mode===mode);
  $("scoreboard").hidden=!group.length;
  $("score-title").textContent=mode==="live"?"Across the public locks":"Across the replay archive";
  const matched=group.filter(r=>[r.observed_c,r.model_c,r.corrected_c,r.noaa_c].every(finite));
  $("scores").replaceChildren();
  $("score-coverage").textContent=matched.length.toLocaleString()+" of "+group.length.toLocaleString()+
    " cases in this feed have all three forecasts and a verifying thermometer. "+(matched.length?"Average absolute miss, lower is better.":"Scores appear as observations arrive.");
  for (const [name,key] of [["NOAA National Blend","noaa_c"],["Observation model","model_c"],["Corrected forecast","corrected_c"]]) {
    const value=matched.length ? matched.reduce((sum,r)=>sum+Math.abs(r[key]-r.observed_c),0)/matched.length : null;
    const item=element("div");item.append(element("span",name),element("strong",temp(value,true)));$("scores").append(item);
  }
}
function downloadCases() {
  const fields=["station","issue","valid","mode","locked_at","noaa_c","model_c","corrected_c","bust_probability","bust_threshold_c","low_c","high_c","corrected_low_c","corrected_high_c","observed_c","proof_url"];
  const lines=records.filter(r=>r.mode===mode).map(r=>fields.map(k=>r[k]==null?"":String(r[k])).join(","));
  const url=URL.createObjectURL(new Blob([[fields.join(","),...lines].join("\n")+"\n"],{type:"text/csv"}));
  const a=element("a");a.href=url;a.download="skytrace-"+mode+"-six-hour.csv";a.click();setTimeout(()=>URL.revokeObjectURL(url),500);
}
function setURL() {
  const params = new URLSearchParams({mode,unit});
  if (selected) params.set("airport",selected);
  if (cases[caseIndex]) params.set("issue",cases[caseIndex].issue);
  history.replaceState(null,"","?"+params.toString()+location.hash);
}
function selectMode(nextMode, airportId, issue) {
  mode=nextMode;scoreboard();
  for (const m of modes) $("mode-"+m).setAttribute("aria-pressed",String(m === mode));
  const list = airports.filter(a => stationRows.has(mode + "/" + a.id));
  $("airport").replaceChildren();
  if (!list.length) {
    const opt = element("option","No records available");opt.value="";$("airport").append(opt);
  }
  for (const a of list) {
    const option=element("option",a.id+" · "+a.name);option.value=a.id;$("airport").append(option);
  }
  $("airport").disabled=!list.length;
  const newest = records.findLast(row => row.mode === mode);
  const chosen = list.find(a => a.id === airportId) || list.find(a => a.id === newest?.station) || list[0];
  selectAirport(chosen?.id || "",issue);
}
function selectAirport(id, issue) {
  selected=id;$("airport").value = id;
  cases=stationRows.get(mode+"/"+id) || [];
  const found=cases.findIndex(row => time(row.issue) === time(issue));
  caseIndex=found < 0 ? Math.max(0,cases.length-1) : found;
  updateMap();selectCase(caseIndex);
}
function mentionsFront(row) {
  return row.afd && time(row.afd.issued_at)<=time(row.issue) &&
    /\b(?:front|fronts|frontal)\b/i.test(row.afd.excerpt || "");
}
function nextFront() {
  for (let i=1;i<cases.length;i++) {
    const candidate=(caseIndex+i)%cases.length;
    if (mentionsFront(cases[candidate])) return candidate;
  }
  return -1;
}
function selectCase(index) {
  caseIndex=Math.max(0,Math.min(cases.length-1,Number(index)));revealed=false;
  renderCase();setURL();
}
function row(label,value,primary) {
  const r=element("div",undefined,"temp-row"+(primary?" primary":""));
  r.append(element("span",label),element("strong",temp(value)));
  $("table").append(r);
}
function interval(row) {
  const corrected=finite(row.corrected_low_c) && finite(row.corrected_high_c);
  const lo=corrected?row.corrected_low_c:row.low_c,hi=corrected?row.corrected_high_c:row.high_c;
  const label=corrected?"Corrected":"Observation-model";
  const range=$("range-note");range.hidden=!finite(lo)||!finite(hi)||lo>hi;
  if (!range.hidden) range.textContent=label+" interval "+temp(lo)+" to "+temp(hi)+".";
}
function drawConditions(row) {
  const box=$("conditions");box.replaceChildren();
  // Post-issue readings are separated in the feed by receipt time. Leave the verifying
  // thermometer hidden until the reader chooses to reveal it.
  const points=(row.history || []).filter(p => finite(p.temp_c) && finite(time(p.time)) && time(p.time)<time(row.valid)).slice().sort((a,b)=>time(a.time)-time(b.time));
  if (!points.length) return;
  const last=points[points.length-1];
  if (points.length>1 && time(last.time)>time(points[0].time)) {
    const min=Math.min(...points.map(p=>p.temp_c))-.3,max=Math.max(...points.map(p=>p.temp_c))+.3;
    const t0=time(points[0].time),t1=time(last.time);
    const x=t=>3+394*(t-t0)/(t1-t0), y=v=>57-50*(v-min)/(max-min);
    const s=svg("svg",{class:"trace",viewBox:"0 0 400 65",preserveAspectRatio:"none",role:"img","aria-label":"Local temperature observations from "+utc(points[0].time)+" to "+utc(last.time)});
    const d=points.map((p,i)=>(i?"L":"M")+x(time(p.time)).toFixed(2)+","+y(p.temp_c).toFixed(2)).join(" ");
    s.append(svg("path",{d:d+" L397,65 L3,65 Z",fill:"#dce7df"}),svg("path",{d,fill:"none",stroke:"#386357","stroke-width":2.2}));
    const lock=time(row.mode==="live" ? row.locked_at : row.issue);
    const incoming=points.filter(p=>time(p.time)>lock);
    if (incoming.length) {
      const d2=incoming.map((p,i)=>(i?"L":"M")+x(time(p.time)).toFixed(2)+","+y(p.temp_c).toFixed(2)).join(" ");
      s.append(svg("path",{d:d2,stroke:"#b14722","stroke-width":2.5,fill:"none"}));
      for (const p of incoming) s.append(svg("circle",{cx:x(time(p.time)),cy:y(p.temp_c),r:2.3,fill:"#b14722"}));
    }
    if (t0<lock && lock<t1) s.append(svg("line",{x1:x(lock),x2:x(lock),y1:0,y2:65,stroke:"#a34022","stroke-dasharray":"3 3"}));
    box.append(s);
  }
  const incoming=time(last.time)>time(row.mode==="live" ? row.locked_at : row.issue);
  box.append(element("p",(incoming?"Incoming reading ":"Latest input reading ")+temp(last.temp_c)+" at "+utc(last.time)+".","trace-detail"));
  if (incoming) box.append(element("p","Orange marks readings received after the forecast was made.","method-note"));
}
function detail(row) {
  const risk=$("risk"),afd=$("afd");risk.replaceChildren();afd.replaceChildren();
  $("signal-caption").textContent= mode === "live" ? "Forecast locked "+utc(row.locked_at)+"." : "Reconstructed from the historical archive at "+utc(row.issue)+".";
  const prob=$("probability");
  prob.hidden=!(finite(row.bust_probability) && row.bust_probability>=0 && row.bust_probability<=1 && finite(row.bust_threshold_c));
  if (!prob.hidden) {
    const pct=Math.round(row.bust_probability*100);
    $("probability-label").replaceChildren(element("strong",pct+"%"),document.createTextNode(" chance NOAA misses by at least "+temp(row.bust_threshold_c,true)));
    prob.querySelector(".track span").style.width=pct+"%";
  }
  if (finite(row.corrected_c) && finite(row.noaa_c)) {
    const delta=row.corrected_c-row.noaa_c;
    risk.append(element("p",Math.abs(delta)<.05 ? "The corrected call matches NOAA to within 0.1°C." : "The corrected call expects "+temp(Math.abs(delta),true)+(delta>0?" warmer":" cooler")+" than NOAA."));
  }
  if (mode === "live" && safeLink(row.proof_url)) {
    const link=element("a", "Open public lock receipt ↗");link.href=safeLink(row.proof_url);link.rel="noopener";risk.append(link);
  }
  if (row.notes) risk.append(element("p",row.notes,"method-note"));
  drawConditions(row);
  const a=row.afd;
  if (a && finite(time(a.issued_at)) && time(a.issued_at)<=time(row.issue) && (a.excerpt || safeLink(a.url))) {
    afd.append(element("p",(a.office?"NWS "+a.office+" · ":"")+utc(a.issued_at),"sub"));
    if (finite(time(a.posted_at)) && time(a.posted_at)<=time(row.issue)) afd.append(element("p","Public distribution witnessed "+utc(a.posted_at)+".","method-note"));
    if (a.excerpt) afd.append(element("blockquote",a.excerpt));
    if (safeLink(a.url)) {const link=element("a","Read the issued discussion ↗");link.href=safeLink(a.url);link.rel="noopener";afd.append(link);}
  } else afd.append(element("p","No pre-issue forecast discussion is linked to this case.","muted"));
}
function outcome(r) {
  const box=$("outcome"),b=$("reveal");
  const hasTruth=finite(r.observed_c);
  b.disabled=!hasTruth;b.querySelector("b").hidden=!hasTruth;b.setAttribute("aria-expanded",String(revealed));
  b.querySelector("span").textContent=hasTruth?(revealed?"Hide thermometer":"Reveal thermometer"):
    time(r.valid)>Date.now()?"Awaiting the thermometer":"Verifying observation unavailable";
  box.hidden=!revealed||!hasTruth;box.replaceChildren();
  if (box.hidden) return;
  const p=element("p");p.append(element("strong",temp(r.observed_c),"reading-value"),document.createTextNode(" observed at "+utc(r.observed_at || r.valid)+"."));box.append(p);
  if (finite(r.noaa_c) && finite(r.corrected_c)) {
    const gain=Math.abs(r.noaa_c-r.observed_c)-Math.abs(r.corrected_c-r.observed_c);
    const text=Math.abs(gain)<.005 ? "The correction and NOAA tied." : "The correction "+
      (gain>0?"reduced":"increased")+" NOAA’s absolute miss by "+temp(Math.abs(gain),true)+".";
    box.append(element("p",text));
  }
  const competitors=[["NOAA",r.noaa_c],["Observation model",r.model_c],["Corrected forecast",r.corrected_c]].filter(([,v])=>finite(v));
  if (competitors.length) box.append(element("p","Absolute misses · "+competitors.map(([n,v])=>n+" "+temp(Math.abs(v-r.observed_c),true)).join(" / ")+"."));
}
function renderCase() {
  const r=cases[caseIndex],station=airports.find(a=>a.id===selected);
  $("timeline").hidden=!r;$("forecast-body").hidden=!r;$("no-case").hidden=!!r;$("details").hidden=!r;
  $("timeline-label").textContent=mode==="replay"?"Replay timeline":"Live lock history";
  $("station-id").textContent=station?.id||"—";
  $("station-name").textContent=station?.name || "No forecast records";
  if (!r) {
    $("case-state").textContent=mode==="live"?"Live locks":"Archive replay";$("valid").textContent="";
    $("no-case").textContent=mode==="live"?"No six-hour forecast has a published pre-outcome lock in this feed. Open Archive replay to inspect historical forecasts.":"No six-hour archive cases are available in this feed.";return;
  }
  $("case-state").textContent=mode==="live"?"Locked forecast":"Archive replay";
  $("valid").textContent="Valid "+utc(r.valid)+" · +6h";
  $("table").replaceChildren();
  row("NOAA National Blend",r.noaa_c,false);row("Observation model",r.model_c,false);row("Corrected forecast",r.corrected_c,true);
  interval(r);outcome(r);detail(r);
  $("case-index").textContent=(caseIndex+1).toLocaleString()+" of "+cases.length.toLocaleString()+" forecasts";
  $("issued").textContent=utc(r.issue);$("cycle").max=String(cases.length-1);$("cycle").value=String(caseIndex);
  $("cycle").setAttribute("aria-valuetext",utc(r.issue));$("cycle").disabled=cases.length<2;
  $("front").hidden=mode!=="replay" || nextFront()<0;
  $("prev").disabled=caseIndex===0;$("next").disabled=caseIndex===cases.length-1;
}
function displayUnit(newUnit) {
  unit=newUnit;scoreboard();$("celsius").setAttribute("aria-pressed",String(unit==="C"));$("fahrenheit").setAttribute("aria-pressed",String(unit==="F"));
  renderCase();setURL();
}
function loadFeed(feed) {
  if (!Array.isArray(feed.airports) || !Array.isArray(feed.cases)) throw new Error("Malformed forecast feed");
  airports=feed.airports.filter(a => a && typeof a.id==="string" && typeof a.name==="string").sort((a,b)=>a.name.localeCompare(b.name));
  const known=new Set(airports.map(a=>a.id));
  records=feed.cases.filter(r=>eligible(r)&&known.has(r.station)).sort((a,b)=>time(a.issue)-time(b.issue)||a.station.localeCompare(b.station));
  stationRows.clear();
  for (const r of records) {
    const key=r.mode+"/"+r.station;
    if (!stationRows.has(key)) stationRows.set(key,[]);
    stationRows.get(key).push(r);
  }
  $("updated").textContent=finite(time(feed.updated_at))?"Feed updated "+utc(feed.updated_at):"Feed update time unavailable";
  const inferred=location.hostname.endsWith(".github.io") ? "https://github.com/"+location.hostname.split(".")[0]+"/"+location.pathname.split("/").filter(Boolean)[0] : null;
  const url=safeLink(feed.repo_url || inferred);
  if (url) {$("research-link").href=url;$("research-link").hidden=false;}
  const defaultMode=records.some(r=>r.mode==="live")?"live":"replay";
  selectMode(modes.includes(initial.get("mode"))?initial.get("mode"):defaultMode,initial.get("airport"),initial.get("issue"));
  displayUnit(unit);
}
$("download").onclick=downloadCases;
for (const m of modes) $("mode-"+m).onclick=()=>selectMode(m,selected);
$("extent").onclick=()=>{regional=!regional;updateMap();};
$("airport").onchange=e=>selectAirport(e.target.value);
$("reveal").onclick=()=>{revealed=!revealed;outcome(cases[caseIndex]);};
$("front").onclick=()=>{const index=nextFront();if(index>=0) selectCase(index);};
$("prev").onclick=()=>selectCase(caseIndex-1);$("next").onclick=()=>selectCase(caseIndex+1);
$("cycle").oninput=e=>selectCase(e.target.value);
$("celsius").onclick=()=>displayUnit("C");$("fahrenheit").onclick=()=>displayUnit("F");
fetch("data/feed.json",{cache:"no-store"}).then(r=>{if(!r.ok) throw new Error("Unavailable forecast feed");return r.json();}).then(loadFeed).catch(()=>{
  selectMode("replay");$("updated").textContent="Forecast feed unavailable";$("case-state").textContent="Feed unavailable";
  $("no-case").textContent="The forecast feed could not be loaded. Refresh to retry.";
});
