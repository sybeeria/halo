import {measurement, viewport} from "./viewport.js";

const byId = id => document.getElementById(id);
const display = viewport(byId("model"), byId("reset"), byId("in"), byId("out"));
const examples = byId("examples"), spec = byId("spec"), prompt = byId("prompt");
const parameters = byId("parameters"), restore = byId("restore");
let live = false, base, current, revision = 0, timer, inputs = [], loadedIndex = -1;

async function request(path, body) {
  const send = (action,data) => fetch("./"+action, data && {
    method:"POST",headers:{"Content-Type":"application/json","Prefer":"respond-async"},body:JSON.stringify(data)
  });
  let response = await send(path,body), result = await response.json();
  const started = Date.now();
  while (response.status === 202 && result.ticket) {
    if (Date.now()-started > 900000) throw new Error("Request timed out");
    await new Promise(resolve => setTimeout(resolve, Date.now()-started < 12000 ? 650 : 2500));
    response = await send("poll",{ticket:result.ticket});
    result = await response.json();
  }
  if (!response.ok && !result.error) throw new Error("Request failed ("+response.status+")");
  return result;
}

function notice(message = "", state = "", retry = null) {
  byId("status").textContent = message;
  byId("notice").className = state;
  byId("notice").hidden = !message;
  byId("retry").hidden = !retry;
  byId("retry").onclick = retry;
}

function showFeatures(metrics) {
  const bores = metrics?.bores || [], cuts = metrics?.recesses || [];
  const panel = byId("features"), list = byId("feature-list");
  panel.hidden = !bores.length && !cuts.length;
  list.replaceChildren();
  function row(label,center) {
    const item = document.createElement("p"), position = document.createElement("small");
    position.textContent = "Center  " + center.map(measurement).join(", ");
    item.append(label,position);
    list.append(item);
  }
  for (const bore of bores) {
    const kind = bore.through === null ? "Bore" : bore.through ? "Through bore" : "Blind bore";
    row(kind + " · " + bore.axis + " · Ø" + measurement(bore.diameter) + " × " + measurement(bore.depth) + " mm",bore.center);
  }
  for (const cut of cuts) row("Recess · " + cut.axis + " · " + cut.size.map(measurement).join(" × ") + " mm",cut.center);
}

function inspection(result) {
  const checks = result.checks || [];
  const matches = checks.filter(check => check.status === "match").length;
  const differences = checks.filter(check => check.status === "mismatch").length;
  byId("inspection").hidden = false;
  byId("inspect").hidden = false;
  const review = Boolean(differences || result.unused_dimensions?.length || result.error ||
    (result.origin === "archive" && result.repair_note));
  byId("inspect").textContent = review ? "Review ↓" : "Inspection ↓";
  byId("inspect").classList.toggle("issue",Boolean(review));
  byId("summary").classList.toggle("issue", review);
  byId("summary").textContent = differences ? differences+(differences === 1 ? " mismatch" : " mismatches") :
    review ? "Review needed" : matches ? matches+(matches === 1 ? " match" : " matches") : "Unverified";
  byId("summary").classList.toggle("unchecked",!matches && !review);
  const edited = result.changes || [];
  byId("changes").hidden = !edited.length;
  byId("changes").textContent = edited.map(change => {
    const unit = change.unit === "count" ? "" : " "+change.unit;
    return change.name.replaceAll("_"," ")+"  "+change.before+" → "+change.after+unit;
  }).join("\n");
  showFeatures(result.metrics);
  byId("checks").replaceChildren(...checks.map(({feature,status,detail}) => {
    const row = document.createElement("li"), mark = document.createElement("span");
    const description = document.createElement("p");
    row.className = status;
    mark.textContent = status === "match" ? "✓" : status === "mismatch" ? "!" : "?";
    mark.setAttribute("aria-label",status);
    mark.role = "img";
    description.textContent = detail;
    row.append(mark,feature,description);
    return row;
  }));
  byId("roundtrip").hidden = result.metrics?.step_roundtrip !== true;
  const pick = result.selection;
  byId("selection").hidden = !pick;
  if (pick) byId("selection").textContent = "Started with program "+pick.selected+" of "+pick.count+" based on partial checks." +
    (pick.limited ? " Request limit reached." : pick.interrupted ? " Generation stopped early. Showing the best completed result." : "");
  const unused = result.unused_dimensions;
  const history = byId("history");
  history.hidden = result.origin !== "repaired" || !result.repair_note;
  history.textContent = history.hidden ? "" : result.repair_note;
  byId("warning").textContent = [
    unused?.length ? "Unused in the code — "+unused.join(", ")+". Check for missing features." : "",
    history.hidden ? result.repair_note : ""
  ].filter(Boolean).join("\n");
  byId("fix").hidden = !(live && result.token && result.can_repair);
}

function invalidate() {
  clearTimeout(timer);
  clearOutput();
  return ++revision;
}

function clearOutput() {
  current = null;
  byId("source").disabled = byId("step").disabled = byId("python").disabled = true;
  byId("dims").textContent = byId("volume").textContent = byId("solids").textContent = "";
  byId("inspection").hidden = byId("inspect").hidden = true;
  byId("code").textContent = "";
  byId("program").close();
}

function part(result, keepView) {
  const {mesh,metrics,step,code,origin} = result;
  if (!mesh?.vertices?.length || !mesh.faces?.length || !step || !code || metrics?.bbox?.length !== 3)
    throw new Error("Incomplete part");
  display(mesh,metrics.bbox,keepView);
  inspection(result);
  byId("origin").textContent = {
    archive:"Archived example", edited:"Edited part", generated:"Generated part", repaired:"AI repair"
  }[origin] || "Part";
  byId("dims").textContent = metrics.bbox.map(measurement).join(" × ")+" mm";
  byId("volume").textContent = metrics.volume.toLocaleString("en-US",{maximumFractionDigits:3})+" mm³";
  byId("solids").textContent = metrics.solid_count+(metrics.solid_count === 1 ? " solid" : " solids");
  byId("source").disabled = byId("step").disabled = byId("python").disabled = false;
  byId("program-title").textContent = "Generated Python";
  byId("code").textContent = code;
  byId("model").style.opacity = "";
  current = result;
  notice();
}

function edit(commit) {
  const id = invalidate();
  const invalid = inputs.find(({number}) => !number.validity.valid);
  const changed = inputs.some(({number,control}) => number.valueAsNumber !== control.value);
  restore.disabled = !changed;
  if (!changed) {
    part(base,true);
    return;
  }
  byId("origin").textContent = "Previous build";
  byId("model").style.opacity = ".45";
  if (invalid) {
    const {name,min,max,unit} = invalid.control;
    const range = unit === "count" ? " as a whole number from "+min+" to "+max : " from "+min+" to "+max+" "+unit;
    notice("Enter "+name+range+".","error");
    return;
  }
  notice(commit ? "Rebuilding part…" : "Release to rebuild",commit ? "busy" : "");
  if (!commit) return;
  const values = Object.fromEntries(inputs.map(({number,control}) => [control.name,number.valueAsNumber]));
  timer = setTimeout(async () => {
    try {
      const result = await request("edit",{token:base.token,values});
      if (id !== revision) return;
      if (result.error) {
        notice(result.error+"\nAdjust a parameter or reset all.","error");
        return;
      }
      part(result,true);
    } catch {
      if (id === revision) notice("Couldn’t rebuild this part. Showing the previous build.","error",() => edit(true));
    }
  },230);
}

function parameter(control,i) {
  const {name,value,min,max,step,unit} = control;
  const row = document.createElement("div"), label = document.createElement("label");
  const field = document.createElement("div"), number = document.createElement("input");
  const range = document.createElement("input");
  row.className = "parameter";
  label.htmlFor = "number-"+i;
  label.title = name;
  label.textContent = name.replaceAll("_"," ").replace(/^[a-z]|\b[xyz]\b/g,s => s.toUpperCase());
  field.className = "value";
  Object.assign(number,{type:"number",id:label.htmlFor,name,min,max,step:unit === "count" ? 1 : "any",required:true});
  Object.assign(range,{type:"range",min,max,step});
  range.setAttribute("aria-label",label.textContent+" slider");
  number.setAttribute("aria-label",label.textContent+" ("+unit+")");
  field.append(number,unit);
  row.append(label,field,range);
  parameters.append(row);
  function sync(next) {
    if (number.value !== next) number.value = next;
    if (number.validity.valid) range.value = next;
    range.setAttribute("aria-valuetext",range.value+" "+unit);
    range.style.setProperty("--fill",100*(range.valueAsNumber-min)/(max-min)+"%");
    row.classList.toggle("changed",number.valueAsNumber !== value);
  }
  sync(value);
  let dragged = false;
  range.oninput = () => {
    dragged = true;
    sync(range.value);
    edit(false);
  };
  range.onchange = range.onpointerup = range.onpointercancel = () => {
    if (dragged) edit(true);
    dragged = false;
  };
  number.oninput = () => { sync(number.value); edit(true); };
  return {control,number,sync};
}

restore.onclick = () => {
  for (const {control,sync} of inputs) sync(control.value);
  edit(true);
};

function showResult(result, text, archive) {
  if (result.error) {
    notice(result.error,"error",archive ? choose : null);
    byId("origin").textContent = "Build failed";
    byId("code").textContent = result.code || "";
    byId("source").disabled = !result.code;
    byId("program-title").textContent = "Python · Failed build";
    inspection(result);
    current = result;
    return;
  }
  part(result,false);
  base = result;
  spec.textContent = result.spec || text;
  byId("controls").hidden = !result.parameters?.length || !result.token;
  if (!byId("controls").hidden) inputs = result.parameters.map(parameter);
  restore.disabled = true;
}

async function load(path, body, text) {
  const repair = path === "repair";
  const previous = current || base, original = base;
  const oldTitle = byId("title").textContent, oldSpec = spec.textContent;
  const archive = path === "example";
  let message = archive ? "Couldn’t open this example." : "No result received. The request may have counted toward the daily limit.";
  const id = invalidate();
  base = null;
  document.querySelector("aside").scrollTop = 0;
  display(null);
  inputs = [];
  parameters.replaceChildren();
  byId("controls").hidden = true;
  byId("new").disabled = examples.disabled = true;
  byId("origin").textContent = archive ? "Archived example" : repair ? "AI repair" : "Generation";
  byId("title").textContent = archive ? examples.selectedOptions[0].text : "Custom part";
  spec.textContent = text;
  byId("spec-toggle").setAttribute("aria-expanded","false");
  notice(archive ? "Loading example…" : "Building your part…\nA cold start can take several minutes.","busy");
  try {
    const result = await request(path,body);
    if (id !== revision) return;
    if (result.error && (!result.token || (repair && !previous?.error))) {
      message = result.error;
      throw new Error("Request unavailable");
    }
    showResult(result,text,archive);
    loadedIndex = examples.selectedIndex;
  } catch {
    if (id !== revision) return;
    clearOutput();
    if (previous) {
      parameters.replaceChildren();
      examples.selectedIndex = loadedIndex;
      byId("title").textContent = oldTitle;
      spec.textContent = oldSpec;
      const saved = original || previous;
      showResult(repair ? {...saved,can_repair:false} : saved,oldSpec,false);
      if (previous.origin === "edited") {
        for (const {control,sync} of inputs) {
          const value = previous.parameters.find(p => p.name === control.name)?.value;
          if (value != null) sync(String(value));
        }
        restore.disabled = false;
        part(previous,true);
      }
      notice(repair ? "No repair received. Kept the original program. The request may have counted toward the daily limit." :
        message+" Kept your previous part.","error");
      return;
    }
    display(null);
    byId("origin").textContent = "Unavailable";
    notice(message,"error",archive ? choose : null);
  } finally {
    if (id === revision) {
      examples.disabled = !examples.length;
      byId("new").disabled = false;
    }
  }
}

function choose() {
  const option = examples.selectedOptions[0];
  load("example",{id:option.value},option.dataset.spec);
}

async function start() {
  display(null);
  byId("controls").hidden = byId("inspection").hidden = true;
  notice("Loading examples…","busy");
  try {
    const data = await request("examples");
    if (data.error) throw new Error(data.error);
    live = data.live;
    byId("new").hidden = !live;
    document.body.classList.toggle("replay",!live);
    byId("mode").textContent = live ? "Ministral 3 8B" : "Private replay · Live edits";
    examples.replaceChildren(...data.examples.map(({id,label,spec}) => {
      const option = new Option(label,id);
      option.dataset.spec = spec;
      return option;
    }));
    if (examples.length) choose();
    else notice("No examples available.","error",start);
  } catch {
    notice("Couldn’t load the examples.","error",start);
  }
}

function download(data, type, filename) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([data],{type}));
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href),30000);
}
byId("step").onclick = () => {
  const raw = atob(current.step);
  download(Uint8Array.from(raw,c => c.charCodeAt(0)),"model/step","part.step");
};
byId("python").onclick = () => download(current.code,"text/x-python","part.py");
byId("inspect").onclick = () => {
  byId("inspection").focus({preventScroll:true});
  byId("inspection").scrollIntoView({block:"start"});
};
byId("source").onclick = () => byId("program").showModal();
function requestCost() {
  const count = byId("batch").checked ? 4 : 1;
  const extra = byId("auto").checked;
  byId("cost").textContent = extra ? "Up to "+(count+1)+" requests" : count+(count === 1 ? " request" : " requests");
}
byId("batch").onchange = byId("auto").onchange = requestCost;
requestCost();
byId("spec-toggle").onclick = event => {
  const toggle = event.currentTarget;
  toggle.setAttribute("aria-expanded",toggle.getAttribute("aria-expanded") !== "true");
};
spec.onclick = () => { if (getSelection().isCollapsed) byId("spec-toggle").click(); };
examples.onchange = choose;
for (const button of document.querySelectorAll(".close")) button.onclick = () => button.closest("dialog").close();
prompt.oninput = () => {
  byId("length").textContent = prompt.value.length+" / "+prompt.maxLength;
  byId("generate").disabled = !prompt.value.trim();
};
byId("new").onclick = () => {
  prompt.oninput();
  byId("draft").showModal();
};
byId("reuse").onclick = () => {
  prompt.value = spec.textContent;
  prompt.oninput();
  prompt.focus();
};
byId("draft").querySelector("form").onsubmit = event => {
  event.preventDefault();
  const text = prompt.value.trim();
  byId("draft").close();
  examples.selectedIndex = -1;
  const body = {spec:text};
  if (byId("auto").checked) body.auto_repair=true;
  if (byId("batch").checked) body.samples=4;
  load("generate",body,text);
};
byId("repair").onclick = () => {
  const token = current.token;
  examples.selectedIndex = -1;
  load("repair",{token},spec.textContent);
};
start();
