"use strict";

const byId = id => document.getElementById(id);
const {vertices, faces, programs} = JSON.parse(byId("bracket").textContent);
const canvas = document.querySelector("canvas");
const ctx = canvas.getContext("2d");
const raster = document.createElement("canvas");
const surface = raster.getContext("2d");
const standard = {az: .62, el: .48};
let {az, el} = standard;
let height = 48, target = 48, frame, drag, pixels, depth;

const unit = ([x, y, z]) => {
  const length = Math.hypot(x, y, z);
  return [x / length, y / length, z / length];
};
function normal([a, b, c]) {
  const [u, v, w] = vertices[b].map((x, i) => x - vertices[a][i]);
  const [r, s, t] = vertices[c].map((x, i) => x - vertices[a][i]);
  return unit([v*t - w*s, w*r - u*t, u*s - v*r]);
}
const normals = faces.map(normal);

// A depth buffer keeps both walls of each drilled hole visible at grazing angles.
function triangle([x, y, z], [bx, by, bz], [cx, cy, cz], [nx, ny, nz], eye, [i,j,k]) {
  const u = bx-x, v = by-y, r = cx-x, s = cy-y, det = u*s - v*r;
  if (det > -1e-6) return;
  const p0=vertices[i], p1=vertices[j], p2=vertices[k];
  const left = Math.max(0, Math.ceil(Math.min(x, bx, cx)));
  const right = Math.min(raster.width - 1, Math.floor(Math.max(x, bx, cx)));
  const top = Math.max(0, Math.ceil(Math.min(y, by, cy)));
  const bottom = Math.min(raster.height - 1, Math.floor(Math.max(y, by, cy)));
  const front = nx*eye[0] + ny*eye[1] + nz*eye[2];
  const light = .09 + .17*front + .70*Math.max(0, -.32*nx + .47*ny + .82*nz);
  const data = pixels.data;
  const stepA = s/det, stepB = -v/det;
  for (let row = top; row <= bottom; row++) {
    let a = (left-x)*stepA - (row-y)*r/det;
    let b = (left-x)*stepB + (row-y)*u/det;
    let index = raster.width*row + left;
    for (let col = left; col <= right; col++, index++, a+=stepA, b+=stepB) {
      if (a < -1e-7 || b < -1e-7 || a+b > 1.0000001) continue;
      const d = z + a*(bz-z) + b*(cz-z);
      if (d <= depth[index]) continue;
      depth[index] = d;
      const yWorld = (1-a-b)*p0[1] + a*p1[1] + b*p2[1];
      const zWorld = (1-a-b)*p0[2] + a*p1[2] + b*p2[2];
      const corner = Math.min(1, Math.max(0, (14 - Math.max(yWorld,zWorld)) / 8));
      const f = light + .19*(.52 - row/raster.height) - .1*(col/raster.width - .5) - .1*corner*corner;
      const k = 4*index;
      data[k] = 5 + 80*f*f;
      data[k+1] = 47 + 179*f;
      data[k+2] = 48 + 153*f;
      data[k+3] = 255;
    }
  }
}

function measure([x, y], [u, v], distance, text, accent = false) {
  let angle = Math.atan2(v-y, u-x);
  const size = canvas.clientWidth < 480 ? 11 : 13;
  const dx = -Math.sin(angle)*distance, dy = Math.cos(angle)*distance;
  ctx.save();
  ctx.strokeStyle = ctx.fillStyle = accent ? "#006c60" : "#435f5b";
  ctx.lineWidth = accent ? 1.25 : .8;
  ctx.beginPath();
  for (const [a,b] of [[x,y],[u,v]]) {
    ctx.moveTo(a+dx*.18,b+dy*.18);
    ctx.lineTo(a+dx*1.2,b+dy*1.2);
  }
  ctx.stroke();
  ctx.translate(x+dx,y+dy);
  ctx.rotate(angle);
  const len = Math.hypot(v-y,u-x);
  ctx.font = "500 " + size + "px monospace";
  const gap = ctx.measureText(text).width/2 + 6;
  ctx.beginPath();
  ctx.moveTo(0,0);
  ctx.lineTo(len/2-gap,0);
  ctx.moveTo(len/2+gap,0);
  ctx.lineTo(len,0);
  ctx.stroke();
  for (const [edge, dir] of [[0,1],[len,-1]]) {
    ctx.beginPath();
    ctx.moveTo(edge,0);
    ctx.lineTo(edge+dir*7,2);
    ctx.lineTo(edge+dir*7,-2);
    ctx.fill();
  }
  ctx.translate(len/2,0);
  if (Math.abs(angle) >= Math.PI/2) ctx.rotate(Math.PI);
  ctx.textBaseline = "middle";
  ctx.textAlign = "center";
  ctx.fillText(text,0,0);
  ctx.restore();
}

function render() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return;
  const dpr = Math.min(2, devicePixelRatio);
  const ss = Math.min(2, 1800 / Math.max(w,h));
  if (canvas.width !== Math.round(w*dpr) || canvas.height !== Math.round(h*dpr)) {
    canvas.width = Math.round(w*dpr);
    canvas.height = Math.round(h*dpr);
    raster.width = Math.round(w*ss);
    raster.height = Math.round(h*ss);
    pixels = surface.createImageData(raster.width,raster.height);
    depth = new Float32Array(raster.width*raster.height);
  }
  ctx.setTransform(dpr,0,0,dpr,0,0);
  ctx.clearRect(0,0,w,h);
  const ca = Math.cos(az), sa = Math.sin(az), ce = Math.cos(el), se = Math.sin(el);
  const eye = [sa*ce, ca*ce, se];
  const home = az === standard.az && el === standard.el;
  const scale = Math.min(w/(home ? 131 : 125), h/(home ? 118 : 134));
  function project(x,y,z) {
    y -= 22;
    z -= 28;
    const forward = x*sa+y*ca;
    return [w*.505 + (-x*ca+y*sa)*scale, h*.475 + (forward*se - z*ce)*scale, forward*ce + z*se];
  }
  if (el > 0) {
    ctx.save();
    ctx.fillStyle = "rgba(14,55,47,.15)";
    ctx.filter = "blur(" + scale*2.7 + "px)";
    ctx.beginPath();
    for (const [x,y] of [[-49,0],[49,0],[49,44],[-49,44]]) {
      const [a,b] = project(x,y,0);
      ctx.lineTo(a,b+scale*2);
    }
    ctx.fill();
    ctx.restore();
  }
  pixels.data.fill(0);
  depth.fill(-Infinity);
  const points = vertices.map(([x,y,z]) => {
    const [a,b,d] = project(x,y,z === 48 ? height : z);
    return [a*ss,b*ss,d];
  });
  faces.forEach(([i,j,k],n) => triangle(points[i],points[j],points[k],normals[n],eye,faces[n]));
  surface.putImageData(pixels,0,0);
  ctx.drawImage(raster,0,0,w,h);
  if (home) {
    const margin = Math.min(34, w*.053);
    measure(project(49.5,0,height), project(49.5,0,0), margin, Math.round(height)+" mm", true);
    measure(project(49.5,44,0), project(-49.5,44,0), margin, "99");
    measure(project(-49.5,44,0), project(-49.5,0,0), margin, "44");
  }
}

function reset() {
  ({az, el} = standard);
  render();
}
function orbit(dx,dy) {
  az += dx;
  el = Math.max(-1.52, Math.min(1.52, el+dy));
  render();
}
canvas.addEventListener("pointerdown", event => {
  if (!event.isPrimary) return;
  canvas.setPointerCapture(event.pointerId);
  drag = event;
});
canvas.addEventListener("pointermove", event => {
  if (!drag || drag.pointerId !== event.pointerId) return;
  orbit((drag.clientX-event.clientX)*.009, (event.clientY-drag.clientY)*.009);
  drag = event;
});
canvas.addEventListener("lostpointercapture", () => drag = null);
canvas.addEventListener("keydown", event => {
  const keys = {ArrowRight:[.12,0],ArrowLeft:[-.12,0],ArrowUp:[0,.12],ArrowDown:[0,-.12]};
  if (event.key === "Home") reset();
  else if (keys[event.key]) orbit(...keys[event.key]);
  else return;
  event.preventDefault();
});
byId("reset").onclick = reset;

function selectHeight(next) {
  cancelAnimationFrame(frame);
  target = next;
  byId("dims").textContent = "99 × 44 × " + target + " mm";
  byId("feedback").textContent = "Upright " + target + " mm. STEP and Python updated.";
  byId("step").href = "gallery/bracket-" + target + ".step";
  byId("python").href = "gallery/bracket-" + target + ".py";
  const code = programs[target], i = code.indexOf("99, 44, ") + 8;
  const mark = document.createElement("mark");
  mark.textContent = code.slice(i,i+2);
  byId("program").replaceChildren(code.slice(0,i),mark,code.slice(i+2));
  const start = performance.now(), from = height;
  function lift(now) {
    const t = Math.max(0,Math.min(1,(now-start)/420));
    height = from + (target-from)*t*t*(3-2*t);
    render();
    if (t<1) frame = requestAnimationFrame(lift);
  }
  if (target === height || matchMedia("(prefers-reduced-motion: reduce)").matches) {
    height = target;
    render();
  } else frame = requestAnimationFrame(lift);
}
document.querySelectorAll('input[name="height"]').forEach(input => {
  input.onchange = () => selectHeight(Number(input.value));
  if (input.checked) selectHeight(Number(input.value));
});
new ResizeObserver(render).observe(canvas);
byId("show").onclick = () => { byId("source").open = true; };
if (location.hash === "#source") byId("source").open = true;
const plan = byId("plan");
function setPlan() {
  document.querySelectorAll("table[data-plan]").forEach(table => {
    table.hidden = table.dataset.plan !== plan.value;
  });
}
plan.addEventListener("change", setPlan);
setPlan();
const launch = byId("load");
if (launch) launch.onclick = () => {
  if (!byId("embed").firstChild) {
    const demo = document.createElement("iframe");
    demo.title = "Halo CAD workbench";
    demo.src = launch.previousElementSibling.href;
    byId("embed").append(demo);
  }
  byId("embed").scrollIntoView();
};
