// Orthographic depth rasterizer adapted from the Halo CAD Space viewer.
const HOME = {az: .62, el: .48, zoom: 1};
const clamp = (x, min, max) => Math.max(min, Math.min(max, x));
export const measurement = value => Number(value.toFixed(3)).toString();

function normal([a,b,c], vertices) {
  const [u,v,w] = vertices[b].map((x,i) => x - vertices[a][i]);
  const [r,s,t] = vertices[c].map((x,i) => x - vertices[a][i]);
  const x = v*t - w*s, y = w*r - u*t, z = u*s - v*r;
  const length = Math.hypot(x,y,z) || 1;
  return [x/length,y/length,z/length];
}

function triangle(buffer, [x,y,z], [bx,by,bz], [cx,cy,cz], [nx,ny,nz], eye) {
  const {width,height,depth,pixels} = buffer;
  const u = bx-x, v = by-y, r = cx-x, s = cy-y, det = u*s - v*r;
  if (det > -1e-6) return;
  const left = Math.max(0, Math.ceil(Math.min(x, bx, cx)));
  const right = Math.min(width - 1, Math.floor(Math.max(x, bx, cx)));
  const top = Math.max(0, Math.ceil(Math.min(y, by, cy)));
  const bottom = Math.min(height - 1, Math.floor(Math.max(y, by, cy)));
  const front = nx*eye[0] + ny*eye[1] + nz*eye[2];
  const light = .07 + .19*front + .72*Math.max(0, -.32*nx + .43*ny + .82*nz);
  const stepA = s/det, stepB = -v/det;
  for (let row = top; row <= bottom; row++) {
    let a = (left-x)*stepA - (row-y)*r/det;
    let b = (left-x)*stepB + (row-y)*u/det;
    let index = width*row + left;
    for (let col = left; col <= right; col++, index++, a+=stepA, b+=stepB) {
      if (a < -1e-7 || b < -1e-7 || a+b > 1.0000001) continue;
      const d = z + a*(bz-z) + b*(cz-z);
      if (d <= depth[index]) continue;
      depth[index] = d;
      const f = light + .26*(.52 - row/height) - .14*(col/width - .5);
      const k = 4*index;
      pixels.data[k] = 5 + 80*f*f;
      pixels.data[k+1] = 47 + 179*f;
      pixels.data[k+2] = 48 + 153*f;
      pixels.data[k+3] = 255;
    }
  }
}

// A depth change on both sides of a pixel distinguishes a crease from a flat slope.
function shadeCreases({width,height,depth,pixels}, radius) {
  const span = radius*width;
  for (let row=radius; row<height-radius; row++) {
    const end = (row+1)*width-radius;
    for (let i=row*width+radius; i<end; i++) {
      const d = depth[i];
      if (d === -Infinity) continue;
      const dx = depth[i+radius]+depth[i-radius]-2*d;
      const dy = depth[i+span]+depth[i-span]-2*d;
      const shade = 1-.19*clamp(Math.max(dx,dy)/(2*radius),0,1);
      pixels.data[4*i+1] *= shade;
      pixels.data[4*i+2] *= shade;
    }
  }
}

function measure(ctx, [x,y], [u,v], distance, text, size) {
  const angle = Math.atan2(v-y,u-x);
  const dx = -Math.sin(angle)*distance, dy = Math.cos(angle)*distance;
  const len = Math.hypot(v-y,u-x);
  ctx.font = "500 " + size + "px monospace";
  const gap = ctx.measureText(text).width/2 + 6;
  if (len < gap*2 + 19) return;
  ctx.save();
  ctx.strokeStyle = ctx.fillStyle = "#345954";
  ctx.lineWidth = .9;
  ctx.beginPath();
  for (const [a,b] of [[x,y],[u,v]]) {
    ctx.moveTo(a+dx*.18,b+dy*.18);
    ctx.lineTo(a+dx*1.2,b+dy*1.2);
  }
  ctx.stroke();
  ctx.translate(x+dx,y+dy);
  ctx.rotate(angle);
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
  if (Math.abs(angle) > Math.PI/2) ctx.rotate(Math.PI);
  ctx.textBaseline = "middle";
  ctx.textAlign = "center";
  ctx.fillText(text,0,0);
  ctx.restore();
}

export function viewport(canvas, reset, zoomIn, zoomOut) {
  const ctx = canvas.getContext("2d");
  const raster = document.createElement("canvas");
  const surface = raster.getContext("2d");
  let camera = {...HOME}, model, buffer, pending, motion, drag, settle;
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");

  function draw(moving = false) {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    const ratio = Math.min(2, devicePixelRatio);
    const ss = moving ? 1 : Math.min(2, 1950 / Math.max(w,h));
    if (canvas.width !== Math.round(w*ratio) || canvas.height !== Math.round(h*ratio)) {
      canvas.width = Math.round(w*ratio);
      canvas.height = Math.round(h*ratio);
    }
    ctx.setTransform(ratio,0,0,ratio,0,0);
    ctx.clearRect(0,0,w,h);
    if (!model) return;
    const {vertices,faces,normals,half,bbox} = model;
    const {az,el,zoom} = camera;
    const ca = Math.cos(az), sa = Math.sin(az), ce = Math.cos(el), se = Math.sin(el);
    const eye = [sa*ce,ca*ce,se];
    const [x,y,z] = half;
    const margin = Math.min(39, w*.057, h*.08);
    const width = 2*(x*Math.abs(ca) + y*Math.abs(sa));
    const height = 2*(Math.abs(se)*(x*Math.abs(sa)+y*Math.abs(ca)) + z*ce);
    const homeWidth = 2*(x*Math.cos(HOME.az) + y*Math.sin(HOME.az));
    const homeHeight = 2*(Math.sin(HOME.el)*(x*Math.sin(HOME.az)+y*Math.cos(HOME.az)) + z*Math.cos(HOME.el));
    const fit = Math.min((w-3.5*margin)/homeWidth,(h-3.1*margin)/homeHeight);
    const scale = zoom * Math.min(fit,(w-margin)/width,(h-margin)/height);
    function project(x,y,z) {
      const forward = x*sa+y*ca;
      return [w*.505 + (-x*ca+y*sa)*scale, h*.485 + (forward*se-z*ce)*scale, forward*ce + z*se];
    }
    if (!buffer || buffer.width !== Math.round(w*ss) || buffer.height !== Math.round(h*ss)) {
      raster.width = Math.round(w*ss);
      raster.height = Math.round(h*ss);
      const {width,height} = raster;
      buffer = {width,height,pixels:surface.createImageData(width,height),depth:new Float32Array(width*height)};
    }
    buffer.pixels.data.fill(0);
    buffer.depth.fill(-Infinity);
    const points = vertices.map(vertex => {
      const [a,b,d] = project(...vertex);
      return [a*ss,b*ss,d*scale*ss];
    });
    faces.forEach(([i,j,k],n) => triangle(buffer,points[i],points[j],points[k],normals[n],eye));
    shadeCreases(buffer,Math.max(2,Math.round(margin*ss*.42)));
    surface.putImageData(buffer.pixels,0,0);
    if (!moving && se > 0) {
      ctx.save();
      ctx.globalAlpha = Math.min(.18,se*.4);
      ctx.filter = "blur(" + margin*ratio*.46 + "px)";
      ctx.drawImage(raster,0,margin*.35,w,h);
      ctx.restore();
    }
    ctx.drawImage(raster,0,0,w,h);
    if (az === HOME.az && el === HOME.el && zoom <= 1) {
      const size = w < 480 ? 11 : 14;
      measure(ctx, project(x,-y,z),project(x,-y,-z),margin,measurement(bbox[2])+" mm",size);
      measure(ctx, project(x,y,-z),project(-x,y,-z),margin,measurement(bbox[0]),size);
      measure(ctx, project(x,-y,-z),project(x,y,-z),margin,measurement(bbox[1]),size);
    }
  }

  function interrupt() {
    cancelAnimationFrame(motion);
    cancelAnimationFrame(pending);
    clearTimeout(settle);
  }
  function animate(target) {
    interrupt();
    if (reduced.matches) {
      camera = target;
      draw();
      return;
    }
    const from = {...camera}, start = performance.now();
    const delta = target.az-from.az;
    from.az = target.az - Math.atan2(Math.sin(delta),Math.cos(delta));
    function tick(now) {
      const t = clamp((now-start)/260,0,1);
      for (const key of Object.keys(target)) camera[key] = target[key]+(from[key]-target[key])*(1-t)**3;
      if (t < 1) motion = requestAnimationFrame(tick);
      draw(t < 1);
    }
    motion = requestAnimationFrame(tick);
  }
  function move(dx,dy,factor = 1) {
    interrupt();
    camera.az += dx;
    camera.el = clamp(camera.el+dy,-1.55,1.55);
    camera.zoom = clamp(camera.zoom*factor,.5,4);
    pending = requestAnimationFrame(() => draw(true));
    settle = setTimeout(() => draw(),120);
  }
  canvas.onpointerdown = event => {
    if (!model || !event.isPrimary || event.button !== 0) return;
    canvas.setPointerCapture(event.pointerId);
    drag = event;
  };
  canvas.onpointermove = event => {
    if (drag?.pointerId !== event.pointerId) return;
    move((drag.clientX-event.clientX)*.009,(event.clientY-drag.clientY)*.009);
    drag = event;
  };
  canvas.onlostpointercapture = () => drag = null;
  canvas.onwheel = event => {
    if (!model || event.ctrlKey) return;
    event.preventDefault();
    move(0,0,Math.exp(-clamp(event.deltaY*(event.deltaMode ? 18 : 1),-120,120)*.002));
  };
  reset.onclick = () => animate({...HOME});
  zoomIn.onclick = () => move(0,0,1.18);
  zoomOut.onclick = () => move(0,0,1/1.18);
  canvas.onkeydown = event => {
    const keys = {ArrowRight:[.12,0],ArrowLeft:[-.12,0],ArrowUp:[0,.12],ArrowDown:[0,-.12]};
    if (event.key === "Home") reset.click();
    else if (event.key === "+" || event.key === "=") zoomIn.click();
    else if (event.key === "-") zoomOut.click();
    else if (Object.hasOwn(keys,event.key)) move(...keys[event.key]);
    else return;
    event.preventDefault();
  };
  new ResizeObserver(() => draw()).observe(canvas);

  return function display(mesh, bbox, keepView = false) {
    interrupt();
    model = null;
    for (const button of [reset,zoomIn,zoomOut]) button.disabled = !mesh;
    if (mesh) {
      const low = [Infinity,Infinity,Infinity], high = [-Infinity,-Infinity,-Infinity];
      for (const point of mesh.vertices) {
        for (let i=0; i<3; i++) {
          low[i] = Math.min(low[i],point[i]);
          high[i] = Math.max(high[i],point[i]);
        }
      }
      const half = high.map((v,i) => (v-low[i])/2);
      const vertices = mesh.vertices.map(point => point.map((v,i) => v-low[i]-half[i]));
      const normals = mesh.faces.map(face => normal(face,vertices));
      model = {vertices,faces:mesh.faces,normals,half,bbox};
      if (!keepView) camera = {...HOME};
    }
    draw();
  };
}
