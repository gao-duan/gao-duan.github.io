/* Local, single-object browser for the five Blender cabinets.
   One classic script per object keeps this usable from a file:// URL. */
(() => {
  "use strict";
  const here = new URL(".", document.currentScript.src);
  const counts = {sea:6, ant:15, goodall:12, city:12, machine:12};
  const tickets = new WeakMap();
  let viewer = null, pending = null;
  const radians = n => n * Math.PI / 180;
  const clamp = (x, lo, hi) => Math.max(lo, Math.min(x, hi));
  // Both projection paths use this same lamp frame. The second pass
  // only needs the silhouette as seen from the primary soft box.
  const lightFrame = `
    vec3 fromLight(vec3 p) {
      vec3 sun=normalize(vec3(-.73,.94,.78));
      vec3 tangent=normalize(cross(vec3(0.,1.,0.),sun));
      return vec3(dot(p,tangent),dot(p,cross(sun,tangent)),-dot(p,sun))*.97;
    }
  `;
  const shadowVert = `
    attribute vec3 aPosition;
    uniform mat3 uBasis;
    ${lightFrame}
    void main() {gl_Position=vec4(fromLight(uBasis*aPosition),1.);}
  `;
  const shadowFrag = `
    precision highp float;
    void main() {
      float depth=255.*gl_FragCoord.z;
      gl_FragColor=vec4(floor(depth)/255.,fract(depth),0.,1.);
    }
  `;
  const vertex = `
    attribute vec3 aPosition;
    ${lightFrame}
    attribute vec3 aNormal;
    attribute vec4 aPaint;
    attribute vec2 aFinish;
    uniform mat3 uBasis;
    uniform vec2 uScale, uPan;
    varying vec3 n, lamp;
    varying vec4 paint;
    varying vec2 finish;
    void main() {
      vec3 p = uBasis * aPosition;
      gl_Position = vec4(p.xy*uScale + uPan, -p.z*0.8, 1.);
      n = uBasis * aNormal;
      lamp = fromLight(p)*.5+.5;
      paint = vec4(aPaint.rgb*aPaint.rgb, aPaint.a);
      finish = aFinish;
    }
  `;
  const fragment = `
    precision highp float;
    varying vec3 n, lamp;
    varying vec4 paint;
    varying vec2 finish;
    ${lightFrame}
    uniform sampler2D uDepth;
    float saturate(float a) { return clamp(a,0.0,1.0); }
    float visibility(vec3 N) {
      float c = saturate(dot(N,normalize(vec3(-.73,.94,.78))));
      vec3 nl=fromLight(N);
      vec2 slope=nl.xy/max(.28,-nl.z);
      float bias=.0011+.0026*(1.-c);
      float value=0.;
      vec2 p=vec2(.41,.911);
      for(int i=0;i<12;i++){
        vec2 offset=p*(.00062+.00016*float(i));
        vec2 packedDepth=texture2D(uDepth,lamp.xy+offset).rg;
        float depth=dot(packedDepth,vec2(1.,1./255.));
        value+=smoothstep(-.0009,.0009,depth-lamp.z-dot(slope,offset)+bias);
        p=mat2(-.73737,.67549,-.67549,-.73737)*p;
      }
      return .26+.74*value/12.;
    }
    vec3 light(vec3 N, vec3 L, vec3 hue, vec3 diffuse, vec3 spec, float rough) {
      L = normalize(L);
      float lambert = saturate(dot(N,L));
      vec3 H = normalize(L + vec3(0.,0.,1.));
      float power = mix(135., 6., sqrt(rough));
      float highlight = pow(saturate(dot(H,N)),power);
      return (diffuse + spec * highlight * (.55+power*.052)) * lambert * hue;
    }
    void main() {
      vec3 N = normalize(n);
      if (N.z < 0.) N *= -1.;
      vec3 albedo = paint.rgb;
      float rough = paint.a, metal = finish.x, ao = finish.y;
      vec3 diffuse = albedo*(1.-metal*.86);
      vec3 spec = mix(vec3(.014 * (1.-.58*rough)),albedo*.79,metal);
      vec3 col = diffuse * mix(vec3(.172,.144,.123),vec3(.292,.345,.40),N.y*.5+.5);
      float vis=visibility(N);
      col += vis * light(N, vec3(-.73,.94,.78),vec3(1.03,.93,.812),diffuse,spec,rough);
      col += light(N, vec3( .92,.15,.43),vec3(.30,.403,.545),diffuse,spec,rough);
      col += light(N, vec3( .20,.66,-.76),vec3(.85,.85,.80),diffuse,spec,rough);
      float fresnel = pow(1.-saturate(N.z),2.65);
      col += vec3(.149,.163,.185)*fresnel*(.15+.85*saturate(N.y-.34*N.x+.45));
      // Bring out the matte fur on the shadow side without lifting the
      // whole canvas or flattening the dark cavities between fingers.
      float dark = 1.-smoothstep(.008,.082,max(max(albedo.r,albedo.g),albedo.b));
      col += dark * (.0034+.010*vis*saturate(N.y*.8-N.x*.45+.53))*vec3(.94,.953,1.);
      col *= mix(ao*(.62+.38*ao), .42+.58*ao, dark);
      // A shoulder only at the top of the range. Black fur stays black.
      col = min(col,vec3(.55)) + .45*(1.-exp(-max(vec3(0.),col-.55)/.45));
      gl_FragColor = vec4(pow(max(col,vec3(.00001)),vec3(.454545)),1.);
    }
  `;
  function startGL(canvas) {
    const gl = canvas.getContext("webgl",{alpha:true,antialias:true,depth:true,
      preserveDrawingBuffer:true,powerPreference:"low-power"});
    if (!gl) throw Error("浏览器未启用 WebGL，无法显示三维模型。");
    function makeProgram(vertex,fragment) {
      const program = gl.createProgram();
      for (const [type,source] of [[gl.VERTEX_SHADER,vertex],[gl.FRAGMENT_SHADER,fragment]]) {
        const shader = gl.createShader(type);
        gl.shaderSource(shader, source);
        gl.compileShader(shader);
        if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
          const log = gl.getShaderInfoLog(shader);
          gl.deleteShader(shader);
          gl.deleteProgram(program);
          throw Error(log);
        }
        gl.attachShader(program,shader);
        gl.deleteShader(shader);
      }
      gl.bindAttribLocation(program,0,"aPosition");
      gl.linkProgram(program);
      if (!gl.getProgramParameter(program,gl.LINK_STATUS)) {
        const log = gl.getProgramInfoLog(program);
        gl.deleteProgram(program);
        throw Error(log);
      }
      return program;
    }
    const program=makeProgram(vertex,fragment), caster=makeProgram(shadowVert,shadowFrag);
    const size=1024;
    const surface=gl.createFramebuffer();
    const dist=gl.createTexture(), depth=gl.createRenderbuffer();
    gl.bindTexture(gl.TEXTURE_2D,dist);
    gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,size,size,0,gl.RGBA,gl.UNSIGNED_BYTE,null);
    for (const p of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])
      gl.texParameteri(gl.TEXTURE_2D,p,gl.NEAREST);
    for (const p of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])
      gl.texParameteri(gl.TEXTURE_2D,p,gl.CLAMP_TO_EDGE);
    gl.bindRenderbuffer(gl.RENDERBUFFER,depth);
    gl.renderbufferStorage(gl.RENDERBUFFER,gl.DEPTH_COMPONENT16,size,size);
    gl.bindFramebuffer(gl.FRAMEBUFFER,surface);
    gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,dist,0);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER,gl.DEPTH_ATTACHMENT,gl.RENDERBUFFER,depth);
    gl.bindFramebuffer(gl.FRAMEBUFFER,null);
    const lampBasis=gl.getUniformLocation(caster,"uBasis");
    const basis = gl.getUniformLocation(program,"uBasis");
    const scale = gl.getUniformLocation(program,"uScale");
    const pan = gl.getUniformLocation(program,"uPan");
    gl.clearColor(0,0,0,0);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.useProgram(program);
    let vbo, ibo, count, format;
    function free() {
      if (vbo) gl.deleteBuffer(vbo);
      if (ibo) gl.deleteBuffer(ibo);
      vbo = ibo = null;
      count = 0;
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    }
    return {
      load(header, bytes) {
        free();
        const split = header.vertices*20;
        if (split+header.triangles*3*header.indexBytes !== bytes.length) throw Error("模型数据不完整。");
        if (header.indexBytes === 4 && !gl.getExtension("OES_element_index_uint")) throw Error("索引格式不受支持。");
        format = header.indexBytes === 4 ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT;
        vbo = gl.createBuffer(); ibo = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER,vbo);
        gl.bufferData(gl.ARRAY_BUFFER,bytes.subarray(0,split),gl.STATIC_DRAW);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,ibo);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,bytes.subarray(split),gl.STATIC_DRAW);
        for (const [name,size,type,offset] of [
            ["aPosition",3,gl.SHORT,0], ["aNormal",3,gl.SHORT,6],
            ["aPaint",4,gl.UNSIGNED_BYTE,12], ["aFinish",2,gl.UNSIGNED_BYTE,16]]) {
          const attribute = gl.getAttribLocation(program,name);
          gl.enableVertexAttribArray(attribute);
          gl.vertexAttribPointer(attribute,size,type,true,20,offset);
        }
        count = header.triangles * 3;
      },
      render(matrix,sx,sy,px,py) {
        if (!count || gl.isContextLost()) return;
        gl.bindFramebuffer(gl.FRAMEBUFFER,surface);
        gl.useProgram(caster);
        gl.viewport(0,0,size,size);
        gl.disable(gl.DITHER);
        gl.clearColor(1,1,1,1);
        gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
        gl.uniformMatrix3fv(lampBasis,false,matrix);
        gl.drawElements(gl.TRIANGLES,count,format,0);
        gl.bindFramebuffer(gl.FRAMEBUFFER,null);
        gl.useProgram(program);
        gl.enable(gl.DITHER);
        gl.clearColor(0,0,0,0);
        gl.viewport(0,0,gl.drawingBufferWidth,gl.drawingBufferHeight);
        gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
        gl.uniformMatrix3fv(basis,false,matrix);
        gl.uniform2f(scale,sx,sy);
        gl.uniform2f(pan,px,py);
        gl.drawElements(gl.TRIANGLES,count,format,0);
      },
      free,
      destroy() {
        free(); gl.useProgram(null);
        gl.deleteProgram(program); gl.deleteProgram(caster);
        gl.deleteFramebuffer(surface); gl.deleteTexture(dist); gl.deleteRenderbuffer(depth);
      }
    };
  }
  function makeViewer(canvas) {
    const listeners = new AbortController();
    const pointers = new Map();
    const initial = {touch:canvas.style.touchAction, cursor:canvas.style.cursor,
                     tabindex:canvas.getAttribute("tabindex")};
    let gl = startGL(canvas);
    let yaw,pitch,z,panX,panY,frame,header,data;
    canvas.style.touchAction = "none";
    canvas.style.cursor = "grab";
    if (initial.tabindex===null) canvas.tabIndex=0;
    const listen = (name,fn,options={}) =>
      canvas.addEventListener(name,fn,{...options,signal:listeners.signal});
    function draw() {
      if (!header) return;
      const width = canvas.clientWidth, height = canvas.clientHeight;
      if (!width || !height) return;
      const dpr = Math.min(Math.max(1.5,window.devicePixelRatio || 1),2.5,3200/Math.max(width,height));
      const w=Math.max(1,Math.round(width*dpr)),h=Math.max(1,Math.round(height*dpr));
      if (canvas.width!==w || canvas.height!==h) {
        canvas.width=w; canvas.height=h;
      }
      const c=Math.cos(yaw), s=Math.sin(yaw), a=Math.cos(pitch), b=Math.sin(pitch);
      const matrix = new Float32Array([c,s*b,-s*a, 0,a,b, s,-c*b,c*a]);
      const span = .91*z*Math.min(w,h);
      gl.render(matrix,span/w,span/h,2*panX/width,-2*panY/height);
    }
    function request() {
      if (frame) return;
      frame=requestAnimationFrame(()=>{frame=0; draw();});
    }
    function reset() {
      yaw=radians(2.25);
      // Keep the first-frame azimuth and pivot from the Blender stage.
      // Lower the eye for individual portraits to see beneath the hats.
      const pitchByPiece = {sea:34.2,ant:11,goodall:10,city:8,machine:5};
      const supine = header && /^(belly_up|tumble|curled_side|side_rest)/.test(header.name);
      pitch=radians(supine ? 38 : header ? pitchByPiece[header.key] : 12);
      z=1; panX=0; panY=0;
      draw();
    }
    const resize = new ResizeObserver(request);
    resize.observe(canvas);
    function limitPan() {
      const d=.46*Math.min(canvas.clientWidth,canvas.clientHeight)*Math.max(0,z-.80);
      panX=clamp(panX,-d,d);panY=clamp(panY,-d,d);
    }
    function magnify(ratio,clientX,clientY) {
      const old=z;
      z=clamp(old*ratio,.45,6);
      const r=canvas.getBoundingClientRect();
      const x=clientX-r.left-r.width/2,y=clientY-r.top-r.height/2;
      panX=x-(x-panX)*(z/old);
      panY=y-(y-panY)*(z/old);
      limitPan();request();
    }
    function turn(dx,dy) {
      yaw += dx;
      pitch = clamp(pitch+dy,-Math.PI/2,Math.PI/2);
      request();
    }
    function pair() {
      const [u,v]=pointers.values();
      return [(u[0]+v[0])*.5,(u[1]+v[1])*.5,Math.hypot(u[0]-v[0],u[1]-v[1])];
    }
    listen("pointerdown",e=>{
      if (!header || e.button!==0 || pointers.size>=2) return;
      canvas.setPointerCapture(e.pointerId);
      pointers.set(e.pointerId,[e.clientX,e.clientY]);
      canvas.style.cursor="grabbing";
    });
    listen("pointermove",e=>{
      if (!pointers.has(e.pointerId)) return;
      const previous=pointers.get(e.pointerId);
      const before=pointers.size===2 ? pair():null;
      pointers.set(e.pointerId,[e.clientX,e.clientY]);
      if (before) {
        const after=pair();
        magnify(Math.max(5,after[2])/Math.max(5,before[2]),before[0],before[1]);
        panX+=after[0]-before[0];panY+=after[1]-before[1];limitPan();
        return;
      }
      const dx=e.clientX-previous[0],dy=e.clientY-previous[1];
      if (e.shiftKey) {panX+=dx;panY+=dy;limitPan();request();}
      else {
        const a=Math.PI/Math.max(170,Math.min(canvas.clientWidth,canvas.clientHeight));
        turn(dx*a,dy*a);
      }
    });
    for (const event of ["pointerup","pointercancel","lostpointercapture"])
      listen(event,e=>{
        pointers.delete(e.pointerId);
        if (!pointers.size) canvas.style.cursor="grab";
      });
    listen("wheel",e=>{
      if (!header) return;
      e.preventDefault();
      const delta=e.deltaY*(e.deltaMode===1?18:e.deltaMode===2?500:1);
      magnify(Math.exp(-clamp(delta*(e.ctrlKey ? .009 : .0018),-.6,.6)),e.clientX,e.clientY);
    },{passive:false});
    // Safari desktop reports a trackpad pinch as a gesture instead of
    // wheel+Ctrl. Touch screens already update using two PointerEvents.
    let gestureScale=1;
    listen("gesturestart",e=>{
      e.preventDefault();gestureScale=e.scale||1;
    },{passive:false});
    listen("gesturechange",e=>{
      e.preventDefault();
      if (header && pointers.size<2 && e.scale>0)
        magnify(e.scale/gestureScale,e.clientX,e.clientY);
      gestureScale=e.scale||1;
    },{passive:false});
    listen("dblclick",reset);
    listen("keydown",e=>{
      if (e.ctrlKey||e.metaKey||e.altKey||!header) return;
      const r=canvas.getBoundingClientRect();
      const zoom = ratio=>magnify(ratio,r.left+r.width/2,r.top+r.height/2);
      switch(e.key) {
        case "ArrowLeft":turn(-.22,0);break;
        case "ArrowRight":turn(.22,0);break;
        case "ArrowUp":turn(0,-.175);break;
        case "ArrowDown":turn(0,.175);break;
        case "+":case "=":zoom(1.2);break;
        case "-":zoom(1/1.2);break;
        case "0":case "Home":reset();break;
        default:return;
      }
      e.preventDefault();e.stopPropagation();
    });
    listen("webglcontextlost",e=>e.preventDefault());
    listen("webglcontextrestored",()=>{
      gl=startGL(canvas);
      if (data && header) {gl.load(header,data);request();}
    });
    function release() {
      for (const id of pointers.keys()) if (canvas.hasPointerCapture(id)) canvas.releasePointerCapture(id);
      pointers.clear();
      canvas.style.cursor="grab";
      gl.free(); data=header=null;
    }
    return {
      canvas,reset,release,
      display(meta,bytes) {gl.load(meta,bytes);header=meta;data=bytes;reset();},
      dispose() {
        release();listeners.abort();resize.disconnect();cancelAnimationFrame(frame);
        gl.destroy();
        canvas.style.touchAction=initial.touch;
        canvas.style.cursor=initial.cursor;
        if (initial.tabindex===null) canvas.removeAttribute("tabindex");
      }
    };
  }
  window.__voxelSpecimen = function(meta,encoded) {
    const job=tickets.get(document.currentScript);
    if (job) job.accept(meta,encoded);
  };
  window.viewSpecimen = async function(canvas,key,index) {
    if (!(canvas instanceof HTMLCanvasElement)) throw TypeError("需要一个 canvas 元素。");
    if (!Object.prototype.hasOwnProperty.call(counts,key) ||
        !Number.isInteger(index) || index<0 || index>=counts[key]) throw RangeError("展品编号不在范围内。");
    if (pending) pending.cancel();
    if (viewer && viewer.canvas!==canvas) {viewer.dispose();viewer=null;}
    if (!viewer) viewer=makeViewer(canvas);
    else viewer.release();
    return new Promise((resolve,reject)=>{
      const script=document.createElement("script");
      script.src=new URL(key+"-"+String(index+1).padStart(2,"0")+".js",here).href;
      function cleanup() {
        tickets.delete(script);script.onerror=script.onload=null;script.remove();
        if (pending===job) pending=null;
      }
      const job = {
        cancel() {cleanup();resolve(null);},
        accept(meta,encoded) {
          try {
            if (meta.key!==key||meta.index!==index) throw Error("展品编号不匹配。");
            const base=atob(encoded), bytes=new Uint8Array(base.length);
            for (let i=0;i<base.length;i++) bytes[i]=base.charCodeAt(i);
            viewer.display(meta,bytes);
            cleanup();resolve(meta);
          } catch(e) {cleanup();reject(e);}
        }
      };
      script.onerror=script.onload=()=>{cleanup();reject(Error("未能读取展品，请检查本地文件是否齐全。"));};
      pending=job;tickets.set(script,job);
      document.head.appendChild(script);
    });
  };
  window.resetSpecimen = ()=>viewer && viewer.reset();
  window.disposeSpecimen = ()=>{
    if (pending) pending.cancel();
    if (viewer) viewer.dispose();
    viewer=null;
  };
})();
