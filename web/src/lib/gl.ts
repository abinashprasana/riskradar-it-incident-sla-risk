/** The few WebGL calls the two print effects share. */
export const VERT = `attribute vec2 p; varying vec2 uv;
void main(){ uv=vec2(p.x,1.-p.y); gl_Position=vec4(p*2.-1.,0.,1.); }`;

export const NOISE = `
float hash(vec2 p){ return fract(sin(dot(p,vec2(12.9898,78.233)))*43758.5453); }
float noise(vec2 p){ vec2 i=floor(p),f=fract(p); f=f*f*(3.-2.*f);
  return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+vec2(1,1)),f.x),f.y); }`;

/** Shadows come up first and highlights last, as they do in a real developer bath. */
export const DEVELOP = `
float develop(float g,float dev,vec2 uv){
  g=clamp((g-.06)*1.12,0.,1.);
  float patchy=(noise(uv*5.)-.5)*.22;
  float come=smoothstep(0.,.55,dev*1.62-g+patchy*(1.-dev)-.02);
  return mix(1.,g,come)-(hash(uv*917.)-.5)*.035*come; }`;

/** Sets up one full-frame shader, or returns null where WebGL isn't available. */
export function setup(canvas: HTMLCanvasElement, frag: string) {
  const gl = canvas.getContext("webgl", { alpha: false, antialias: false });
  if (!gl) return null;
  const prog = gl.createProgram();
  for (const [type, src] of [[gl.VERTEX_SHADER, VERT], [gl.FRAGMENT_SHADER, frag]] as const) {
    const s = gl.createShader(type)!;
    gl.shaderSource(s, src);
    gl.compileShader(s);
    gl.attachShader(prog, s);
  }
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) return null;
  gl.useProgram(prog);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW);
  const p = gl.getAttribLocation(prog, "p");
  gl.enableVertexAttribArray(p);
  gl.vertexAttribPointer(p, 2, gl.FLOAT, false, 0, 0);
  const at = new Map<string, WebGLUniformLocation | null>();
  const where = (n: string) => {
    if (!at.has(n)) at.set(n, gl.getUniformLocation(prog, n));
    return at.get(n)!;
  };
  return {
    gl,
    set: (n: string, ...v: number[]) =>
      v.length === 1 ? gl.uniform1f(where(n), v[0]) : gl.uniform2f(where(n), v[0], v[1]),
    draw: () => gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4),
    async textures(named: Record<string, string>) {
      const list = await Promise.all(
        Object.entries(named).map(async ([name, src]) => {
          const im = new Image();
          im.src = src;
          await im.decode();
          return [name, im] as const;
        }),
      );
      list.forEach(([name, im], i) => {
        gl.activeTexture(gl.TEXTURE0 + i);
        gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
        for (const wrap of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T])
          gl.texParameteri(gl.TEXTURE_2D, wrap, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, im);
        gl.uniform1i(where(name), i);
      });
    },
  };
}

/** Keeps a canvas matched to its box. */
export function fit(canvas: HTMLCanvasElement, gl: WebGLRenderingContext, cap: number, then: () => void) {
  const watch = new ResizeObserver(() => {
    const scale = Math.min(window.devicePixelRatio || 1, cap);
    canvas.width = Math.max(1, Math.round(canvas.clientWidth * scale));
    canvas.height = Math.max(1, Math.round(canvas.clientHeight * scale));
    gl.viewport(0, 0, canvas.width, canvas.height);
    then();
  });
  watch.observe(canvas);
  return watch;
}
