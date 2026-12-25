"use client";

import { useEffect, useRef, useState } from "react";
import { DEVELOP, fit, NOISE, setup } from "@/lib/gl";
import { useLight, useReducedMotion } from "@/lib/light";

/**
 * The room photograph with depth. A second image says how near each point is, so near things
 * can slide further than far ones as the viewpoint moves. Everything pivots about the wall
 * clock, which lets the drawn dial on top of it stay still.
 *
 * The print in the tray develops here too, and the liquid moves where it is touched.
 */
const FRAG = `precision highp float;
varying vec2 uv; uniform sampler2D safeRoom, whiteRoom, depth, onHook, offHook;
uniform vec2 view, touch; uniform float white, dev, stir, time;
const float PIVOT=.2;
${NOISE}${DEVELOP}
void main(){
  // Walk from near to far until the line of sight meets something, so near edges hide what is
  // behind them instead of printing twice.
  float near=1.,far=0.; vec2 s=uv;
  for(int i=0;i<16;i++){
    float h=1.-float(i)/15.;
    if(texture2D(depth,uv+view*(h-PIVOT)).r>=h){ far=h; break; }
    near=h;
  }
  for(int i=0;i<4;i++){
    float h=(near+far)*.5;
    if(texture2D(depth,uv+view*(h-PIVOT)).r>=h) far=h; else near=h;
  }
  s=uv+view*(far-PIVOT);

  // The surface of the developer, a trapezoid measured on the photograph.
  float ty=(s.y-.690)/.140;
  float half_=mix(.130,.171,ty);
  float wet=smoothstep(0.,.06,ty)*smoothstep(1.,.95,ty)*smoothstep(1.,.95,abs(s.x-.591)/half_);
  vec2 away=(s-touch)*vec2(1.,2.6);
  float r=length(away);
  float wave=sin(r*190.-time*8.)*exp(-r*16.)*stir*wet;
  s+=wave*.0022*normalize(away+1e-4);

  vec3 c=mix(texture2D(safeRoom,s).rgb,texture2D(whiteRoom,s).rgb,white);
  c+=max(wave,0.)*mix(vec3(.55,.17,.07),vec3(.3,.27,.22),white);

  // The sheet of paper: back into its own flat coordinates, then develop it.
  vec2 b=(s-vec2(.4849,.7065))/vec2(.2129,.1144);
  float w=mix(.782,1.,b.y);
  vec2 q=vec2((b.x-mix(.0984,0.,b.y))/w,b.y/w);
  vec2 e=smoothstep(vec2(.03,.05),vec2(.045,.08),q)*smoothstep(vec2(.03,.05),vec2(.045,.08),1.-q);
  if(e.x*e.y>0.){
    vec2 t=vec2(q.x,.29+q.y*.55);
    float v=develop((texture2D(onHook,t).r+texture2D(offHook,t).r)*.5,dev,q);
    c=mix(c,vec3(.05,.015,.01),(1.-v)*e.x*e.y*.94);
  }
  gl_FragColor=vec4(c,1.);
}`;

const REACH = 0.015; // the most the nearest thing can move, as a share of the picture
const SECONDS = 9;

export function RoomCanvas({ developing }: { developing: boolean }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const lit = useLight();
  const still = useReducedMotion();
  const to = useRef({ developing, white: +lit, still });
  const wake = useRef<() => void>(() => {});
  const [ready, setReady] = useState(false);

  useEffect(() => {
    to.current = { developing, white: +lit, still };
    wake.current();
  }, [developing, lit, still]);

  useEffect(() => {
    const el = canvas.current!;
    const hero = el.closest("section")!;
    const stage = setup(el, FRAG);
    if (!stage) return; // the plain photographs stay
    const { gl, set, draw } = stage;
    let frame = 0;
    let alive = true;
    let onScreen = true;
    let last = 0;
    let watch: ResizeObserver | undefined;
    const now = { x: 0, y: 0, white: to.current.white, dev: 0, stir: 0 };
    const aim = { x: 0, y: 0 };
    const touch = { x: 0.59, y: 0.76 };

    const tick = (t: number) => {
      frame = 0;
      const dt = Math.min(0.05, (t - last) / 1000 || 0.016);
      last = t;
      const { still, white, developing } = to.current;
      const ax = still ? 0 : aim.x;
      const ay = still ? 0 : aim.y;
      const ease = still ? 1 : 1 - Math.exp(-5 * dt);
      now.x += (ax - now.x) * ease;
      now.y += (ay - now.y) * ease;
      now.white += (white - now.white) * (still ? 1 : 1 - Math.exp(-6 * dt));
      now.dev = still ? 1 : developing ? Math.min(1, now.dev + dt / SECONDS) : now.dev;
      now.stir *= Math.exp(-1.1 * dt);
      set("view", now.x * REACH, now.y * REACH);
      set("touch", touch.x, touch.y);
      set("white", now.white);
      set("dev", now.dev);
      set("stir", now.stir);
      set("time", (t / 1000) % 1000);
      draw();
      const moving = Math.abs(ax - now.x) + Math.abs(ay - now.y) > 0.002;
      if (moving || now.stir > 0.02 || Math.abs(white - now.white) > 0.004 || (developing && now.dev < 1))
        kick();
    };
    const kick = () => {
      if (alive && onScreen && !frame) frame = requestAnimationFrame(tick);
    };

    const move = (e: PointerEvent) => {
      if (to.current.still) return;
      const h = hero.getBoundingClientRect();
      if (e.pointerType === "mouse") {
        aim.x = ((e.clientX - h.left) / h.width) * 2 - 1;
        aim.y = ((e.clientY - h.top) / h.height) * 2 - 1;
      }
      const b = el.getBoundingClientRect();
      const x = (e.clientX - b.left) / b.width;
      const y = (e.clientY - b.top) / b.height;
      if (y > 0.69 && y < 0.83 && Math.abs(x - 0.591) < 0.16) {
        touch.x = x;
        touch.y = y;
        now.stir = 1;
      }
      kick();
    };
    const leave = () => {
      aim.x = aim.y = 0;
      kick();
    };
    // Without a mouse, scrolling past the room is what moves the viewpoint.
    const scroll = () => {
      if (window.matchMedia("(hover: hover)").matches) return;
      const h = hero.getBoundingClientRect();
      aim.y = Math.max(-1, Math.min(1, (-h.top / h.height) * 2));
      kick();
    };

    stage
      .textures({
        safeRoom: "/art/room-safe.webp", whiteRoom: "/art/room-white.webp", depth: "/art/room-depth.webp",
        onHook: "/art/phone-on-hook.webp", offHook: "/art/phone-off-hook.webp",
      })
      .then(() => {
        if (!alive) return;
        wake.current = kick;
        watch = fit(el, gl, 1.5, kick);
        setReady(true);
      })
      .catch(() => {});

    const io = new IntersectionObserver(([e]) => {
      onScreen = e.isIntersecting;
      kick();
    });
    io.observe(el);
    const lost = () => setReady(false);
    hero.addEventListener("pointermove", move);
    hero.addEventListener("pointerdown", move);
    hero.addEventListener("pointerleave", leave);
    window.addEventListener("scroll", scroll, { passive: true });
    el.addEventListener("webglcontextlost", lost);
    return () => {
      alive = false;
      cancelAnimationFrame(frame);
      watch?.disconnect();
      io.disconnect();
      wake.current = () => {};
      hero.removeEventListener("pointermove", move);
      hero.removeEventListener("pointerdown", move);
      hero.removeEventListener("pointerleave", leave);
      window.removeEventListener("scroll", scroll);
      el.removeEventListener("webglcontextlost", lost);
    };
  }, []);

  return <canvas ref={canvas} className="scene-room" style={{ opacity: ready ? 1 : 0 }} />;
}
