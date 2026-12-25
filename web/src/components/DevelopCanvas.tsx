"use client";

import { useEffect, useRef, useState } from "react";
import { DEVELOP, fit, NOISE, setup } from "@/lib/gl";
import { useReducedMotion } from "@/lib/light";

type Props = {
  /** 0 is blank paper, 1 a finished print. */
  develop: number;
  /** 0 shows the phone on its hook, 1 off it; between, both exposures at once. */
  exposure: number;
  white: boolean;
  alt: string;
};

const FRAG = `precision mediump float;
varying vec2 uv; uniform sampler2D onHook, offHook;
uniform float dev, mixv, white, ripple, time;
${NOISE}${DEVELOP}
void main(){
  vec2 d=uv-.5; float r=length(d);
  vec2 q=uv+ripple*.006*vec2(sin(r*46.-time*5.),cos(r*38.-time*4.))*(1.-r);
  float g=mix(texture2D(onHook,q).r,texture2D(offHook,q).r,mixv);
  float v=develop(g,dev,uv);
  vec3 paper=mix(vec3(1.,.50,.33),vec3(.965,.945,.905),white);
  vec3 ink=mix(vec3(.10,.015,.01),vec3(.075,.065,.06),white);
  vec3 c=mix(ink,paper,v);
  c+=ripple*.10*smoothstep(.75,1.,sin(r*46.-time*5.))*(1.-r)*paper;
  gl_FragColor=vec4(c,1.);
}`;

export function DevelopCanvas({ develop, exposure, white, alt }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const reduced = useReducedMotion();
  const target = useRef({ develop, exposure, white: +white, still: false });
  const wake = useRef<() => void>(() => {});
  const [ready, setReady] = useState(false);

  useEffect(() => {
    target.current = { develop, exposure, white: +white, still: reduced };
    wake.current();
  }, [develop, exposure, white, reduced]);

  useEffect(() => {
    const el = canvas.current!;
    const stage = setup(el, FRAG);
    if (!stage) return; // the plain images underneath stay visible
    const { gl, set, draw } = stage;
    let frame = 0;
    let alive = true;
    let last = 0;
    let watch: ResizeObserver | undefined;
    const now = { develop: 0, exposure: target.current.exposure, white: target.current.white, ripple: 0 };

    const tick = (t: number) => {
      frame = 0;
      const dt = Math.min(0.05, (t - last) / 1000 || 0.016);
      last = t;
      const to = target.current;
      const ease = to.still ? 1 : 1 - Math.exp(-3.5 * dt);
      const gap = Math.abs(to.develop - now.develop) + Math.abs(to.exposure - now.exposure);
      now.develop += (to.develop - now.develop) * ease;
      now.exposure += (to.exposure - now.exposure) * ease;
      now.white += (to.white - now.white) * (to.still ? 1 : 1 - Math.exp(-6 * dt));
      // A print out of the bath has no liquid to stir.
      const stir = to.still || to.white ? 0 : Math.min(1, gap * 4);
      now.ripple += (stir - now.ripple) * Math.min(1, dt * 3);
      set("dev", now.develop);
      set("mixv", now.exposure);
      set("white", now.white);
      set("ripple", now.ripple);
      set("time", (t / 1000) % 1000);
      draw();
      // Nothing is drawn once the print has settled.
      if (gap > 0.002 || now.ripple > 0.01 || Math.abs(to.white - now.white) > 0.004) kick();
    };
    const kick = () => {
      if (alive && !frame) frame = requestAnimationFrame(tick);
    };

    stage
      .textures({ onHook: "/art/phone-on-hook.webp", offHook: "/art/phone-off-hook.webp" })
      .then(() => {
        if (!alive) return;
        wake.current = kick;
        watch = fit(el, gl, 2, kick);
        setReady(true);
      })
      .catch(() => {});

    const lost = () => setReady(false);
    el.addEventListener("webglcontextlost", lost);
    return () => {
      alive = false;
      cancelAnimationFrame(frame);
      watch?.disconnect();
      wake.current = () => {};
      el.removeEventListener("webglcontextlost", lost);
    };
  }, []);

  return (
    <div className="print" role="img" aria-label={alt}>
      {!ready && (
        <div className="print-plain">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src="/art/phone-on-hook.webp" alt="" style={{ opacity: develop }} />
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src="/art/phone-off-hook.webp" alt="" style={{ opacity: develop * exposure }} />
        </div>
      )}
      <canvas ref={canvas} style={{ opacity: ready ? 1 : 0 }} />
    </div>
  );
}
