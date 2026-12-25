"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { RevealButton } from "@/components/LightSwitch";
import sheet from "@/data/contact_sheet.json";
import { useLight, useReducedMotion } from "@/lib/light";

const FRAMES = (sheet.frames as [string, number, number[]][]).map(([id, y, p]) => ({ id, y, p }));
const N = FRAMES.length;
const CHASE = 50;
const BREACHED = FRAMES.reduce((n, f) => n + f.y, 0);
const BY_CHANCE = Math.round((BREACHED / N) * CHASE);

/** Frame numbers, highest score first, after k events. */
const rank = (k: number) =>
  FRAMES.map((_, i) => i).sort((a, b) => FRAMES[b].p[k - 1] - FRAMES[a].p[k - 1] || a - b);

const LEVELS = 24;
const THUMB = { w: 80, h: 60 };

/** Every blend of the two photographs a frame can need, in both lights. */
async function thumbnails() {
  const [on, off] = await Promise.all(
    ["/art/phone-on-hook.webp", "/art/phone-off-hook.webp"].map(async (src) => {
      const im = new Image();
      im.src = src;
      await im.decode();
      return im;
    }),
  );
  const make = (level: number, white: boolean) => {
    const c = document.createElement("canvas");
    c.width = THUMB.w;
    c.height = THUMB.h;
    const g = c.getContext("2d")!;
    const crop = [0, 300, 880, 660, 0, 0, THUMB.w, THUMB.h] as const;
    g.filter = "brightness(1.9) contrast(1.15)";
    g.drawImage(on, ...crop);
    g.globalAlpha = level / (LEVELS - 1);
    g.drawImage(off, ...crop);
    g.filter = "none";
    g.globalAlpha = 1;
    g.globalCompositeOperation = "multiply";
    g.fillStyle = white ? "#f6f0e4" : "#ff6a3d";
    g.fillRect(0, 0, c.width, c.height);
    return c;
  };
  return [false, true].map((w) => Array.from({ length: LEVELS }, (_, i) => make(i, w)));
}

export function ContactSheet() {
  const [k, setK] = useState(1);
  // Starts well inside the sheet, so the loupe covers neither the text above nor the edge.
  const [picked, setPicked] = useState(() => rank(1)[102]);
  const [thumbs, setThumbs] = useState<HTMLCanvasElement[][]>();
  const [width, setWidth] = useState(0);
  const canvas = useRef<HTMLCanvasElement>(null);
  const places = useRef<{ x: number; y: number }[]>([]);
  const white = useLight();
  const reduced = useReducedMotion();

  const order = useMemo(() => rank(k), [k]);
  const hits = order.slice(0, CHASE).reduce((n, i) => n + FRAMES[i].y, 0);
  const place = order.indexOf(picked);
  const frame = FRAMES[picked];

  const cols = width > 1000 ? 32 : width > 620 ? 24 : 14;
  const cw = width / cols;
  const ch = cw * 0.8;
  const rows = Math.ceil(N / cols);

  useEffect(() => {
    let alive = true;
    thumbnails().then((t) => alive && setThumbs(t)).catch(() => {});
    const watch = new ResizeObserver(([e]) => setWidth(e.contentRect.width));
    watch.observe(canvas.current!.parentElement!);
    return () => {
      alive = false;
      watch.disconnect();
    };
  }, []);

  useEffect(() => {
    if (!width) return;
    const el = canvas.current!;
    const g = el.getContext("2d")!;
    const scale = Math.min(window.devicePixelRatio || 1, 2);
    if (el.width !== Math.round(width * scale)) {
      el.width = Math.round(width * scale);
      places.current = [];
    }
    if (el.height !== Math.round(rows * ch * scale)) el.height = Math.round(rows * ch * scale);

    const goal: { x: number; y: number }[] = [];
    order.forEach((i, r) => (goal[i] = { x: (r % cols) * cw, y: Math.floor(r / cols) * ch }));
    const from = places.current.length ? places.current : goal;
    const begun = performance.now();
    const pad = Math.max(1, cw * 0.05);
    let raf = 0;

    const draw = (t: number) => {
      const s = reduced || from === goal ? 1 : Math.min(1, Math.max(0, (t - begun) / 700));
      const e = 1 - (1 - s) ** 3;
      g.setTransform(scale, 0, 0, scale, 0, 0);
      g.clearRect(0, 0, width, rows * ch);
      places.current = goal.map((b, i) => ({
        x: from[i].x + (b.x - from[i].x) * e, y: from[i].y + (b.y - from[i].y) * e,
      }));
      order.forEach((i, r) => {
        const { x, y } = places.current[i];
        const f = FRAMES[i];
        g.globalAlpha = r < CHASE ? 1 : white ? 0.62 : 0.42;
        if (thumbs)
          g.drawImage(thumbs[+white][Math.round(f.p[k - 1] * (LEVELS - 1))], x + pad, y + pad, cw - 2 * pad, ch - 2 * pad);
        g.globalAlpha = 1;
        if (white && f.y) {
          g.strokeStyle = "#ff4d74";
          g.lineWidth = Math.max(1.5, cw * 0.055);
          g.beginPath();
          g.ellipse(x + cw / 2, y + ch / 2, cw * 0.4, ch * 0.38, ((i * 7) % 5) * 0.1 - 0.2, 0.2, 6.6);
          g.stroke();
        }
      });

      // The line under the fifty you have time for.
      const full = Math.floor(CHASE / cols);
      const rest = (CHASE % cols) * cw;
      g.strokeStyle = "#ffb224";
      g.lineWidth = 2.5;
      g.beginPath();
      g.moveTo(0, (full + 1) * ch);
      g.lineTo(rest, (full + 1) * ch);
      g.lineTo(rest, full * ch);
      g.lineTo(width, full * ch);
      g.stroke();

      if (s < 1) raf = requestAnimationFrame(draw);
    };
    draw(begun);
    return () => cancelAnimationFrame(raf);
  }, [order, k, thumbs, white, width, cols, cw, ch, rows, reduced]);

  const pickAt = (e: React.PointerEvent) => {
    const b = e.currentTarget.getBoundingClientRect();
    const col = Math.min(cols - 1, Math.max(0, Math.floor((e.clientX - b.left) / cw)));
    const i = order[Math.floor((e.clientY - b.top) / ch) * cols + col];
    if (i !== undefined) setPicked(i);
  };
  const onKeyDown = (e: React.KeyboardEvent) => {
    const by = { ArrowRight: 1, ArrowLeft: -1, ArrowDown: cols, ArrowUp: -cols }[e.key];
    if (!by) return;
    e.preventDefault();
    setPicked(order[Math.min(N - 1, Math.max(0, place + by))]);
  };

  const p = frame.p[k - 1];
  const describe = `${frame.id}, ranked ${place + 1} of ${N}, risk score ${Math.round(p * 100)}${
    white ? `, deadline ${frame.y ? "missed" : "met"}` : ""}`;

  return (
    <section id="contact-sheet" className="sheet-section">
      <div className="wrap sheet-top">
        <header className="head">
          <h2>The contact sheet</h2>
          <p>
            All {N} test tickets that lasted eight events, highest score first. You have time to chase
            the {CHASE} above the amber line. Add events and watch the sheet re-sort itself.
          </p>
        </header>
        <div className="sheet-controls">
          <label className="k-slider">
            <span>Events seen: <b>{k}</b></span>
            <input type="range" min={1} max={8} value={k}
              style={{ "--at": (k - 1) / 7 } as React.CSSProperties} onChange={(e) => setK(+e.target.value)} />
          </label>
          <RevealButton dark="Switch on the light" lit="Back to safelight" />
        </div>
        <p className="tally" aria-live="polite">
          {white ? (
            <><b>{hits} of your {CHASE}</b> really missed their deadline, circled in red. Picking{" "}
              {CHASE} at random would find about {BY_CHANCE}.</>
          ) : (
            <>Red pencil can’t be seen under a red light. Switch on the white one to see which tickets really
              missed their deadline.</>
          )}
        </p>
      </div>

      <div className="wrap sheet-body">
        <div className="sheet">
          <div className="sheet-canvas" style={{ height: rows * ch || undefined }}>
            <canvas ref={canvas} tabIndex={0} role="application"
              aria-label={`Contact sheet. Use the arrow keys to move between frames. ${describe}`}
              onPointerMove={(e) => e.pointerType === "mouse" && pickAt(e)} onPointerDown={pickAt}
              onKeyDown={onKeyDown} />
            {width > 0 && (
              <div className="glass" aria-hidden="true" style={{
                transform: `translate(${((place % cols) + 0.5) * cw}px, ${(Math.floor(place / cols) + 0.5) * ch}px)`,
              }}>
                <div className="glass-print">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src="/art/phone-on-hook.webp" alt="" />
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src="/art/phone-off-hook.webp" alt="" style={{ opacity: p }} />
                  {white && frame.y === 1 && <span className="glass-ring" />}
                </div>
              </div>
            )}
          </div>
        </div>
        <aside className="loupe" aria-live="polite">
            <p className="fine">Under the loupe</p>
            <h3>{frame.id}</h3>
            <p className="loupe-score"><b>{Math.round(p * 100)}</b> rank {place + 1} of {N}</p>
            <svg viewBox="0 0 160 52" className="spark" role="img"
              aria-label={`Scores at events 1 to 8: ${frame.p.map((v) => Math.round(v * 100)).join(", ")}`}>
              <path d={frame.p.map((v, i) => `${i ? "L" : "M"}${6 + i * 21} ${47 - v * 42}`).join("")} />
              {frame.p.map((v, i) => (
                <circle key={i} cx={6 + i * 21} cy={47 - v * 42} r={i === k - 1 ? 5 : 2.2} />
              ))}
            </svg>
            <p className={white ? (frame.y ? "is-breach" : "is-met") : undefined}>
              {white ? (frame.y ? "Deadline missed" : "Deadline met") : "Outcome hidden"}
            </p>
            <p className="fine">Move over the sheet, tap a frame, or use the arrow keys.</p>
        </aside>
      </div>
    </section>
  );
}
