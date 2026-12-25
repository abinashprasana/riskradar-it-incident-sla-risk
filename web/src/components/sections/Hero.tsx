"use client";

import { useEffect, useState } from "react";
import { RoomCanvas } from "@/components/RoomCanvas";
import { useReducedMotion } from "@/lib/light";

const SECONDS = 9;

export function Hero() {
  const reduced = useReducedMotion();
  const [started, setStarted] = useState(false);
  useEffect(() => {
    const t = setTimeout(() => setStarted(true), 500);
    return () => clearTimeout(t);
  }, []);
  const done = started || reduced;

  return (
    <section className="hero" id="top">
      <div className="scene" aria-hidden="true">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src="/art/room-safe.webp" alt="" fetchPriority="high" width={2240} height={1260} />
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src="/art/room-white.webp" alt="" width={2240} height={1260} className="scene-white" />
        <RoomCanvas developing={done} />
        <svg className="scene-dial" viewBox="0 0 200 200">
          {Array.from({ length: 60 }, (_, i) => (
            <path key={i} d={`M100 8V${i % 5 ? 13 : 20}`} transform={`rotate(${i * 6} 100 100)`} />
          ))}
          <g className="scene-hand" style={{
            transform: `rotate(${done ? 312 : 0}deg)`,
            transitionDuration: reduced ? "0s" : `${SECONDS}s`,
          }}>
            <path d="M100 116V26" className="scene-hand-line" />
            <circle cx="100" cy="100" r="6" />
          </g>
        </svg>
      </div>
      <div className="hero-copy">
        <h1>Call it before it’s clear</h1>
        <p className="lead">
          A support ticket is like a print in the developer: every update shows a little more of the
          picture. KAIROS estimates which tickets will miss their deadline while the picture is still
          coming up, and measures how early that guess can be trusted.
        </p>
        <div className="actions">
          <a className="btn" href="#tray">Develop a ticket</a>
          <a className="btn btn-quiet" href="#contact-sheet">Open the contact sheet</a>
        </div>
        <p className="motto">Chronos is the clock. Kairos is the moment to act.</p>
      </div>
    </section>
  );
}
