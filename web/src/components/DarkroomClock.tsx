"use client";

import { useId, useRef } from "react";

export type Mark = { at: number; active?: boolean; kairos?: boolean };

type Props = {
  /** Value at one full turn of the dial. */
  max: number;
  value: number;
  /** Numbers printed on the dial. */
  numerals: number[];
  minor?: number;
  marks?: Mark[];
  caption: string;
  /** Makes the dial a slider over whole numbers from 1 to `max`. */
  onTurn?: (value: number) => void;
  label: string;
  valueText: string;
};

const HAND = "M97.4 118 98.4 58 100 49l1.6 9 1 60z";

const polar = (turn: number, r: number) => {
  const a = turn * 2 * Math.PI - Math.PI / 2;
  // Rounded so the server and the browser print the same markup.
  return [+(100 + r * Math.cos(a)).toFixed(2), +(100 + r * Math.sin(a)).toFixed(2)] as const;
};

export function DarkroomClock({
  max, value, numerals, minor = 60, marks = [], caption, onTurn, label, valueText,
}: Props) {
  const svg = useRef<SVGSVGElement>(null);
  const id = useId();
  const angle = ((value / max) * 360).toFixed(2);

  const turnTo = (e: React.PointerEvent) => {
    if (!onTurn || !svg.current) return;
    const b = svg.current.getBoundingClientRect();
    const a = Math.atan2(e.clientY - b.top - b.height / 2, e.clientX - b.left - b.width / 2);
    const turn = (a / (2 * Math.PI) + 1.25) % 1;
    onTurn(Math.round(turn * max) || max);
  };

  const onKeyDown = (e: React.KeyboardEvent) => {
    const next = {
      ArrowRight: value + 1, ArrowUp: value + 1, ArrowLeft: value - 1, ArrowDown: value - 1,
      Home: 1, End: max,
    }[e.key];
    if (next === undefined || !onTurn) return;
    e.preventDefault();
    onTurn(Math.min(max, Math.max(1, next)));
  };

  const slider = onTurn && {
    role: "slider", tabIndex: 0, "aria-valuemin": 1, "aria-valuemax": max,
    "aria-valuenow": value, "aria-valuetext": valueText, onKeyDown,
    onPointerDown: (e: React.PointerEvent) => {
      e.currentTarget.setPointerCapture(e.pointerId);
      turnTo(e);
    },
    onPointerMove: (e: React.PointerEvent) => e.buttons && turnTo(e),
  };

  return (
    <svg
      ref={svg} viewBox="0 0 200 200" className={onTurn ? "clock clock-turns" : "clock"}
      role="img" aria-label={onTurn ? label : `${label}: ${valueText}`} {...slider}
    >
      <defs>
        <linearGradient id={`${id}rim`} x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#8a6a58" /><stop offset=".45" stopColor="#2b1a14" /><stop offset="1" stopColor="#0e0705" />
        </linearGradient>
        <radialGradient id={`${id}face`} cx=".42" cy=".36" r=".75">
          <stop offset="0" stopColor="#fff1d6" /><stop offset=".6" stopColor="#ffe0b0" /><stop offset="1" stopColor="#e9b983" />
        </radialGradient>
      </defs>
      <circle cx="100" cy="100" r="98" fill={`url(#${id}rim)`} />
      <circle cx="100" cy="100" r="91" fill="#150a07" />
      <circle cx="100" cy="100" r="89" fill={`url(#${id}face)`} />
      {Array.from({ length: minor }, (_, i) => {
        const [x1, y1] = polar(i / minor, 85);
        const [x2, y2] = polar(i / minor, i % 5 ? 81 : 77);
        return <line key={i} x1={x1} y1={y1} x2={x2} y2={y2} className="clock-tick" />;
      })}
      {numerals.map((n) => {
        const [x, y] = polar(n / max, 62);
        return (
          <text key={n} x={x} y={y} className={n > 99 ? "clock-num clock-num-long" : "clock-num"} dominantBaseline="central">{n}</text>
        );
      })}
      <text x="100" y="138" className="clock-caption">{caption}</text>
      {marks.map((m, i) => {
        const [x, y] = polar(m.at / max, 83);
        return (
          <g key={i} className={m.active ? "clock-mark is-past" : "clock-mark"}>
            {m.kairos && <circle cx={x} cy={y} r="8.5" className="clock-kairos" />}
            <circle cx={x} cy={y} r="3.8" />
          </g>
        );
      })}
      <g className="clock-hand clock-hand-shadow" style={{ transform: `translate(2px, 3px) rotate(${angle}deg)` }}>
        <path d={HAND} />
      </g>
      <g className="clock-hand" style={{ transform: `rotate(${angle}deg)` }}>
        <path d={HAND} />
        <circle cx="100" cy="100" r="6.5" />
      </g>
      <path d="M30 62A80 80 0 0 1 128 25 96 96 0 0 0 30 62" className="clock-glass" />
    </svg>
  );
}
