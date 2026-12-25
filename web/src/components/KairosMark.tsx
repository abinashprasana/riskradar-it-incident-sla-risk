"use client";

import { useId } from "react";

/**
 * A clock face cut by a K. The two arms are its hands, and the slice they open is the kairos:
 * the gap in ordinary time when acting still helps. Solid shapes, so it survives at 16 pixels;
 * `icon.svg` is the same drawing with wider cuts for the smallest sizes.
 *
 * `intro` plays it once: both hands start together at twelve, sweep apart, and the slice between
 * them lights and slides out. On hover (see .brand) the slice closes and opens again.
 */
export function KairosMark({ size = 34, intro = false }: { size?: number; intro?: boolean }) {
  const id = useId();
  return (
    <svg width={size} height={(size * 64) / 68} viewBox="0 0 68 64" aria-hidden="true"
      className={intro ? "mark mark-intro" : "mark"}>
      <mask id={`${id}k`} maskUnits="userSpaceOnUse" x="0" y="0" width="68" height="64">
        <path d="M0 0H68V64H0z" fill="#fff" />
        <g stroke="#000" strokeWidth="6">
          <path d="M20 -2V66" className="mark-stem" />
          <path d="M20 32H90" className="mark-hand mark-hand-a" />
          <path d="M20 32H90" className="mark-hand mark-hand-b" />
        </g>
      </mask>
      <clipPath id={`${id}slice`}><path d="M23 32 73 -17V81z" /></clipPath>
      <clipPath id={`${id}rest`}><path clipRule="evenodd" d="M0 0H68V64H0zM23 32 73 -17V81z" /></clipPath>
      <g mask={`url(#${id}k)`}>
        <circle cx="32" cy="32" r="31" fill="currentColor" clipPath={`url(#${id}rest)`} />
        <circle cx="32" cy="32" r="31" clipPath={`url(#${id}slice)`} className="mark-slice" />
        {intro && <circle cx="32" cy="32" r="31" fill="currentColor" className="mark-whole" />}
      </g>
    </svg>
  );
}
