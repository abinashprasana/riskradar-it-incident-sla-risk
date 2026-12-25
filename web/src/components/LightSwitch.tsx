"use client";

import { toggleLight, useLight } from "@/lib/light";

/** The switch in the header, and the same switch wherever a section invites its use. */
export function LightSwitch({ label = "White light" }: { label?: string }) {
  const on = useLight();
  return (
    <button type="button" role="switch" aria-checked={on} className="switch" onClick={toggleLight}>
      <span className="switch-plate" aria-hidden="true">
        <span className="switch-lever" />
      </span>
      <span>{label}</span>
    </button>
  );
}

export function RevealButton({ dark, lit }: { dark: string; lit: string }) {
  const on = useLight();
  return (
    <button type="button" className="btn" onClick={toggleLight}>
      {on ? lit : dark}
    </button>
  );
}
