import { useSyncExternalStore } from "react";

/** One room, one light. Safelight shows what the model knew; white light shows what happened. */
let on = false;
let settledAt = 0;
const listeners = new Set<() => void>();

const FADE_MS = 650; // matches --fade in globals.css

export function toggleLight() {
  // One change per fade, so the red room can never be made to flash (WCAG 2.3.1).
  if (performance.now() < settledAt) return;
  settledAt = performance.now() + FADE_MS;
  on = !on;
  document.documentElement.dataset.light = on ? "white" : "safe";
  listeners.forEach((l) => l());
}

export function useLight() {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
    () => on,
    () => false,
  );
}

const QUERY = "(prefers-reduced-motion: reduce)";
export function useReducedMotion() {
  return useSyncExternalStore(
    (l) => {
      const m = window.matchMedia(QUERY);
      m.addEventListener("change", l);
      return () => m.removeEventListener("change", l);
    },
    () => window.matchMedia(QUERY).matches,
    () => false,
  );
}
