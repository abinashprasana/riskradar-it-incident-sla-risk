"use client";

import { useEffect, useRef, useState } from "react";
import { KairosMark } from "@/components/KairosMark";
import { LightSwitch } from "@/components/LightSwitch";

const NAV = [
  ["tray", "Develop"],
  ["test-strip", "Test strip"],
  ["pull", "Timing"],
  ["contact-sheet", "Contact sheet"],
  ["light-leaks", "Leaks"],
  ["light-table", "Findings"],
  ["limits", "Limits"],
];

export function Header() {
  const [here, setHere] = useState("");
  const menu = useRef<HTMLDivElement>(null);

  useEffect(() => {
    // The section crossing a line a third of the way down is the one being read.
    const io = new IntersectionObserver(
      (es) => es.forEach((e) => e.isIntersecting && setHere(e.target.id)),
      { rootMargin: "-33% 0px -66% 0px" },
    );
    document.querySelectorAll("main > section").forEach((s) => io.observe(s));
    return () => io.disconnect();
  }, []);

  const links = NAV.map(([id, label]) => (
    <a key={id} href={`#${id}`} aria-current={here === id ? "true" : undefined}
      onClick={() => menu.current?.matches(":popover-open") && menu.current.hidePopover()}>
      {label}
    </a>
  ));

  return (
    <header className="topbar">
      <a className="brand" href="#top"><KairosMark intro /> KAIROS</a>
      <nav aria-label="Sections">{links}</nav>
      <div className="topbar-end">
        <LightSwitch />
        <button type="button" className="menu-button" popoverTarget="menu">Menu</button>
      </div>
      <div id="menu" popover="auto" ref={menu} className="menu">
        <nav aria-label="Sections">{links}</nav>
      </div>
      <span className="progress" aria-hidden="true" />
    </header>
  );
}
