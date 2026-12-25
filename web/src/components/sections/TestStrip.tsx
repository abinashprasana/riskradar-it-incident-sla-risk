"use client";

import { useState } from "react";
import { int, page, type Step } from "@/lib/data";

const LO = 0.5;
const HI = 1;
const y = (v: number) => `${((v - LO) / (HI - LO)) * 100}%`;
const of100 = (v: number) => Math.round(v * 100);

const GROUPS = {
  long: { label: "Same tickets throughout", data: page.strip.long as Step[] },
  queue: { label: "Every open ticket", data: page.strip.queue as Step[] },
};

export function TestStrip() {
  const [group, setGroup] = useState<keyof typeof GROUPS>("long");
  const { data } = GROUPS[group];
  const first = data[0];
  const last = data[7];

  return (
    <section id="test-strip" className="wrap strip-section">
      <header className="head">
        <h2>How long in the tray?</h2>
        <p>
          Printers find out with a test strip: the same patch of the picture at one exposure after another.
          Here is mine. Take one ticket that missed its deadline and one that didn’t. How often does the
          model give the higher score to the right one?
        </p>
      </header>

      <div className="tabs" role="group" aria-label="Which tickets">
        {(Object.keys(GROUPS) as (keyof typeof GROUPS)[]).map((g) => (
          <button key={g} type="button" aria-pressed={g === group} onClick={() => setGroup(g)}>
            {GROUPS[g].label}
          </button>
        ))}
      </div>

      <figure className="strip-figure">
        <div className="strip-axis" aria-hidden="true">
          {[50, 60, 70, 80, 90, 100].map((v) => (
            <span key={v} style={{ bottom: y(v / 100) }}>{v}</span>
          ))}
        </div>
        <div className="strip" aria-hidden="true">
          {data.map((d, i) => (
            <div className="strip-step" key={d.k} style={{ "--i": i } as React.CSSProperties}>
              <div className="strip-paper">
                <span className="strip-image" style={{
                  // Long tickets: one patch, repeated. Whole queue: a different patch each time.
                  backgroundPosition: group === "long" ? "46% 62%" : `${(i / 7) * 100}% 62%`,
                  opacity: Math.max(0.12, (d.auc - LO) / 0.4),
                }} />
                <span className="strip-ci" style={{ bottom: y(d.lo), height: `calc(${y(d.hi)} - ${y(d.lo)})` }} />
                <span className="strip-dot" style={{ bottom: y(d.auc) }} />
                <b className="strip-value" style={{ bottom: `calc(${y(d.hi)} + 0.5rem)` }}>{of100(d.auc)}</b>
              </div>
              <span className="strip-k">{d.k}</span>
              <span className="strip-n">{int(d.n)}</span>
            </div>
          ))}
        </div>
        <figcaption>
          <span>Events seen, and tickets that got that far. Bars show the 95% interval; 50 is a coin toss.</span>
        </figcaption>
      </figure>

      <p className="finding" aria-live="polite">
        {group === "long" ? (
          <><strong>{of100(first.auc)} times in 100 at the first event, {of100(last.auc)} by the eighth.</strong>{" "}
            These are the {last.n} test tickets that lasted eight events, so nothing changes from strip to
            strip except what the model has seen. For them, waiting really does buy accuracy.</>
        ) : (
          <><strong>{of100(first.auc)} times in 100 from the very first event.</strong> Most tickets close
            quickly, and those are easier to call. The later strips hold fewer and harder tickets, from{" "}
            {int(first.n)} down to {last.n}, so this row can’t show what waiting is worth.</>
        )}
      </p>

      <details>
        <summary>The numbers as a table</summary>
        <div className="scroll-x">
          <table>
            <thead><tr><th>Events seen</th><th>Tickets</th><th>AUC</th><th>95% interval</th></tr></thead>
            <tbody>
              {data.map((d) => (
                <tr key={d.k}><td>{d.k}</td><td>{int(d.n)}</td><td>{d.auc.toFixed(3)}</td>
                  <td>{d.lo.toFixed(3)} to {d.hi.toFixed(3)}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </section>
  );
}
