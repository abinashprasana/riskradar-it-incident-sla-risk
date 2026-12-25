"use client";

import { useState } from "react";
import { LeakDiagram } from "@/components/LeakDiagram";
import { int, page, pct } from "@/lib/data";

const L = page.leaks;
const auc = (v: number) => v.toFixed(2);

const LEAKS = [
  {
    title: "A sample that gave itself away",
    text: `The second log only includes tickets that closed within the same three weeks or so. Anything opened well before that had to be a long, late one: all ${int(L.bpi_sampling!.tickets)} of the early tickets missed their deadline. The opening date was the answer.`,
    fix: `I now start where that stops being true. Accuracy on that log fell from ${auc(L.bpi_sampling!.auc_before)} to ${auc(L.bpi_sampling!.auc_after)}, which is the honest figure.`,
  },
  {
    title: "Blanks filled in from the future",
    text: `When a field was empty at the start, the code borrowed the first value that turned up later. ${int(L.late_fields.tickets)} tickets were being read with details nobody had typed yet.`,
    fix: "Each moment now uses only what was on the ticket at that moment. A test checks it by cutting the log short.",
  },
  {
    title: "Tickets missing from the count",
    text: `One input counts how many tickets are arriving. It skipped ${int(L.arrivals.tickets)} that were resolved straight away, and you could only know to skip them after the fact.`,
    fix: "Every ticket now counts the moment it arrives.",
  },
  {
    title: "A flag about the ending",
    text: `One column records whether a knowledge article helped solve the ticket. In this log it is already filled in at the first event for ${pct(L.knowledge.true_from_start)} of the tickets that end up with it.`,
    fix: `Removed. Accuracy didn’t suffer: ${L.knowledge.auc_before.toFixed(3)} with it, ${L.knowledge.auc_after.toFixed(3)} without.`,
  },
];

export function LightLeaks() {
  const [sealed, setSealed] = useState<boolean[]>(LEAKS.map(() => false));
  const count = sealed.filter(Boolean).length;
  return (
    <section id="light-leaks" className="wrap leaks">
      <header className="head">
        <h2>Light leaks</h2>
        <p>
          A pinhole in a darkroom fogs the film, and you only notice later. Data does the same when something
          from the future slips in. My first version scored {auc(page.study.v1_auc)} because it was reading the
          answers. These four were harder to spot.
        </p>
      </header>
      <div className="film">
        {LEAKS.map((l, i) => (
          <article key={l.title} className="neg" data-sealed={sealed[i] || undefined}>
            <span className="fog" aria-hidden="true" />
            <LeakDiagram which={i} />
            <h3>{l.title}</h3>
            <p>{l.text}</p>
            <p className="fix" hidden={!sealed[i]}>{l.fix}</p>
            <button type="button" className="btn btn-small" aria-pressed={sealed[i]}
              onClick={() => setSealed((s) => s.map((v, j) => (j === i ? !v : v)))}>
              {sealed[i] ? "Sealed" : "Seal it"}
            </button>
          </article>
        ))}
      </div>
      <p className="hint" aria-live="polite">
        {count === LEAKS.length ? "All four sealed. The room is dark again." : `${count} of ${LEAKS.length} sealed`}
      </p>
    </section>
  );
}
