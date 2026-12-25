"use client";

import { useState } from "react";
import { DarkroomClock } from "@/components/DarkroomClock";
import { int, page, pct } from "@/lib/data";

const COSTS = page.act.by_cost;
type Price = keyof typeof COSTS;
const PRICES: { id: Price; label: string }[] = [
  { id: "cheap", label: "A twentieth" },
  { id: "reference", label: "A tenth" },
  { id: "expensive", label: "A fifth" },
];
const TOP = Math.max(...Object.values(COSTS).flatMap((c) => c.steps.map((s) => s.hi)));

export function PullThePrint() {
  const [price, setPrice] = useState<Price>("reference");
  const [k, setK] = useState(1);
  const { steps } = COSTS[price];
  const s = steps[k - 1];
  const best = steps.reduce((a, b) => (b.saving > a.saving ? b : a));
  const sure = s.lo > 0;
  const { alarm } = page.act;

  return (
    <section id="pull" className="wrap pull">
      <header className="head">
        <h2>When to pull the print</h2>
        <p>
          Escalating a ticket costs something, and so does a missed deadline. Turn the clock to choose when
          you act, and see whether the model’s advice beats the simplest rule available: escalate
          everything, or nothing.
        </p>
      </header>

      <div className="pull-clock">
        <DarkroomClock max={8} minor={40} value={k} numerals={[1, 2, 3, 4, 5, 6, 7, 8]} caption="events"
          onTurn={setK} label="Act after this many events" valueText={`Event ${k}, saves ${pct(s.saving, 1)}`} />
        <p className="hint">Drag the hand, or use the arrow keys</p>
      </div>

      <div className="pull-panel">
        <fieldset className="tabs">
          <legend>One escalation costs this much of a missed deadline</legend>
          {PRICES.map((p) => (
            <button key={p.id} type="button" aria-pressed={p.id === price} onClick={() => setPrice(p.id)}>
              {p.label}
            </button>
          ))}
        </fieldset>

        <p className="saving" aria-live="polite">
          <b>{pct(Math.max(0, s.saving), 1)}</b>
          <span>
            saved by acting at event {k}, on the {int(s.n)} tickets that got there. The likely range is{" "}
            {pct(s.lo, 1)} to {pct(s.hi, 1)}{sure ? "." : ", so don’t count on it."}
          </span>
        </p>

        <div className="bars">
          {steps.map((d) => (
            <button type="button" key={d.k} aria-pressed={d.k === k} onClick={() => setK(d.k)}
              aria-label={`Event ${d.k}: ${pct(d.saving, 1)} saved`}>
              <span className="bar-track">
                <span className="bar" data-sure={d.lo > 0 || undefined}
                  style={{ height: `${(Math.max(0, d.saving) / TOP) * 100}%` }} />
              </span>
              {d.k}
            </button>
          ))}
        </div>
        <p className="fine">
          At this price the biggest saving comes at event {best.k}. Hollow bars can’t be told apart from no
          saving.
        </p>
      </div>

      <p className="finding">
        <strong>Better still, don’t fix the moment.</strong> At a tenth, letting each ticket raise its own
        alarm whenever its score reaches {Math.round(alarm.tau_star * 100)} saves {pct(alarm.saving, 1)}. It
        catches {pct(alarm.recall)} of missed deadlines, and {pct(alarm.precision)} of its alarms are right.
        All of this assumes an escalation prevents half the misses it targets; the logs can’t tell me that.
      </p>
    </section>
  );
}
