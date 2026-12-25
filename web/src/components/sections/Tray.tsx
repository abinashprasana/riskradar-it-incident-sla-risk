"use client";

import { useEffect, useState } from "react";
import { DarkroomClock } from "@/components/DarkroomClock";
import { DevelopCanvas } from "@/components/DevelopCanvas";
import { RevealButton } from "@/components/LightSwitch";
import { int, page, type Story } from "@/lib/data";
import { useLight, useReducedMotion } from "@/lib/light";
import { useOnScreen } from "@/lib/useOnScreen";

const TAU = page.act.alarm.tau_star;
const N = 8;
// What the red pencil draws: a tick for a deadline met, a circle for one missed.
const MARK = [
  "M60 92l10 14 21-37",
  "M50 12C20 12 7 38 9 66s20 47 44 46 41-24 39-53S72 9 42 14",
];
// The line and the pencil share one timing, so the point never leaves its mark.
const STROKE = {
  dur: "0.95s", begin: "0.75s", fill: "freeze", calcMode: "spline", keyTimes: "0;1",
  keySplines: "0.45 0.05 0.3 1",
} as const;
const score = (p: number) => Math.round(p * 100);

function verdict(s: Story) {
  if (s.kind === "caught")
    return `The deadline was missed, and the alarm had already gone off at event ${s.alarm_at}.`;
  if (s.kind === "quiet")
    return "The deadline was met, and the score never reached the alarm line. Nobody was bothered.";
  if (s.kind === "missed")
    return "The deadline was missed and the model never saw it coming. Its score stayed under the alarm line throughout.";
  return `The deadline was met. The alarm at event ${s.alarm_at} was a false one.`;
}

/** The dial runs to a round number of hours a little past the last event. */
function dial(hours: number) {
  const step = [0.1, 0.25, 0.5, 1, 2, 5, 10, 25, 50, 100, 200, 500].find((s) => hours / s < 6) ?? 1000;
  const max = step * 6;
  return { max, numerals: Array.from({ length: 6 }, (_, i) => +((i + 1) * step).toFixed(2)) };
}

export function Tray() {
  const [which, setWhich] = useState(0);
  const [k, setK] = useState(1);
  const [playing, setPlaying] = useState(false);
  const [touched, setTouched] = useState(false);
  const white = useLight();
  const reduced = useReducedMotion();
  const { ref, seen } = useOnScreen<HTMLDivElement>(0.4);

  const story = page.stories[which];
  const now = story.events[k - 1];
  const last = story.events[N - 1];
  const face = dial(last.hour);
  const alarm = story.alarm_at ? story.events[story.alarm_at - 1] : null;
  const rung = story.alarm_at !== null && k >= story.alarm_at;

  // The first ticket develops by itself once, unless the visitor got there first.
  const running = !white && (playing || (seen && !touched && !reduced && k < N));
  useEffect(() => {
    if (!running) return;
    const t = setTimeout(() => {
      setK((v) => Math.min(N, v + 1));
      if (k + 1 >= N) setPlaying(false);
    }, 1400);
    return () => clearTimeout(t);
  }, [running, k]);

  const go = (v: number) => {
    setTouched(true);
    setPlaying(false);
    setK(v);
  };

  return (
    <section id="tray" className="wrap tray" ref={ref}>
      <header className="head">
        <h2>Develop a ticket</h2>
        <p>
          These are four real tickets the model had never seen. The clock runs on their actual hours. The
          print shows only what the model has learned: a phone <strong>on its hook</strong> for a
          deadline met, <strong>off the hook</strong> for one missed, and both at once when it can’t tell.
        </p>
      </header>

      <div className="tray-stage">
        <div className="tray-pan">
          <span className="tray-photo" aria-hidden="true" />
          <div className="lift">
          <DevelopCanvas
            develop={white ? 1 : 0.3 + (0.7 * k) / N}
            exposure={white ? +story.breached : now.p}
            white={white}
            alt={
              white
                ? `Finished print: the phone is ${story.breached ? "off" : "on"} its hook.`
                : `Print after ${k} of ${N} events, ${score(now.p)}% phone off the hook.`
            }
          />
          {white && (
            <svg key={story.id} className="pencil" viewBox="0 0 100 125" aria-hidden="true">
              <path pathLength={100} d={MARK[+story.breached]} strokeDashoffset={reduced ? 0 : 101}>
                {!reduced && <animate attributeName="stroke-dashoffset" from="101" to="0" {...STROKE} />}
              </path>
              {!reduced && (
                <g className="pencil-body">
                  <image href="/art/pencil.webp" width="42" height="5.7" y="-2.85" transform="rotate(-52)" />
                  <animateMotion keyPoints="0;1" path={MARK[+story.breached]} {...STROKE} />
                </g>
              )}
            </svg>
          )}
          <span className="tongs" aria-hidden="true"><i /><i /></span>
          </div>
        </div>
      </div>

      <div className="tray-panel">
        <div className="picks" role="group" aria-label="Choose a ticket">
          {page.stories.map((s, i) => (
            <button key={s.id} type="button" className="pick" aria-pressed={i === which}
              onClick={() => { go(white ? N : 1); setWhich(i); setPlaying(!white && !reduced); }}>
              {s.id}
            </button>
          ))}
        </div>

        <div className="tray-read">
          <DarkroomClock
            max={face.max} numerals={face.numerals} value={now.hour} caption="hours"
            marks={story.events.map((e, i) => ({
              at: e.hour, active: i < k, kairos: i + 1 === story.alarm_at && k > i,
            }))}
            label="Hours since the ticket was opened" valueText={`${hourText(now.hour)}`}
          />
          <dl className="readout">
            <div>
              <dt>Risk score</dt>
              <dd className="big">{score(now.p)}<small> / 100</small></dd>
            </div>
            <div>
              <dt>Clock</dt>
              <dd>{hourText(now.hour)}</dd>
            </div>
            <div>
              <dt>Event {k} of {N}</dt>
              <dd>{now.state}{now.team ? `, with ${now.team}` : ""}</dd>
            </div>
          </dl>
        </div>

        <div className="scrub">
          <button type="button" className="btn btn-small" disabled={white}
            onClick={() => {
              setTouched(true);
              if (running) return setPlaying(false);
              if (k === N) setK(1);
              setPlaying(true);
            }}>
            {running ? "Pause" : k === N ? "Replay" : "Play"}
          </button>
          <label>
            <span className="sr-only">Event</span>
            <input type="range" min={1} max={N} value={k} disabled={white}
              style={{ "--at": (k - 1) / (N - 1) } as React.CSSProperties} onChange={(e) => go(+e.target.value)}
              aria-valuetext={`Event ${k}, ${hourText(now.hour)}, risk score ${score(now.p)}`} />
          </label>
        </div>

        <p className="note" data-on={rung || undefined}>
          {white ? (
            <>This print is finished. Go back to the safelight to develop it again, event by event.</>
          ) : rung && alarm ? (
            <><strong>Kairos: event {story.alarm_at}, {hourText(alarm.hour)}.</strong> The score passed{" "}
              {score(TAU)}, the line where raising an alarm pays off. {story.alarm_at! < N &&
                `${N - story.alarm_at!} more events were still to come, over ${int(last.hour - alarm.hour)} hours.`}</>
          ) : (
            <>{k < N ? "No alarm yet." : "No alarm went off."} It takes a score of {score(TAU)}.</>
          )}
        </p>

        <div className="reveal" aria-live="polite">
          <RevealButton dark="Switch on the light" lit="Back to safelight" />
          <p>{white ? verdict(story) : "See what really happened to this ticket."}</p>
        </div>
      </div>
    </section>
  );
}

function hourText(h: number) {
  return h < 1 ? `${Math.round(h * 60)} min` : h < 10 ? `${h.toFixed(1)} hours` : `${int(h)} hours`;
}
