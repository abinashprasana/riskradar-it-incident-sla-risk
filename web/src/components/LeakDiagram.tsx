/**
 * What each leak let through, drawn as light. Time runs left to right in all four, so a ray
 * that travels left is something arriving from the future. Sealing the leak cuts the ray.
 */
const row = (n: number, f: (i: number) => React.ReactNode) => Array.from({ length: n }, (_, i) => f(i));

const Axis = ({ from, to }: { from: string; to: string }) => (
  <>
    <path d="M10 92H310" className="lk-axis" />
    <text x="10" y="112">{from}</text>
    <text x="310" y="112" textAnchor="end">{to}</text>
  </>
);

const DIAGRAMS = [
  // Every bar must end inside the closing window, so the early starters are all long ones.
  <>
    <rect x="248" y="6" width="62" height="86" className="lk-window" />
    {[[24, 284], [52, 262], [86, 298], [252, 268], [262, 304]].map(([a, b], i) => (
      <path key={i} d={`M${a} ${18 + i * 16}H${b}`} className={i < 3 ? "lk-bar lk-late lk-gone" : "lk-bar"} />
    ))}
    <Axis from="opened early" to="all closed here" />
  </>,
  // A value typed at event 5 turns up at event 1.
  <>
    {row(8, (i) => (
      <rect key={i} x={12 + i * 38} y="50" width="26" height="30" className={i > 3 ? "lk-box lk-full" : "lk-box"} />
    ))}
    <path d="M177 46C150 6 60 6 27 42" className="lk-ray" />
    <path d="M20 58h10v14H20z" className="lk-ghost" />
    <Axis from="event 1" to="event 8" />
  </>,
  // Arrivals that were skipped until sealed.
  <>
    {row(12, (i) => (
      <circle key={i} cx={22 + i * 25} cy="62" r="8" className={[2, 5, 6, 10].includes(i) ? "lk-dot lk-skip" : "lk-dot"} />
    ))}
    <path d="M300 34C230 4 170 8 150 48" className="lk-ray" />
    <Axis from="earlier arrivals" to="later" />
  </>,
  // A flag raised at the end is already flying at the start.
  <>
    <path d="M298 88V34h-26l7 10-7 10h26" className="lk-flag" />
    <path d="M22 88V34h26l-7 10 7 10H22" className="lk-flag lk-early" />
    <path d="M262 40C200 8 110 8 58 40" className="lk-ray" />
    <Axis from="first event" to="how it was solved" />
  </>,
];

export function LeakDiagram({ which }: { which: number }) {
  return <svg viewBox="0 0 320 118" className="lk" aria-hidden="true">{DIAGRAMS[which]}</svg>;
}
