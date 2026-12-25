import { page, pct, signed } from "@/lib/data";

const U = page.evidence.uci;
const B = page.evidence.bpi;
const range = (d: { lo: number; hi: number }) => `${signed(d.lo)} to ${signed(d.hi)}`;

const SLIDES = [
  {
    figure: signed(U.vs_original.value),
    unit: "AUC, against my first set-up",
    title: "A blend of three models did best",
    text: "Boosted trees, a random forest and a plain logistic regression, averaged. A small gain over my first set-up, but a real one.",
    more: `I compared ${U.candidates} set-ups using earlier months only, then opened the test months once. The average AUC went from ${U.auc_original.toFixed(3)} to ${U.auc.toFixed(3)} (95% interval of the gain ${range(U.vs_original)}). On the Volvo log a random forest was chosen, and its gain of ${signed(B.vs_original.value)} is not clear of zero.`,
  },
  {
    figure: signed(U.gru.value),
    unit: "AUC, against the blend",
    title: "Reading events in order didn’t help",
    text: "A neural network that reads the whole history in sequence came second to simple summaries of it.",
    more: `Against the chosen blend, the GRU’s AUC was ${signed(U.gru.value)} (95% interval ${range(U.gru)}) on the main log. On the Volvo log it was ${signed(B.gru.value)}, too uncertain to call. Adding it to the blend changed the main result by ${signed(U.blend.value, 4)}.`,
  },
  {
    figure: pct(U.share_long.scored),
    unit: `scored, ${pct(U.share_long.true)} true`,
    title: "It underrates slow burners",
    text: `At the first event, tickets that turned out long scored ${pct(U.share_long.scored)} on average. ${pct(U.share_long.true)} of them missed. Use a score to sort the queue, not as a percentage.`,
    more: `Across everything the average is right: ${pct(U.share.scored)} scored, ${pct(U.share.true)} true, counting a ticket once for each event it reached. The error sits with the slow ones. Three standard corrections were tried and none lowered the overall calibration error of ${U.ece.uncalibrated.toFixed(3)}. They did help on the Volvo log, from ${B.ece.uncalibrated.toFixed(3)} to about ${B.ece.beta.toFixed(3)}.`,
  },
  {
    figure: pct(U.coverage.standard.coverage),
    unit: "right, where 90% was promised",
    title: `Its “90% sure” is really ${pct(U.coverage.standard.coverage)}`,
    text: `And for tickets that miss their deadline it is only ${pct(U.coverage.standard.coverage_breach)}. The later months behave differently from the ones it learned from.`,
    more: `Setting limits separately for each outcome gets to ${pct(U.coverage.label_conditional.coverage, 1)} overall and ${pct(U.coverage.label_conditional.coverage_breach, 1)} for missed deadlines. An adaptive version did worse at ${pct(U.coverage.adaptive.coverage, 1)}. None reaches the promised 90%.`,
  },
];

export function LightTable() {
  return (
    <section id="light-table" className="table-section">
      <div className="wrap">
        <header className="head">
          <h2>On the light table</h2>
          <p>Four things I checked closely, including the ones that didn’t go my way. AUC is the test strip’s
            “right one of the two” score, out of 1.</p>
        </header>
        <div className="slides">
          {SLIDES.map((s) => (
            <article key={s.title} className="slide">
              <p className="slide-window"><b>{s.figure}</b>{s.unit}</p>
              <h3>{s.title}</h3>
              <p>{s.text}</p>
              <details>
                <summary>The detail</summary>
                <p>{s.more}</p>
              </details>
            </article>
          ))}
        </div>
      </div>
    </section>
  );
}
