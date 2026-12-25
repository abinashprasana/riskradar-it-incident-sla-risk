import { int, page, pct } from "@/lib/data";

const S = page.study;
const from = new Date(S.test_from).toLocaleDateString("en-GB", { dateStyle: "long", timeZone: "UTC" });

export function Limits() {
  return (
    <section id="limits" className="wrap limits">
      <header className="head">
        <h2>What the picture can’t show</h2>
      </header>
      <ul className="limit-list">
        <li><strong>One organisation per log.</strong> Another help desk would need its own model.</li>
        <li><strong>The prices are mine.</strong> No log records an escalation working, so I assumed it prevents
          half the misses it targets.</li>
        <li><strong>The second log is a narrow check.</strong> It covers {int(page.study.bpi_tickets)} Volvo IT
          tickets, and I had to define “late” myself, as over ten days.</li>
        <li><strong>It has never run live.</strong> Behaviour shifted between months in this data. A live version
          would need watching and regular refitting.</li>
        <li><strong>It is for sorting a queue, not judging people.</strong> Some inputs name teams and staff. They
          should never be used to score anyone.</li>
      </ul>
      <div className="method">
        <h3>How it was tested</h3>
        <ol>
          <li><b>{int(S.tickets)}</b> real tickets from a public ServiceNow log, opened March to May 2016.</li>
          <li><b>{int(S.moments)}</b> moments examined: each ticket as it looked after every event.</li>
          <li>The model learned from earlier tickets and was tested on <b>{int(S.test_tickets)}</b> opened
            from {from}. {pct(S.breach_rate)} of those missed their deadline.</li>
          <li>Splitting tickets at random instead would have shown {S.random_split_auc.toFixed(2)} rather than{" "}
            {page.evidence.uci.auc.toFixed(2)}. That gap is why I split by date.</li>
        </ol>
      </div>
    </section>
  );
}
