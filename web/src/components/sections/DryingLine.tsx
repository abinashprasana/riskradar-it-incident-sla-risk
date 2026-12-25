import { KairosMark } from "@/components/KairosMark";
import { REPO } from "@/lib/data";

const PRINTS = [
  { href: REPO, art: "contact", title: "The code", text: "Every script, test and result" },
  { href: `${REPO}/blob/main/docs/MODEL_CARD.md`, art: "on", title: "Model card", text: "What it is for, and not for" },
  { href: `${REPO}/blob/main/docs/RESEARCH_NOTES.md`, art: "off", title: "Research notes", text: "What broke and how I fixed it" },
];

export function DryingLine() {
  return (
    <footer className="drying">
      <svg className="rope" viewBox="0 0 1000 60" preserveAspectRatio="none" aria-hidden="true">
        <path d="M0 8Q500 62 1000 14" />
      </svg>
      <div className="wrap prints">
        {PRINTS.map((p) => (
          <a key={p.title} className="hung" href={p.href}>
            <span className="peg" aria-hidden="true" />
            <span className={`hung-art hung-${p.art}`} aria-hidden="true" />
            <strong>{p.title}</strong>
            <span>{p.text}</span>
          </a>
        ))}
      </div>
      <div className="wrap colophon">
        <a className="brand" href="#top"><KairosMark size={44} /> KAIROS</a>
        <p>
          <em>Kairos</em> is Greek for the right moment, as opposed to <em>chronos</em>, the time on the clock.
          A study by Abinash Prasana Selvanathan.
        </p>
      </div>
    </footer>
  );
}
