/**
 * The study's results, written by `scripts/export_web_data.py`.
 * No figure on the page is typed by hand; they all come through here.
 */
import page from "@/data/page.json";

export { page };
export type Story = (typeof page.stories)[number];
export type Step = { k: number; auc: number; lo: number; hi: number; n: number };

export const REPO = "https://github.com/abinashprasana/riskradar-it-incident-sla-risk";

export const pct = (v: number, digits = 0) => `${(v * 100).toFixed(digits)}%`;
export const int = (v: number) => Math.round(v).toLocaleString("en-GB");
export const signed = (v: number, digits = 3) =>
  `${v < 0 ? "−" : "+"}${Math.abs(v).toFixed(digits)}`;

// Vercel sets the production host at build time, so links and share images follow the live address.
export const SITE = `https://${process.env.VERCEL_PROJECT_PRODUCTION_URL ?? "web-azx5.vercel.app"}`;
