import Link from "next/link";
import { KairosMark } from "@/components/KairosMark";

export const metadata = { title: "Blank print" };

export default function NotFound() {
  return (
    <main className="wrap lost">
      <KairosMark size={112} intro />
      <h1>Nothing developed</h1>
      <p className="lead">There is no page at this address. The whole study lives on the front page.</p>
      <Link className="btn" href="/">Back to the darkroom</Link>
    </main>
  );
}
