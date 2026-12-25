import type { Metadata, Viewport } from "next";
import { Big_Shoulders, Hanken_Grotesk, Martian_Mono } from "next/font/google";
import { page, SITE } from "@/lib/data";
import "./globals.css";

const display = Big_Shoulders({ variable: "--font-display", subsets: ["latin"], display: "swap" });
const text = Hanken_Grotesk({ variable: "--font-text", subsets: ["latin"], display: "swap" });
const mono = Martian_Mono({ variable: "--font-mono", subsets: ["latin"], display: "swap" });

const TITLE = "KAIROS: call it before it’s clear";
const DESCRIPTION =
  "Which IT support tickets will miss their deadline, and how early can you tell? A study of " +
  `${page.study.tickets.toLocaleString("en-GB")} real tickets, developed one event at a time.`;

export const metadata: Metadata = {
  metadataBase: new URL(SITE),
  title: { default: TITLE, template: "%s · KAIROS" },
  description: DESCRIPTION,
  authors: [{ name: "Abinash Prasana Selvanathan" }],
  alternates: { canonical: "/" },
  openGraph: { title: TITLE, description: DESCRIPTION, type: "website", locale: "en_GB", url: "/" },
  twitter: { card: "summary_large_image", title: TITLE, description: DESCRIPTION },
};

export const viewport: Viewport = { themeColor: "#140807", colorScheme: "dark" };

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" data-light="safe" className={`${display.variable} ${text.variable} ${mono.variable}`}>
      <body>{children}</body>
    </html>
  );
}
