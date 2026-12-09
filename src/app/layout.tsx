import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "v4000 Poker Mastery — Live GTO & Exploitative AI Coach",
  description:
    "Play No-Limit Hold'em, Pot-Limit Omaha, Short Deck 6+, Omaha Hi-Lo, and 2-7/Stud drills with real-time AxiomWeave v4000 Spectral DEQ-KAN coaching, CFR+, Chen-Ankenman MDF, Kelly Criterion, and HJB Viscosity guardrails.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
