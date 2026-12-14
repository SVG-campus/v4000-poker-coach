"use client";

import React from "react";
import { Card, SUIT_SYMBOLS } from "@/lib/pokerEngine";

export function CardTile({ card, hidden = false }: { card?: Card; hidden?: boolean }) {
  if (hidden || !card) {
    return (
      <div
        style={{
          width: 54,
          height: 76,
          borderRadius: 8,
          background: "linear-gradient(135deg, #1e3a5f 0%, #0f172a 100%)",
          border: "1px solid #334155",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          fontWeight: 700,
          fontSize: 18,
          color: "#64748b",
          boxShadow: "0 4px 12px rgba(0,0,0,0.4)",
        }}
      >
        v4k
      </div>
    );
  }
  const isRed = card.suit === "h" || card.suit === "d";
  const rankMap: Record<number, string> = { 14: "A", 13: "K", 12: "Q", 11: "J", 10: "T" };
  const rStr = rankMap[card.rank] ?? String(card.rank);
  return (
    <div
      style={{
        width: 54,
        height: 76,
        borderRadius: 8,
        background: "#f8fafc",
        border: "1px solid #cbd5e1",
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        justifyContent: "space-between",
        padding: "5px 6px",
        fontWeight: 800,
        color: isRed ? "#dc2626" : "#0f172a",
        boxShadow: "0 4px 12px rgba(0,0,0,0.45)",
      }}
    >
      <span style={{ alignSelf: "flex-start", fontSize: 14, lineHeight: 1 }}>{rStr}</span>
      <span style={{ fontSize: 22, lineHeight: 1 }}>{SUIT_SYMBOLS[card.suit]}</span>
      <span style={{ alignSelf: "flex-end", fontSize: 12, lineHeight: 1 }}>{rStr}</span>
    </div>
  );
}
