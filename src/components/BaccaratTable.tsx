"use client";

import React, { useMemo, useState } from "react";
import { Card } from "@/lib/pokerEngine";
import {
  BaccaratHandResult,
  BaccaratSide,
  createBaccaratShoe,
  dealBaccaratRound,
} from "@/lib/baccaratEngine";
import {
  BaccActionName,
  CompactWeightsGeneric,
  evaluateBaccaratWithV4000,
} from "@/lib/v4000Model";
import { CardTile } from "./CardTile";

interface BaccaratTableProps {
  weights: CompactWeightsGeneric<BaccActionName>;
  coachOn: boolean;
}

export default function BaccaratTable({ weights, coachOn }: BaccaratTableProps) {
  const [shoe, setShoe] = useState<Card[]>(() => createBaccaratShoe(8));
  const [bankroll, setBankroll] = useState(2000);
  const [startBankroll] = useState(2000);
  const [betSide, setBetSide] = useState<BaccaratSide>("BANKER");
  const [betAmount, setBetAmount] = useState(25);
  const [lastRound, setLastRound] = useState<BaccaratHandResult | null>(null);
  const [history, setHistory] = useState<BaccaratSide[]>([]);
  const [highSeen, setHighSeen] = useState(0);
  const [low456Seen, setLow456Seen] = useState(0);
  const [cardsDealt, setCardsDealt] = useState(0);
  const [statusMsg, setStatusMsg] = useState("Select Banker (1.06% HE), Player (1.24% HE), or Tie Trap (14.36% HE) and Deal Punto Banco.");

  const drawdownPct = useMemo(() => {
    const loss = Math.max(0, startBankroll - bankroll);
    return Math.min(0.95, loss / 600);
  }, [bankroll, startBankroll]);

  const shoeRichnessHigh = useMemo(() => {
    if (cardsDealt < 12) return 0.5;
    const expected = (20 / 52) * cardsDealt;
    const remDiff = (expected - highSeen) / Math.max(20, shoe.length);
    return Math.max(0.2, Math.min(0.8, 0.5 + remDiff * 4));
  }, [cardsDealt, highSeen, shoe.length]);

  const shoeRichness456 = useMemo(() => {
    if (cardsDealt < 12) return 0.5;
    const expected = (12 / 52) * cardsDealt;
    const remDiff = (expected - low456Seen) / Math.max(20, shoe.length);
    return Math.max(0.2, Math.min(0.8, 0.5 + remDiff * 4));
  }, [cardsDealt, low456Seen, shoe.length]);

  const streaks = useMemo(() => {
    let b = 0;
    let p = 0;
    for (let i = history.length - 1; i >= 0; i--) {
      if (history[i] === "BANKER" && p === 0) b++;
      else if (history[i] === "PLAYER" && b === 0) p++;
      else if (history[i] === "TIE") continue;
      else break;
    }
    return { b: Math.min(1, b / 6), p: Math.min(1, p / 6) };
  }, [history]);

  const coaching = useMemo(() => {
    return evaluateBaccaratWithV4000(
      {
        shoeRichnessHigh,
        shoeRichness456,
        streakBanker: streaks.b,
        streakPlayer: streaks.p,
        sessionDrawdownPct: drawdownPct,
      },
      weights
    );
  }, [drawdownPct, shoeRichness456, shoeRichnessHigh, streaks.b, streaks.p, weights]);

  const playRound = (side: BaccaratSide, amount: number) => {
    const wager = Math.min(amount, Math.max(10, bankroll));
    const res = dealBaccaratRound(shoe);
    let pnl = 0;
    if (res.winner === side) {
      if (side === "BANKER") pnl = wager * 0.95; // 5% commission
      else if (side === "PLAYER") pnl = wager;
      else pnl = wager * 8; // 8:1 Tie
    } else if (res.winner === "TIE" && side !== "TIE") {
      pnl = 0; // Push on Tie
    } else {
      pnl = -wager;
    }

    setBankroll((b) => Number((b + pnl).toFixed(2)));
    setShoe(res.remainingShoe);
    setLastRound(res);
    setHistory((h) => [...h.slice(-29), res.winner]);
    setHighSeen((v) => v + res.deltaHigh);
    setLow456Seen((v) => v + res.delta456);
    setCardsDealt((v) => v + res.playerCards.length + res.bankerCards.length);
    setBetSide(side);
    setStatusMsg(
      `${res.winner} wins (${res.playerTotal} vs ${res.bankerTotal})${res.isNatural ? " [Natural]" : ""}${res.isDragon7 ? " [Dragon-7]" : ""}. ` +
        `Net on ${side}: ${pnl >= 0 ? `+$${pnl.toFixed(2)}` : `-$${Math.abs(pnl).toFixed(2)}`}.`
    );
  };

  return (
    <div style={{ display: "grid", gridTemplateColumns: "1.45fr 1fr", gap: 16, alignItems: "start" }}>
      <div className="card" style={{ background: "radial-gradient(circle at top, #29121e 0%, #0b1322 85%)", border: "1px solid #4c1d3d" }}>
        <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: 10, marginBottom: 14 }}>
          <div>
            <span className="pill" style={{ background: "#500724", color: "#fbcfe8", border: "1px solid #db2777" }}>
              BACCARAT (8-Deck Punto Banco)
            </span>
            <span className="pill" style={{ marginLeft: 8 }}>
              Banker 1.06% HE | Player 1.24% HE | Tie 14.36% HE
            </span>
          </div>
          <div style={{ fontSize: 13, color: "var(--muted)" }}>
            Bankroll: <strong style={{ color: "#34d399" }}>${bankroll.toFixed(2)}</strong> | Cards Left: <strong>{shoe.length}</strong>
          </div>
        </div>

        {/* Bead Road */}
        <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginBottom: 14, minHeight: 26 }}>
          {history.length === 0 ? (
            <span style={{ fontSize: 12, color: "var(--muted)" }}>Big Road / Bead Road empty — deal a hand.</span>
          ) : (
            history.map((w, i) => (
              <span
                key={i}
                style={{
                  width: 24,
                  height: 24,
                  borderRadius: "50%",
                  display: "inline-flex",
                  alignItems: "center",
                  justifyContent: "center",
                  fontSize: 11,
                  fontWeight: 800,
                  background: w === "BANKER" ? "#dc2626" : w === "PLAYER" ? "#2563eb" : "#16a34a",
                  color: "#fff",
                }}
              >
                {w[0]}
              </span>
            ))
          )}
        </div>

        {lastRound && (
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 14, marginBottom: 14 }}>
            <div style={{ padding: 10, borderRadius: 8, background: "rgba(37,99,235,0.12)", border: "1px solid #1d4ed8" }}>
              <div style={{ fontSize: 12, color: "#93c5fd", marginBottom: 6 }}>
                PLAYER — Total: <strong>{lastRound.playerTotal}</strong>
              </div>
              <div style={{ display: "flex", gap: 8 }}>
                {lastRound.playerCards.map((c, i) => (
                  <CardTile key={i} card={c} />
                ))}
              </div>
            </div>
            <div style={{ padding: 10, borderRadius: 8, background: "rgba(220,38,38,0.12)", border: "1px solid #b91c1c" }}>
              <div style={{ fontSize: 12, color: "#fca5a5", marginBottom: 6 }}>
                BANKER — Total: <strong>{lastRound.bankerTotal}</strong>
              </div>
              <div style={{ display: "flex", gap: 8 }}>
                {lastRound.bankerCards.map((c, i) => (
                  <CardTile key={i} card={c} />
                ))}
              </div>
            </div>
          </div>
        )}

        <div style={{ fontSize: 13, color: "#cbd5e1", padding: "10px 12px", background: "rgba(15,23,42,0.7)", borderRadius: 8, marginBottom: 14 }}>
          {statusMsg}
        </div>

        <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center", marginBottom: 10 }}>
          <span style={{ fontSize: 12, color: "var(--muted)" }}>Wager:</span>
          {[10, 25, 50, 100].map((amt) => (
            <button
              key={amt}
              className="btn"
              style={{ background: betAmount === amt ? "#0e7490" : "#1e293b" }}
              onClick={() => setBetAmount(amt)}
            >
              ${amt}
            </button>
          ))}
        </div>

        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <button className="btn" style={{ background: "#dc2626" }} onClick={() => playRound("BANKER", betAmount)}>
            Bet Banker (${betAmount}) — Best EV
          </button>
          <button className="btn" style={{ background: "#2563eb" }} onClick={() => playRound("PLAYER", betAmount)}>
            Bet Player (${betAmount})
          </button>
          <button className="btn" style={{ background: "#334155" }} onClick={() => playRound("TIE", betAmount)}>
            Tie Trap (8:1 / -14.36% EV)
          </button>
          <button
            className="btn"
            onClick={() => {
              setShoe(createBaccaratShoe(8));
              setHistory([]);
              setHighSeen(0);
              setLow456Seen(0);
              setCardsDealt(0);
              setLastRound(null);
              setStatusMsg("New 8-deck Baccarat shoe shuffled.");
            }}
          >
            New Shoe
          </button>
        </div>
      </div>

      <div className="card">
        <h3 style={{ margin: "0 0 10px", fontSize: 16 }}>v4000 Baccarat Edge &amp; HJB Coach</h3>
        {!coachOn ? (
          <div style={{ fontSize: 13, color: "var(--muted)" }}>Enable v4000 Coach in the header to view live house-edge and HJB stop-loss telemetry.</div>
        ) : (
          <div>
            <div style={{ padding: 12, borderRadius: 10, background: "rgba(219,39,119,0.16)", border: "1px solid #db2777", marginBottom: 12 }}>
              <div style={{ fontSize: 11, color: "#fbcfe8", textTransform: "uppercase" }}>v4000 Optimal Action</div>
              <div style={{ fontSize: 20, fontWeight: 800, color: "#fff" }}>{coaching.recommendedAction}</div>
              <div style={{ fontSize: 12, color: "#cbd5e1", marginTop: 4 }}>{coaching.thoughtLeaderRule}</div>
            </div>

            <div style={{ fontSize: 13, color: "#e2e8f0", lineHeight: 1.5, marginBottom: 12 }}>
              {coaching.coachingExplanation}
            </div>

            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8, marginBottom: 12, fontSize: 12 }}>
              <div className="metric-box">Banker HE: <strong>{coaching.bankerHouseEdgePct}%</strong></div>
              <div className="metric-box">Player HE: <strong>{coaching.playerHouseEdgePct}%</strong></div>
              <div className="metric-box">Tie Trap HE: <strong style={{ color: "#f87171" }}>{coaching.tieHouseEdgePct}%</strong></div>
              <div className="metric-box">HJB Safety: <strong>{(coaching.hjbSafety * 100).toFixed(1)}%</strong></div>
              <div className="metric-box">DEQ Residual: <strong>{coaching.banachResidual.toExponential(2)}</strong></div>
              <div className="metric-box">Selected Side: <strong>{betSide}</strong></div>
            </div>

            <div style={{ fontSize: 12 }}>
              {Object.entries(coaching.actionProbs).map(([act, p]) => (
                <div key={act} style={{ marginBottom: 6 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 2 }}>
                    <span>{act}</span>
                    <span>{(p * 100).toFixed(1)}%</span>
                  </div>
                  <div style={{ height: 6, background: "#1e293b", borderRadius: 4, overflow: "hidden" }}>
                    <div style={{ width: `${Math.round(p * 100)}%`, height: "100%", background: act === coaching.recommendedAction ? "#f472b6" : "#475569" }} />
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
