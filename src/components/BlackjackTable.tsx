"use client";

import React, { useMemo, useState } from "react";
import { Card } from "@/lib/pokerEngine";
import {
  cardBjValue,
  computeTrueCount,
  createBlackjackShoe,
  evaluateBjHand,
  hiLoDelta,
  recommendedKellyUnits,
} from "@/lib/blackjackEngine";
import {
  BjActionName,
  CompactWeightsGeneric,
  evaluateBlackjackWithV4000,
} from "@/lib/v4000Model";
import { CardTile } from "./CardTile";

interface BlackjackTableProps {
  weights: CompactWeightsGeneric<BjActionName>;
  coachOn: boolean;
}

export default function BlackjackTable({ weights, coachOn }: BlackjackTableProps) {
  const [shoe, setShoe] = useState<Card[]>(() => createBlackjackShoe(6));
  const [runningCount, setRunningCount] = useState(0);
  const [bankroll, setBankroll] = useState(2000);
  const [startBankroll] = useState(2000);
  const [baseUnit] = useState(10);
  const [bet, setBet] = useState(10);
  const [playerHands, setPlayerHands] = useState<Card[][]>([]);
  const [activeHandIdx, setActiveHandIdx] = useState(0);
  const [dealerCards, setDealerCards] = useState<Card[]>([]);
  const [phase, setPhase] = useState<"betting" | "player" | "done">("betting");
  const [statusMsg, setStatusMsg] = useState("Set your wager (or use Kelly Bet Ramp) and click Deal 21.");

  const trueCount = useMemo(() => computeTrueCount(runningCount, shoe.length), [runningCount, shoe.length]);
  const kelly = useMemo(() => recommendedKellyUnits(trueCount, baseUnit), [trueCount, baseUnit]);

  const drawdownPct = useMemo(() => {
    const loss = Math.max(0, startBankroll - bankroll);
    return Math.min(0.95, loss / 600);
  }, [bankroll, startBankroll]);

  const currentHand = playerHands[activeHandIdx] ?? [];
  const currentEval = useMemo(() => evaluateBjHand(currentHand), [currentHand]);
  const dealerUp = dealerCards[0] ? cardBjValue(dealerCards[0]) : 10;

  const coaching = useMemo(() => {
    if (phase !== "player" || currentHand.length === 0) return null;
    return evaluateBlackjackWithV4000(
      {
        playerTotal: currentEval.total,
        dealerUp,
        isSoft: currentEval.isSoft,
        isPair: currentEval.isPair,
        pairRank: currentEval.pairRank,
        trueCount,
        decksRemaining: Math.max(0.5, shoe.length / 52),
        canDouble: currentHand.length === 2 && bankroll >= bet,
        canSplit: currentHand.length === 2 && currentEval.isPair && playerHands.length === 1 && bankroll >= bet,
        canSurrender: currentHand.length === 2 && playerHands.length === 1,
        sessionDrawdownPct: drawdownPct,
      },
      weights
    );
  }, [bankroll, bet, currentEval, currentHand.length, dealerUp, drawdownPct, phase, playerHands.length, shoe.length, trueCount, weights]);

  const drawFromShoe = (curShoe: Card[], curRc: number): { card: Card; nextShoe: Card[]; nextRc: number } => {
    let s = curShoe;
    let rc = curRc;
    if (s.length < 26) {
      s = createBlackjackShoe(6);
      rc = 0;
    }
    const card = s[0];
    return { card, nextShoe: s.slice(1), nextRc: rc + hiLoDelta(card) };
  };

  const finishDealerAndSettle = (hands: Card[][], betsPerHand: number[], curDealer: Card[], curShoe: Card[], curRc: number) => {
    let dCards = [...curDealer];
    let s = curShoe;
    let rc = curRc + (dCards[1] ? hiLoDelta(dCards[1]) : 0);

    // Dealer stands on all 17s (S17)
    while (evaluateBjHand(dCards).total < 17) {
      const draw = drawFromShoe(s, rc);
      dCards.push(draw.card);
      s = draw.nextShoe;
      rc = draw.nextRc;
    }

    const dEval = evaluateBjHand(dCards);
    let totalReturn = 0;
    const summaries: string[] = [];

    hands.forEach((h, idx) => {
      const hEval = evaluateBjHand(h);
      const w = betsPerHand[idx];
      if (hEval.isBust) {
        summaries.push(`Hand ${idx + 1}: Bust (-$${w})`);
      } else if (dEval.isBust) {
        totalReturn += w * 2;
        summaries.push(`Hand ${idx + 1}: Dealer Bust (+$${w})`);
      } else if (hEval.total > dEval.total) {
        totalReturn += w * 2;
        summaries.push(`Hand ${idx + 1}: Win ${hEval.total} vs ${dEval.total} (+$${w})`);
      } else if (hEval.total === dEval.total) {
        totalReturn += w;
        summaries.push(`Hand ${idx + 1}: Push ${hEval.total}`);
      } else {
        summaries.push(`Hand ${idx + 1}: Loss ${hEval.total} vs ${dEval.total} (-$${w})`);
      }
    });

    setDealerCards(dCards);
    setShoe(s);
    setRunningCount(rc);
    setBankroll((b) => b + totalReturn);
    setPhase("done");
    setStatusMsg(summaries.join(" | "));
  };

  const dealRound = (wager: number) => {
    const actualBet = Math.min(wager, Math.max(10, bankroll));
    let s = shoe.length < 30 ? createBlackjackShoe(6) : shoe;
    let rc = shoe.length < 30 ? 0 : runningCount;

    const p1 = s[0];
    const d1 = s[1];
    const p2 = s[2];
    const d2 = s[3]; // hole card: don't count into RC until revealed
    s = s.slice(4);
    rc += hiLoDelta(p1) + hiLoDelta(d1) + hiLoDelta(p2);

    const pHand = [p1, p2];
    const dHand = [d1, d2];
    const pEval = evaluateBjHand(pHand);
    const dEval = evaluateBjHand(dHand);

    setBet(actualBet);
    setBankroll((b) => b - actualBet);
    setShoe(s);
    setRunningCount(rc);
    setPlayerHands([pHand]);
    setActiveHandIdx(0);
    setDealerCards(dHand);

    if (pEval.isBlackjack || dEval.isBlackjack) {
      const finalRc = rc + hiLoDelta(d2);
      setRunningCount(finalRc);
      if (pEval.isBlackjack && dEval.isBlackjack) {
        setBankroll((b) => b + actualBet);
        setStatusMsg("Both Natural 21! Push.");
      } else if (pEval.isBlackjack) {
        const win = actualBet * 2.5;
        setBankroll((b) => b + win);
        setStatusMsg(`NATURAL BLACKJACK 3:2! Won +$${actualBet * 1.5}!`);
      } else {
        setStatusMsg("Dealer Natural Blackjack. Insurance only profitable at TC >= +3.");
      }
      setPhase("done");
      return;
    }

    setPhase("player");
    setStatusMsg("Your turn. Consult v4000 Illustrious 18 + Basic Strategy Coach.");
  };

  const handleHit = () => {
    const draw = drawFromShoe(shoe, runningCount);
    const nextHands = playerHands.map((h, i) => (i === activeHandIdx ? [...h, draw.card] : h));
    const ev = evaluateBjHand(nextHands[activeHandIdx]);
    setPlayerHands(nextHands);
    setShoe(draw.nextShoe);
    setRunningCount(draw.nextRc);

    if (ev.isBust || ev.total === 21) {
      if (activeHandIdx + 1 < nextHands.length) {
        setActiveHandIdx(activeHandIdx + 1);
      } else {
        finishDealerAndSettle(
          nextHands,
          nextHands.map(() => bet),
          dealerCards,
          draw.nextShoe,
          draw.nextRc
        );
      }
    }
  };

  const handleStand = () => {
    if (activeHandIdx + 1 < playerHands.length) {
      setActiveHandIdx(activeHandIdx + 1);
    } else {
      finishDealerAndSettle(
        playerHands,
        playerHands.map(() => bet),
        dealerCards,
        shoe,
        runningCount
      );
    }
  };

  const handleDouble = () => {
    if (currentHand.length !== 2 || bankroll < bet) return;
    setBankroll((b) => b - bet);
    const draw = drawFromShoe(shoe, runningCount);
    const nextHands = playerHands.map((h, i) => (i === activeHandIdx ? [...h, draw.card] : h));
    setPlayerHands(nextHands);
    finishDealerAndSettle(
      nextHands,
      nextHands.map(() => bet * 2),
      dealerCards,
      draw.nextShoe,
      draw.nextRc
    );
  };

  const handleSplit = () => {
    if (currentHand.length !== 2 || !currentEval.isPair || playerHands.length > 1 || bankroll < bet) return;
    setBankroll((b) => b - bet);
    const d1 = drawFromShoe(shoe, runningCount);
    const d2 = drawFromShoe(d1.nextShoe, d1.nextRc);
    const h1 = [currentHand[0], d1.card];
    const h2 = [currentHand[1], d2.card];
    setPlayerHands([h1, h2]);
    setActiveHandIdx(0);
    setShoe(d2.nextShoe);
    setRunningCount(d2.nextRc);
    setStatusMsg("Split executed! Playing Hand 1 of 2.");
  };

  const handleSurrender = () => {
    if (currentHand.length !== 2 || playerHands.length > 1) return;
    const refund = bet * 0.5;
    setBankroll((b) => b + refund);
    setRunningCount((rc) => rc + (dealerCards[1] ? hiLoDelta(dealerCards[1]) : 0));
    setPhase("done");
    setStatusMsg(`Late Surrender executed (Fab 4). Recovered $${refund}.`);
  };

  return (
    <div style={{ display: "grid", gridTemplateColumns: "1.45fr 1fr", gap: 16, alignItems: "start" }}>
      <div className="card" style={{ background: "radial-gradient(circle at top, #0f2922 0%, #0b1322 85%)", border: "1px solid #1e3a3a" }}>
        <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: 10, marginBottom: 14 }}>
          <div>
            <span className="pill" style={{ background: "#064e3b", color: "#6ee7b7", border: "1px solid #10b981" }}>
              BLACKJACK 21 (6-Deck S17 3:2)
            </span>
            <span className="pill" style={{ marginLeft: 8 }}>
              RC: {runningCount >= 0 ? `+${runningCount}` : runningCount} | TC: {trueCount >= 0 ? `+${trueCount.toFixed(1)}` : trueCount.toFixed(1)}
            </span>
          </div>
          <div style={{ fontSize: 13, color: "var(--muted)" }}>
            Bankroll: <strong style={{ color: "#34d399" }}>${bankroll.toFixed(0)}</strong> | Decks Left:{" "}
            <strong>{(shoe.length / 52).toFixed(1)}</strong>
          </div>
        </div>

        <div style={{ marginBottom: 16 }}>
          <div style={{ fontSize: 12, color: "var(--muted)", marginBottom: 6 }}>
            Dealer {phase === "done" ? `(Total: ${evaluateBjHand(dealerCards).total})` : "(Hole Card Hidden)"}
          </div>
          <div style={{ display: "flex", gap: 8 }}>
            {dealerCards.map((c, idx) => (
              <CardTile key={idx} card={c} hidden={idx === 1 && phase === "player"} />
            ))}
          </div>
        </div>

        <div style={{ marginBottom: 16 }}>
          {playerHands.map((h, idx) => {
            const ev = evaluateBjHand(h);
            return (
              <div
                key={idx}
                style={{
                  marginBottom: 10,
                  padding: 10,
                  borderRadius: 8,
                  border: idx === activeHandIdx && phase === "player" ? "1px solid #22d3ee" : "1px solid transparent",
                  background: "rgba(15,23,42,0.45)",
                }}
              >
                <div style={{ fontSize: 12, color: "var(--muted)", marginBottom: 6 }}>
                  Player Hand {playerHands.length > 1 ? idx + 1 : ""} —{" "}
                  <strong style={{ color: ev.isBust ? "#f87171" : "#f8fafc" }}>
                    {ev.isSoft ? `Soft ${ev.total}` : ev.total}
                  </strong>
                  {ev.isBlackjack && " (BLACKJACK!)"}
                  {ev.isBust && " (BUST)"}
                </div>
                <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                  {h.map((c, ci) => (
                    <CardTile key={ci} card={c} />
                  ))}
                </div>
              </div>
            );
          })}
        </div>

        <div style={{ fontSize: 13, color: "#cbd5e1", padding: "10px 12px", background: "rgba(15,23,42,0.7)", borderRadius: 8, marginBottom: 14 }}>
          {statusMsg}
        </div>

        {phase !== "player" ? (
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            <button className="btn" style={{ background: "#0e7490" }} onClick={() => dealRound(kelly.betAmount)}>
              Deal Kelly Bet ({kelly.units}x = ${kelly.betAmount})
            </button>
            <button className="btn" onClick={() => dealRound(10)}>Deal $10 (1x)</button>
            <button className="btn" onClick={() => dealRound(50)}>Deal $50 (5x)</button>
            <button className="btn" onClick={() => { setShoe(createBlackjackShoe(6)); setRunningCount(0); setStatusMsg("Fresh 6-deck shoe shuffled. RC reset to 0."); }}>
              Reshuffle Shoe
            </button>
          </div>
        ) : (
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            <button className="btn" style={{ background: "#0e7490" }} onClick={handleHit}>Hit</button>
            <button className="btn" style={{ background: "#059669" }} onClick={handleStand}>Stand</button>
            <button className="btn" disabled={currentHand.length !== 2 || bankroll < bet} onClick={handleDouble}>Double</button>
            <button className="btn" disabled={currentHand.length !== 2 || !currentEval.isPair || playerHands.length > 1 || bankroll < bet} onClick={handleSplit}>Split</button>
            <button className="btn" style={{ background: "#475569" }} disabled={currentHand.length !== 2 || playerHands.length > 1} onClick={handleSurrender}>Surrender</button>
          </div>
        )}
      </div>

      <div className="card">
        <h3 style={{ margin: "0 0 10px", fontSize: 16 }}>v4000 Blackjack 21 Neural Coach</h3>
        <div style={{ fontSize: 12, color: "var(--muted)", marginBottom: 12 }}>
          Hi-Lo True Count: <strong>{trueCount >= 0 ? `+${trueCount.toFixed(2)}` : trueCount.toFixed(2)}</strong> | Player Edge:{" "}
          <strong style={{ color: kelly.playerEdgePct >= 0 ? "#34d399" : "#fbbf24" }}>
            {kelly.playerEdgePct >= 0 ? `+${kelly.playerEdgePct}%` : `${kelly.playerEdgePct}%`}
          </strong>{" "}
          | Kelly Ramp: <strong>{kelly.units}x (${kelly.betAmount})</strong>
        </div>

        {!coachOn || !coaching ? (
          <div style={{ fontSize: 13, color: "var(--muted)", lineHeight: 1.5 }}>
            Deal a hand (with Coach ON) to see live Illustrious 18 + Fab 4 + Basic Strategy v4000 DEQ-KAN probabilities.
            <div style={{ marginTop: 12, padding: 10, borderRadius: 8, background: "#0f172a", border: "1px solid #1e293b" }}>
              <strong>Key Advantage Play Rules:</strong>
              <ul style={{ margin: "6px 0 0", paddingLeft: 18 }}>
                <li>Take Insurance ONLY at TC &ge; +3.0.</li>
                <li>Stand 16 vs 10 at TC &ge; 0.0; Stand 15 vs 10 at TC &ge; +4.0.</li>
                <li>Surrender 15 vs 10 at TC &ge; 0.0; 16 vs 9/10/A always.</li>
                <li>Double 11 vs A at TC &ge; +1.0; Split 10s vs 5/6 at TC &ge; +5/+4.</li>
              </ul>
            </div>
          </div>
        ) : (
          <div>
            <div style={{ padding: 12, borderRadius: 10, background: "rgba(14,116,144,0.22)", border: "1px solid #0e7490", marginBottom: 12 }}>
              <div style={{ fontSize: 11, color: "#67e8f9", textTransform: "uppercase" }}>v4000 Optimal Play</div>
              <div style={{ fontSize: 20, fontWeight: 800, color: "#fff" }}>{coaching.recommendedAction}</div>
              <div style={{ fontSize: 12, color: "#cbd5e1", marginTop: 4 }}>{coaching.thoughtLeaderRule}</div>
            </div>

            <div style={{ fontSize: 13, color: "#e2e8f0", lineHeight: 1.5, marginBottom: 12 }}>
              {coaching.coachingExplanation}
            </div>

            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8, marginBottom: 12, fontSize: 12 }}>
              <div className="metric-box">Player EV: <strong>{(coaching.playerEvScore * 100).toFixed(1)}%</strong></div>
              <div className="metric-box">HJB Safety: <strong>{(coaching.hjbSafety * 100).toFixed(1)}%</strong></div>
              <div className="metric-box">Kelly Units: <strong>{coaching.kellyUnits}x</strong></div>
              <div className="metric-box">DEQ Residual: <strong>{coaching.banachResidual.toExponential(2)}</strong></div>
            </div>

            <div style={{ fontSize: 12 }}>
              {Object.entries(coaching.actionProbs).map(([act, p]) => (
                <div key={act} style={{ marginBottom: 6 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 2 }}>
                    <span>{act}</span>
                    <span>{(p * 100).toFixed(1)}%</span>
                  </div>
                  <div style={{ height: 6, background: "#1e293b", borderRadius: 4, overflow: "hidden" }}>
                    <div style={{ width: `${Math.round(p * 100)}%`, height: "100%", background: act === coaching.recommendedAction ? "#22d3ee" : "#475569" }} />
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
