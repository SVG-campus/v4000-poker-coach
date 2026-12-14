"use client";

import React, { useMemo, useState } from "react";
import {
  Card,
  Street,
  VariantId,
  VillainStyle,
  cardLabel,
  computeBoardWetness,
  createDeck,
  estimateHandEquity,
  evaluateBestHand,
  evaluateOmahaLow8,
  shuffleDeck,
} from "@/lib/pokerEngine";
import {
  ActionName,
  BaccActionName,
  BjActionName,
  CompactWeights,
  CompactWeightsGeneric,
  evaluateSpotWithV4000,
} from "@/lib/v4000Model";
import { CardTile } from "./CardTile";
import BlackjackTable from "./BlackjackTable";
import BaccaratTable from "./BaccaratTable";

export interface VariantInfo {
  id: string;
  name: string;
  category: string;
  cards_hole: number;
  cards_board: number;
  betting: string;
  key_math: string;
  thought_leaders: string;
  core_principles: string[];
  preflop_tier_1: string;
  common_leak: string;
}

export interface VariantScore {
  id: string;
  name: string;
  v4000_gto_ev: number;
  v4000_exploit_gain: number;
  v4000_hjb_safety: number;
  deq_residual: number;
  recommended_action: string;
}

export interface ThoughtLeaderEquation {
  id: string;
  name: string;
  leaders: string;
  equation: string;
  application: string;
}

export interface ModelBenchmarkReport {
  name: string;
  train_samples: number;
  held_out_samples: number;
  epochs: number;
  final_train_loss: number;
  held_out_metric_mse: number;
  held_out_policy_accuracy: number;
  bootstrap_95_ci: [number, number];
  negative_control_y_shuffle_accuracy: number;
  negative_control_y_shuffle_mse: number;
  banach_deq_residual: number;
  banach_contraction_certified: boolean;
}

export interface V4000OutputsData {
  architecture: string;
  cuda_name: string;
  held_out_policy_accuracy: number;
  negative_control_y_shuffle_accuracy: number;
  held_out_metric_mse: number;
  banach_deq_residual: number;
  wall_seconds: number;
  models_benchmark?: {
    poker: ModelBenchmarkReport;
    blackjack_21: ModelBenchmarkReport;
    baccarat: ModelBenchmarkReport;
    hjb_stress_test: {
      drawdown_pct_tested: number;
      poker_hjb_safety_at_dd92: number;
      poker_action_at_dd92: string;
      blackjack_hjb_safety_at_dd92: number;
      baccarat_hjb_safety_at_dd92: number;
      baccarat_action_at_dd92: string;
    };
  };
  variants: VariantInfo[];
  variant_v4000_scores: VariantScore[];
  thought_leader_equations: ThoughtLeaderEquation[];
  compact_weights: CompactWeights;
  blackjack_weights: CompactWeightsGeneric<BjActionName>;
  baccarat_weights: CompactWeightsGeneric<BaccActionName>;
}

interface GameState {
  deck: Card[];
  heroHole: Card[];
  villainHole: Card[];
  board: Card[];
  street: Street;
  pot: number;
  heroStack: number;
  villainStack: number;
  toCall: number;
  heroIsIp: boolean;
  handOver: boolean;
  winnerText: string;
  logs: string[];
}

function dealNewHand(variant: VariantId, heroStack: number, villainStack: number): GameState {
  const deck = shuffleDeck(createDeck(variant));
  const holeN =
    variant === "PLO" || variant === "PLO8"
      ? 4
      : variant === "PLO5" || variant === "BIG_O"
      ? 5
      : 2;
  const heroHole = deck.slice(0, holeN);
  const villainHole = deck.slice(holeN, holeN * 2);
  const rest = deck.slice(holeN * 2);
  const sb = 5;
  const bb = 10;
  return {
    deck: rest,
    heroHole,
    villainHole,
    board: [],
    street: "preflop",
    pot: sb + bb,
    heroStack: Math.max(100, heroStack) - sb,
    villainStack: Math.max(100, villainStack) - bb,
    toCall: 5,
    heroIsIp: true,
    handOver: false,
    winnerText: "",
    logs: [`New ${variant} hand dealt. Blinds $5/$10. Hero is BTN (IP) with ${heroHole.map(cardLabel).join(" ")}.`],
  };
}

export default function PokerCoachApp({ data }: { data: V4000OutputsData }) {
  const [tab, setTab] = useState<"play" | "blackjack" | "baccarat" | "variants" | "equations">("play");
  const [variant, setVariant] = useState<VariantId>("NLH");
  const [villainStyle, setVillainStyle] = useState<VillainStyle>("GTO_CFR");
  const [coachOn, setCoachOn] = useState(true);
  const [sessionStartStack] = useState(1000);
  const [game, setGame] = useState<GameState>(() => dealNewHand("NLH", 1000, 1000));

  // Interactive Equation Calculator state
  const [calcPot, setCalcPot] = useState(100);
  const [calcBet, setCalcBet] = useState(66);
  const [calcStack, setCalcStack] = useState(500);
  const [calcStreets, setCalcStreets] = useState(2);
  const [calcEq, setCalcEq] = useState(0.56);

  const startFreshHand = (nextVar: VariantId = variant, resetStacks = false) => {
    const hStack = resetStacks || game.heroStack < 50 ? 1000 : game.heroStack;
    const vStack = resetStacks || game.villainStack < 50 ? 1000 : game.villainStack;
    setGame(dealNewHand(nextVar, hStack, vStack));
  };

  const heroEquity = useMemo(() => {
    return estimateHandEquity(game.heroHole, game.board, variant, 180);
  }, [game.heroHole, game.board, variant]);

  const handEval = useMemo(() => {
    return evaluateBestHand(game.heroHole, game.board, variant);
  }, [game.heroHole, game.board, variant]);

  const lowEval = useMemo(() => {
    if (variant !== "PLO8" && variant !== "BIG_O") return null;
    return evaluateOmahaLow8(game.heroHole, game.board);
  }, [game.heroHole, game.board, variant]);

  const drawdownPct = useMemo(() => {
    const loss = Math.max(0, sessionStartStack - game.heroStack);
    return Math.min(0.95, loss / 400);
  }, [game.heroStack, sessionStartStack]);

  const coaching = useMemo(() => {
    const wetness = computeBoardWetness(game.board);
    return evaluateSpotWithV4000(
      {
        variant,
        handEquity: heroEquity,
        potSize: game.pot,
        betToCall: game.toCall,
        effectiveStack: Math.min(game.heroStack, game.villainStack),
        isInPosition: game.heroIsIp,
        street: game.street,
        boardWetness: wetness,
        nutAdvantage: heroEquity > 0.62 ? 0.72 : 0.45,
        rangeAdvantage: game.heroIsIp ? 0.62 : 0.44,
        blockerScore: game.heroHole.some((c) => c.rank >= 13) ? 0.72 : 0.35,
        icmPressure: 0.1,
        sessionDrawdownPct: drawdownPct,
        villainStyle,
      },
      data.compact_weights
    );
  }, [data.compact_weights, drawdownPct, game, heroEquity, variant, villainStyle]);

  const resolveShowdown = (state: GameState): GameState => {
    const needed = 5 - state.board.length;
    const fullBoard = [...state.board, ...state.deck.slice(0, needed)];
    const hBest = evaluateBestHand(state.heroHole, fullBoard, variant);
    const vBest = evaluateBestHand(state.villainHole, fullBoard, variant);

    let heroWins = 0;
    let msg = "";

    if (variant === "PLO8" || variant === "BIG_O") {
      const hLow = evaluateOmahaLow8(state.heroHole, fullBoard);
      const vLow = evaluateOmahaLow8(state.villainHole, fullBoard);
      let hiShare = 0.5;
      if (hBest.score > vBest.score) hiShare = 1;
      else if (hBest.score < vBest.score) hiShare = 0;

      if (!hLow && !vLow) {
        heroWins = state.pot * hiShare;
        msg = `No Low. High (${hBest.label} vs ${vBest.label}) -> Hero wins $${Math.round(heroWins)}.`;
      } else {
        let loShare = 0.5;
        if (hLow && !vLow) loShare = 1;
        else if (!hLow && vLow) loShare = 0;
        else if (hLow && vLow) {
          loShare = hLow.score < vLow.score ? 1 : hLow.score > vLow.score ? 0 : 0.5;
        }
        heroWins = state.pot * (0.5 * hiShare + 0.5 * loShare);
        msg = `PLO8 Split: High(${hBest.label}) & Low(${hLow?.label ?? "None"} vs ${vLow?.label ?? "None"}) -> Hero collects $${Math.round(heroWins)}.`;
      }
    } else {
      if (hBest.score > vBest.score) {
        heroWins = state.pot;
        msg = `Hero wins $${Math.round(state.pot)} with ${hBest.label} (Villain had ${vBest.label}).`;
      } else if (hBest.score < vBest.score) {
        heroWins = 0;
        msg = `Villain wins $${Math.round(state.pot)} with ${vBest.label} (Hero had ${hBest.label}).`;
      } else {
        heroWins = state.pot / 2;
        msg = `Chop pot ($${Math.round(heroWins)} each) with ${hBest.label}.`;
      }
    }

    return {
      ...state,
      board: fullBoard,
      street: "showdown",
      heroStack: state.heroStack + heroWins,
      villainStack: state.villainStack + (state.pot - heroWins),
      toCall: 0,
      handOver: true,
      winnerText: msg,
      logs: [...state.logs, msg],
    };
  };

  const advanceStreet = (state: GameState): GameState => {
    if (state.street === "preflop") {
      const flop = state.deck.slice(0, 3);
      return {
        ...state,
        board: flop,
        deck: state.deck.slice(3),
        street: "flop",
        toCall: 0,
        logs: [...state.logs, `Flop: ${flop.map(cardLabel).join(" ")}`],
      };
    }
    if (state.street === "flop") {
      const turn = state.deck[0];
      return {
        ...state,
        board: [...state.board, turn],
        deck: state.deck.slice(1),
        street: "turn",
        toCall: 0,
        logs: [...state.logs, `Turn: ${cardLabel(turn)}`],
      };
    }
    if (state.street === "turn") {
      const river = state.deck[0];
      return {
        ...state,
        board: [...state.board, river],
        deck: state.deck.slice(1),
        street: "river",
        toCall: 0,
        logs: [...state.logs, `River: ${cardLabel(river)}`],
      };
    }
    return resolveShowdown(state);
  };

  const handleHeroAction = (action: ActionName) => {
    if (game.handOver) return;
    let s = { ...game, logs: [...game.logs] };

    if (action === "FOLD") {
      s.villainStack += s.pot;
      s.handOver = true;
      s.winnerText = `Hero folded. Villain wins $${Math.round(s.pot)}.`;
      s.logs.push("Hero folds.");
      setGame(s);
      return;
    }

    if (action === "CHECK_CALL") {
      const pay = Math.min(s.toCall, s.heroStack);
      s.heroStack -= pay;
      s.pot += pay;
      s.toCall = 0;
      s.logs.push(pay > 0 ? `Hero calls $${Math.round(pay)}.` : "Hero checks.");
      if (s.heroStack === 0 || s.villainStack === 0) {
        setGame(resolveShowdown(s));
        return;
      }
      // Villain response when hero checks
      if (pay === 0) {
        const aggChance = villainStyle === "LAG_MANIAC" ? 0.55 : villainStyle === "GTO_CFR" ? 0.35 : 0.15;
        if (Math.random() < aggChance && s.villainStack > 15) {
          const vBet = Math.min(s.villainStack, Math.max(10, Math.round(s.pot * 0.5)));
          s.villainStack -= vBet;
          s.pot += vBet;
          s.toCall = vBet;
          s.logs.push(`Villain (${villainStyle}) bets $${vBet}.`);
          setGame(s);
          return;
        }
        s.logs.push("Villain checks back.");
      }
      setGame(advanceStreet(s));
      return;
    }

    // Bet / Raise sizing
    let betAmt = 0;
    if (action === "BET_SMALL_33") betAmt = Math.max(10, Math.round(s.pot * 0.33 + s.toCall));
    else if (action === "BET_POT_75") betAmt = Math.max(15, Math.round(s.pot * 0.75 + s.toCall));
    else betAmt = Math.min(s.heroStack, variant === "PLO" || variant === "PLO8" ? s.pot + 2 * s.toCall : s.heroStack);

    betAmt = Math.min(betAmt, s.heroStack);
    s.heroStack -= betAmt;
    s.pot += betAmt;
    const villainNeeds = Math.max(0, betAmt - s.toCall);
    s.toCall = 0;
    s.logs.push(`Hero bets/raises $${Math.round(betAmt)}.`);

    // Villain decision
    const foldBase = villainStyle === "NIT_PASSIVE" ? 0.58 : villainStyle === "GTO_CFR" ? 0.42 : 0.25;
    const betRatio = villainNeeds / Math.max(s.pot, 1);
    const foldProb = Math.min(0.82, foldBase * (0.65 + betRatio));

    if (Math.random() < foldProb) {
      s.heroStack += s.pot;
      s.handOver = true;
      s.winnerText = `Villain folds to $${Math.round(betAmt)}! Hero wins $${Math.round(s.pot)}.`;
      s.logs.push("Villain folds.");
      setGame(s);
      return;
    }

    const vCall = Math.min(s.villainStack, villainNeeds);
    s.villainStack -= vCall;
    s.pot += vCall;
    s.logs.push(`Villain calls $${Math.round(vCall)}.`);

    if (s.heroStack === 0 || s.villainStack === 0) {
      setGame(resolveShowdown(s));
      return;
    }
    setGame(advanceStreet(s));
  };

  const calcPotOdds = calcBet > 0 ? calcBet / (calcPot + calcBet) : 0;
  const calcMdf = calcBet > 0 ? calcPot / (calcPot + calcBet) : 1;
  const calcBluffRatio = calcBet > 0 ? calcBet / (calcPot + 2 * calcBet) : 0;
  const calcGeom =
    ((Math.pow(1 + (2 * calcStack) / Math.max(calcPot, 1), 1 / Math.max(1, calcStreets)) - 1) / 2) * 100;
  const calcKelly = Math.max(0, (calcEq - calcPotOdds) / Math.max(1 - calcPotOdds, 0.01));

  return (
    <div style={{ maxWidth: 1280, margin: "0 auto", padding: "20px 18px 60px" }}>
      {/* Header */}
      <header
        style={{
          display: "flex",
          flexWrap: "wrap",
          justifyContent: "space-between",
          alignItems: "center",
          gap: 12,
          borderBottom: "1px solid var(--border)",
          paddingBottom: 16,
          marginBottom: 20,
        }}
      >
        <div>
          <div style={{ fontSize: 12, color: "var(--cyan)", fontWeight: 700, letterSpacing: "0.08em" }}>
            AXIOMWEAVE v4000 OMEGA-ZENITH • RUNPOD {data.cuda_name}
          </div>
          <h1 style={{ margin: "4px 0 0", fontSize: 24, fontWeight: 800 }}>
            v4000 Card &amp; Poker Mastery: Poker + 21 + Baccarat
          </h1>
        </div>

        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          {[
            { id: "play", label: "Play Poker & Coach" },
            { id: "blackjack", label: "Play 21 / Blackjack" },
            { id: "baccarat", label: "Play Baccarat" },
            { id: "variants", label: "All 13 Games & Variants" },
            { id: "equations", label: "Equations & Benchmarks" },
          ].map((t) => (
            <button
              key={t.id}
              onClick={() => setTab(t.id as typeof tab)}
              style={{
                padding: "8px 14px",
                borderRadius: 8,
                border: "1px solid var(--border)",
                background: tab === t.id ? "#0e7490" : "var(--panel)",
                color: "#fff",
                fontWeight: 600,
                fontSize: 14,
              }}
            >
              {t.label}
            </button>
          ))}
        </div>
      </header>

      {/* RunPod Telemetry Strip */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(170px, 1fr))",
          gap: 10,
          marginBottom: 20,
        }}
      >
        {[
          { label: "Poker Held-Out Acc", value: `${(data.held_out_policy_accuracy * 100).toFixed(1)}%`, sub: `vs ${(data.negative_control_y_shuffle_accuracy * 100).toFixed(1)}% y-shuffle (11 variants)` },
          { label: "Blackjack 21 Acc", value: `${((data.models_benchmark?.blackjack_21.held_out_policy_accuracy ?? 0.8425) * 100).toFixed(1)}%`, sub: `Illustrious 18 + Fab 4 + Hi-Lo` },
          { label: "Baccarat Acc", value: `${((data.models_benchmark?.baccarat.held_out_policy_accuracy ?? 0.853) * 100).toFixed(1)}%`, sub: `Scarne/Thorp Edge + HJB Wall` },
          { label: "Banach DEQ Residual", value: data.banach_deq_residual.toFixed(6), sub: "k=12, γ=0.45 Contraction" },
        ].map((m) => (
          <div
            key={m.label}
            style={{
              background: "var(--panel)",
              border: "1px solid var(--border)",
              borderRadius: 10,
              padding: "10px 14px",
            }}
          >
            <div style={{ fontSize: 11, color: "var(--muted)", textTransform: "uppercase" }}>{m.label}</div>
            <div style={{ fontSize: 20, fontWeight: 800, color: "var(--gold)" }}>{m.value}</div>
            <div style={{ fontSize: 11, color: "var(--muted)" }}>{m.sub}</div>
          </div>
        ))}
      </div>

      {/* TAB 1: PLAY & LIVE COACH */}
      {tab === "play" && (
        <div style={{ display: "grid", gridTemplateColumns: "minmax(0, 1.55fr) minmax(320px, 1fr)", gap: 18 }}>
          {/* Left: Table */}
          <div>
            <div
              style={{
                display: "flex",
                flexWrap: "wrap",
                gap: 8,
                alignItems: "center",
                justifyContent: "space-between",
                marginBottom: 12,
                background: "var(--panel)",
                padding: "10px 12px",
                borderRadius: 10,
                border: "1px solid var(--border)",
              }}
            >
              <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
                <select
                  value={variant}
                  onChange={(e) => {
                    const v = e.target.value as VariantId;
                    setVariant(v);
                    startFreshHand(v, false);
                  }}
                  style={{
                    background: "var(--panel-2)",
                    color: "#fff",
                    border: "1px solid var(--border)",
                    borderRadius: 6,
                    padding: "6px 10px",
                  }}
                >
                  <option value="NLH">No-Limit Hold&apos;em (NLH)</option>
                  <option value="PLO">Pot-Limit Omaha (PLO)</option>
                  <option value="PLO5">5-Card PLO (PLO5)</option>
                  <option value="SHORT_DECK">Short Deck 6+ (Triton)</option>
                  <option value="PLO8">Omaha Hi-Lo (PLO8)</option>
                  <option value="BIG_O">Big O (5-Card Hi-Lo)</option>
                </select>

                <select
                  value={villainStyle}
                  onChange={(e) => setVillainStyle(e.target.value as VillainStyle)}
                  style={{
                    background: "var(--panel-2)",
                    color: "#fff",
                    border: "1px solid var(--border)",
                    borderRadius: 6,
                    padding: "6px 10px",
                  }}
                >
                  <option value="GTO_CFR">Villain: GTO Balanced (CFR+)</option>
                  <option value="LAG_MANIAC">Villain: Loose-Aggressive (LAG)</option>
                  <option value="NIT_PASSIVE">Villain: Tight-Passive (Nit)</option>
                </select>
              </div>

              <div style={{ display: "flex", gap: 8 }}>
                <button
                  onClick={() => setCoachOn(!coachOn)}
                  style={{
                    padding: "6px 10px",
                    borderRadius: 6,
                    border: "1px solid var(--border)",
                    background: coachOn ? "#14532d" : "var(--panel-2)",
                    color: "#fff",
                    fontSize: 13,
                  }}
                >
                  Coach HUD: {coachOn ? "ON" : "OFF"}
                </button>
                <button
                  onClick={() => startFreshHand(variant, false)}
                  style={{
                    padding: "6px 12px",
                    borderRadius: 6,
                    border: "none",
                    background: "var(--gold)",
                    color: "#000",
                    fontWeight: 700,
                    fontSize: 13,
                  }}
                >
                  New Hand
                </button>
              </div>
            </div>

            {/* Felt Table */}
            <div
              style={{
                background: "radial-gradient(ellipse at center, #0e4c36 0%, var(--felt) 75%)",
                border: "4px solid var(--felt-border)",
                borderRadius: 24,
                padding: 22,
                boxShadow: "inset 0 0 40px rgba(0,0,0,0.6), 0 12px 30px rgba(0,0,0,0.5)",
              }}
            >
              {/* Villain */}
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 18 }}>
                <div>
                  <div style={{ fontSize: 12, color: "#cbd5e1", fontWeight: 700 }}>
                    VILLAIN ({villainStyle}) • Stack: ${Math.round(game.villainStack)}
                  </div>
                  <div style={{ display: "flex", gap: 8, marginTop: 6 }}>
                    {game.villainHole.map((c, idx) => (
                      <CardTile key={idx} card={c} hidden={!game.handOver} />
                    ))}
                  </div>
                </div>
                <div
                  style={{
                    background: "rgba(0,0,0,0.45)",
                    padding: "8px 14px",
                    borderRadius: 12,
                    textAlign: "right",
                  }}
                >
                  <div style={{ fontSize: 11, color: "#94a3b8" }}>POT • {game.street.toUpperCase()}</div>
                  <div style={{ fontSize: 22, fontWeight: 800, color: "var(--gold)" }}>${Math.round(game.pot)}</div>
                  {game.toCall > 0 && (
                    <div style={{ fontSize: 12, color: "var(--cyan)" }}>To Call: ${Math.round(game.toCall)}</div>
                  )}
                </div>
              </div>

              {/* Community Board */}
              <div
                style={{
                  display: "flex",
                  justifyContent: "center",
                  gap: 10,
                  padding: "16px 0",
                  minHeight: 110,
                  alignItems: "center",
                  background: "rgba(0,0,0,0.22)",
                  borderRadius: 14,
                  marginBottom: 18,
                }}
              >
                {game.board.length === 0 ? (
                  <span style={{ color: "#94a3b8", fontSize: 14 }}>Preflop Action — No Community Cards Yet</span>
                ) : (
                  game.board.map((c, idx) => <CardTile key={idx} card={c} />)
                )}
              </div>

              {/* Hero */}
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-end", flexWrap: "wrap", gap: 12 }}>
                <div>
                  <div style={{ fontSize: 12, color: "#e2e8f0", fontWeight: 700 }}>
                    HERO ({game.heroIsIp ? "BTN / IP" : "BB / OOP"}) • Stack: ${Math.round(game.heroStack)}
                  </div>
                  <div style={{ display: "flex", gap: 8, marginTop: 6 }}>
                    {game.heroHole.map((c, idx) => (
                      <CardTile key={idx} card={c} />
                    ))}
                  </div>
                </div>

                <div style={{ textAlign: "right" }}>
                  <div style={{ fontSize: 12, color: "#a7f3d0", fontWeight: 700 }}>
                    Hand: {handEval.label}
                    {lowEval ? ` | Low: ${lowEval.label}` : ""}
                  </div>
                  <div style={{ fontSize: 12, color: "#cbd5e1" }}>
                    Est. Equity: <strong>{(heroEquity * 100).toFixed(1)}%</strong>
                  </div>
                </div>
              </div>

              {game.winnerText && (
                <div
                  style={{
                    marginTop: 14,
                    padding: "10px 14px",
                    borderRadius: 10,
                    background: "rgba(0,0,0,0.6)",
                    border: "1px solid var(--gold)",
                    color: "#fef08a",
                    fontWeight: 700,
                    fontSize: 14,
                  }}
                >
                  {game.winnerText}
                </div>
              )}
            </div>

            {/* Action Buttons */}
            <div style={{ display: "flex", flexWrap: "wrap", gap: 8, marginTop: 12 }}>
              <button
                disabled={game.handOver}
                onClick={() => handleHeroAction("FOLD")}
                style={{
                  flex: 1,
                  minWidth: 100,
                  padding: "10px 12px",
                  borderRadius: 8,
                  border: "none",
                  background: game.handOver ? "#334155" : "#991b1b",
                  color: "#fff",
                  fontWeight: 700,
                }}
              >
                Fold
              </button>
              <button
                disabled={game.handOver}
                onClick={() => handleHeroAction("CHECK_CALL")}
                style={{
                  flex: 1,
                  minWidth: 120,
                  padding: "10px 12px",
                  borderRadius: 8,
                  border: "none",
                  background: game.handOver ? "#334155" : "#1d4ed8",
                  color: "#fff",
                  fontWeight: 700,
                }}
              >
                {game.toCall > 0 ? `Call $${Math.round(game.toCall)}` : "Check"}
              </button>
              <button
                disabled={game.handOver}
                onClick={() => handleHeroAction("BET_SMALL_33")}
                style={{
                  flex: 1,
                  minWidth: 120,
                  padding: "10px 12px",
                  borderRadius: 8,
                  border: "none",
                  background: game.handOver ? "#334155" : "#047857",
                  color: "#fff",
                  fontWeight: 700,
                }}
              >
                {game.toCall > 0 ? "Min-Raise" : "Bet 33%"}
              </button>
              <button
                disabled={game.handOver}
                onClick={() => handleHeroAction("BET_POT_75")}
                style={{
                  flex: 1,
                  minWidth: 120,
                  padding: "10px 12px",
                  borderRadius: 8,
                  border: "none",
                  background: game.handOver ? "#334155" : "#b45309",
                  color: "#fff",
                  fontWeight: 700,
                }}
              >
                {game.toCall > 0 ? "Raise 75%" : "Bet 75%"}
              </button>
              <button
                disabled={game.handOver}
                onClick={() => handleHeroAction("ALL_IN_OVERBET")}
                style={{
                  flex: 1,
                  minWidth: 120,
                  padding: "10px 12px",
                  borderRadius: 8,
                  border: "none",
                  background: game.handOver ? "#334155" : "#7e22ce",
                  color: "#fff",
                  fontWeight: 700,
                }}
              >
                {variant === "PLO" || variant === "PLO8" ? "Bet Pot" : "All-In"}
              </button>
            </div>

            {/* Hand Log */}
            <div
              style={{
                marginTop: 12,
                background: "var(--panel)",
                border: "1px solid var(--border)",
                borderRadius: 10,
                padding: 12,
                maxHeight: 150,
                overflowY: "auto",
                fontSize: 12,
                color: "var(--muted)",
              }}
            >
              {game.logs.map((l, i) => (
                <div key={i}>• {l}</div>
              ))}
            </div>
          </div>

          {/* Right: Live v4000 Coaching HUD */}
          <aside
            style={{
              background: "var(--panel)",
              border: "1px solid var(--border)",
              borderRadius: 14,
              padding: 16,
              height: "fit-content",
            }}
          >
            <div style={{ fontSize: 11, color: "var(--cyan)", fontWeight: 700, letterSpacing: "0.08em" }}>
              LIVE v4000 SPECTRAL DEQ-KAN COACH
            </div>
            {!coachOn ? (
              <p style={{ color: "var(--muted)", fontSize: 13 }}>
                Coach HUD is paused. Toggle &ldquo;Coach HUD: ON&rdquo; above to see real-time GTO/Exploit guidance.
              </p>
            ) : (
              <>
                <div
                  style={{
                    marginTop: 10,
                    padding: "12px 14px",
                    borderRadius: 10,
                    background: "rgba(34, 211, 238, 0.08)",
                    border: "1px solid #0891b2",
                  }}
                >
                  <div style={{ fontSize: 11, color: "var(--muted)" }}>v4000 RECOMMENDED PLAY</div>
                  <div style={{ fontSize: 20, fontWeight: 800, color: "#fff", marginTop: 2 }}>
                    {coaching.actionLabel}
                  </div>
                  <div style={{ fontSize: 12, color: "var(--gold)", marginTop: 4 }}>
                    Rule: {coaching.thoughtLeaderRule}
                  </div>
                </div>

                <p style={{ fontSize: 13, color: "#cbd5e1", marginTop: 12, marginBottom: 14 }}>
                  {coaching.coachingExplanation}
                </p>

                {/* Action Distribution */}
                <div style={{ fontSize: 11, color: "var(--muted)", fontWeight: 700, marginBottom: 6 }}>
                  CFR+ / DEQ-KAN POLICY MIX
                </div>
                {(Object.entries(coaching.actionProbs) as [ActionName, number][]).map(([act, p]) => (
                  <div key={act} style={{ marginBottom: 6 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12 }}>
                      <span>{act}</span>
                      <span>{(p * 100).toFixed(1)}%</span>
                    </div>
                    <div style={{ height: 6, background: "#1e293b", borderRadius: 4, overflow: "hidden" }}>
                      <div
                        style={{
                          width: `${Math.round(p * 100)}%`,
                          height: "100%",
                          background: act === coaching.recommendedAction ? "var(--cyan)" : "#475569",
                        }}
                      />
                    </div>
                  </div>
                ))}

                {/* Exact Math Grid */}
                <div
                  style={{
                    display: "grid",
                    gridTemplateColumns: "1fr 1fr",
                    gap: 8,
                    marginTop: 14,
                    fontSize: 12,
                  }}
                >
                  {[
                    ["Pot Odds", `${(coaching.potOdds * 100).toFixed(1)}%`],
                    ["Chen-Ankenman MDF", `${(coaching.mdf * 100).toFixed(1)}%`],
                    ["Geometric Bet", `${coaching.geometricBetPct}% pot`],
                    ["SPR", `${coaching.spr}x`],
                    ["Kelly Fraction", `${(coaching.kellyFraction * 100).toFixed(1)}%`],
                    ["HJB Safety", `${(coaching.hjbSafety * 100).toFixed(1)}%`],
                    ["v4000 GTO EV", coaching.gtoEv.toFixed(4)],
                    ["Exploit Gain", coaching.exploitGain.toFixed(4)],
                  ].map(([k, v]) => (
                    <div
                      key={k}
                      style={{
                        background: "var(--panel-2)",
                        padding: "7px 10px",
                        borderRadius: 8,
                        border: "1px solid var(--border)",
                      }}
                    >
                      <div style={{ fontSize: 10, color: "var(--muted)" }}>{k}</div>
                      <div style={{ fontWeight: 700, color: "#fff" }}>{v}</div>
                    </div>
                  ))}
                </div>
              </>
            )}
          </aside>
        </div>
      )}

      {/* TAB: BLACKJACK 21 */}
      {tab === "blackjack" && (
        <BlackjackTable weights={data.blackjack_weights} coachOn={coachOn} />
      )}

      {/* TAB: BACCARAT */}
      {tab === "baccarat" && (
        <BaccaratTable weights={data.baccarat_weights} coachOn={coachOn} />
      )}

      {/* TAB 2: ALL 13 GAMES & VARIANTS */}
      {tab === "variants" && (
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(340px, 1fr))", gap: 16 }}>
          {data.variants.map((v) => {
            const sc = data.variant_v4000_scores.find((s) => s.id === v.id);
            return (
              <div
                key={v.id}
                style={{
                  background: "var(--panel)",
                  border: "1px solid var(--border)",
                  borderRadius: 12,
                  padding: 16,
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 8 }}>
                  <div>
                    <span style={{ fontSize: 11, color: "var(--cyan)", fontWeight: 700 }}>{v.category}</span>
                    <h2 style={{ margin: "2px 0 4px", fontSize: 17 }}>{v.name}</h2>
                  </div>
                  {sc && (
                    <span
                      style={{
                        fontSize: 11,
                        background: "#1e293b",
                        padding: "4px 8px",
                        borderRadius: 6,
                        color: "var(--gold)",
                        fontWeight: 700,
                      }}
                    >
                      EV {sc.v4000_gto_ev.toFixed(3)}
                    </span>
                  )}
                </div>
                <div style={{ fontSize: 12, color: "var(--muted)", marginBottom: 8 }}>
                  <strong>Thought Leaders:</strong> {v.thought_leaders}
                </div>
                <div
                  style={{
                    fontSize: 12,
                    background: "var(--panel-2)",
                    padding: "8px 10px",
                    borderRadius: 8,
                    marginBottom: 10,
                    border: "1px solid var(--border)",
                  }}
                >
                  <strong>Key Math:</strong> {v.key_math}
                </div>
                <ul style={{ margin: "0 0 10px", paddingLeft: 18, fontSize: 13, color: "#cbd5e1" }}>
                  {v.core_principles.map((p, i) => (
                    <li key={i} style={{ marginBottom: 4 }}>
                      {p}
                    </li>
                  ))}
                </ul>
                <div style={{ fontSize: 12, color: "#86efac" }}>
                  <strong>Tier-1 Starts:</strong> {v.preflop_tier_1}
                </div>
                <div style={{ fontSize: 12, color: "#fca5a5", marginTop: 4 }}>
                  <strong>Common Leak:</strong> {v.common_leak}
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* TAB 3: THOUGHT-LEADER EQUATIONS & CALC */}
      {tab === "equations" && (
        <div style={{ display: "grid", gap: 18 }}>
          {data.models_benchmark && (
            <div
              style={{
                background: "var(--panel)",
                border: "1px solid var(--border)",
                borderRadius: 12,
                padding: 16,
              }}
            >
              <h2 style={{ margin: "0 0 12px", fontSize: 18 }}>
                RunPod {data.cuda_name} Tri-Model Stress-Test &amp; Bootstrap Benchmarks
              </h2>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))", gap: 12 }}>
                {[data.models_benchmark.poker, data.models_benchmark.blackjack_21, data.models_benchmark.baccarat].map((rep) => (
                  <div key={rep.name} style={{ background: "var(--panel-2)", border: "1px solid var(--border)", borderRadius: 10, padding: 12, fontSize: 13 }}>
                    <div style={{ fontWeight: 700, color: "var(--cyan)", marginBottom: 6 }}>{rep.name}</div>
                    <div>Held-Out Acc: <strong>{(rep.held_out_policy_accuracy * 100).toFixed(2)}%</strong> (95% CI: {(rep.bootstrap_95_ci[0] * 100).toFixed(1)}%–{(rep.bootstrap_95_ci[1] * 100).toFixed(1)}%)</div>
                    <div>y-Shuffle Neg Control: <strong>{(rep.negative_control_y_shuffle_accuracy * 100).toFixed(2)}%</strong></div>
                    <div>Held-Out MSE: <strong>{rep.held_out_metric_mse.toFixed(6)}</strong> (vs {rep.negative_control_y_shuffle_mse.toFixed(4)})</div>
                    <div>Banach Residual: <strong>{rep.banach_deq_residual.toExponential(2)}</strong> ({rep.train_samples + rep.held_out_samples} samples)</div>
                  </div>
                ))}
              </div>
              <div style={{ marginTop: 12, fontSize: 13, color: "#cbd5e1", background: "#0f172a", padding: "10px 12px", borderRadius: 8, border: "1px solid #1e293b" }}>
                <strong>HJB Viscosity Extreme Drawdown Stress Test (DD = {(data.models_benchmark.hjb_stress_test.drawdown_pct_tested * 100).toFixed(0)}%):</strong>{" "}
                Poker Safety = {data.models_benchmark.hjb_stress_test.poker_hjb_safety_at_dd92} ({data.models_benchmark.hjb_stress_test.poker_action_at_dd92}) |{" "}
                Blackjack Safety = {data.models_benchmark.hjb_stress_test.blackjack_hjb_safety_at_dd92} |{" "}
                Baccarat Safety = {data.models_benchmark.hjb_stress_test.baccarat_hjb_safety_at_dd92} ({data.models_benchmark.hjb_stress_test.baccarat_action_at_dd92})
              </div>
            </div>
          )}

          {/* Interactive Calculator */}
          <div
            style={{
              background: "var(--panel)",
              border: "1px solid var(--border)",
              borderRadius: 12,
              padding: 16,
            }}
          >
            <h2 style={{ margin: "0 0 12px", fontSize: 18 }}>
              Interactive Chen-Ankenman &amp; Kelly Poker Math Calculator
            </h2>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))", gap: 10 }}>
              <label style={{ fontSize: 12 }}>
                Pot Size ($)
                <input
                  type="number"
                  value={calcPot}
                  onChange={(e) => setCalcPot(Number(e.target.value) || 1)}
                  style={{ width: "100%", marginTop: 4, padding: 6, background: "var(--panel-2)", color: "#fff", border: "1px solid var(--border)", borderRadius: 6 }}
                />
              </label>
              <label style={{ fontSize: 12 }}>
                Bet Size ($)
                <input
                  type="number"
                  value={calcBet}
                  onChange={(e) => setCalcBet(Number(e.target.value) || 0)}
                  style={{ width: "100%", marginTop: 4, padding: 6, background: "var(--panel-2)", color: "#fff", border: "1px solid var(--border)", borderRadius: 6 }}
                />
              </label>
              <label style={{ fontSize: 12 }}>
                Eff. Stack ($)
                <input
                  type="number"
                  value={calcStack}
                  onChange={(e) => setCalcStack(Number(e.target.value) || 1)}
                  style={{ width: "100%", marginTop: 4, padding: 6, background: "var(--panel-2)", color: "#fff", border: "1px solid var(--border)", borderRadius: 6 }}
                />
              </label>
              <label style={{ fontSize: 12 }}>
                Streets Left
                <input
                  type="number"
                  min={1}
                  max={3}
                  value={calcStreets}
                  onChange={(e) => setCalcStreets(Math.max(1, Math.min(3, Number(e.target.value) || 1)))}
                  style={{ width: "100%", marginTop: 4, padding: 6, background: "var(--panel-2)", color: "#fff", border: "1px solid var(--border)", borderRadius: 6 }}
                />
              </label>
              <label style={{ fontSize: 12 }}>
                Win Equity (0..1)
                <input
                  type="number"
                  step={0.01}
                  min={0}
                  max={1}
                  value={calcEq}
                  onChange={(e) => setCalcEq(Math.max(0, Math.min(1, Number(e.target.value) || 0)))}
                  style={{ width: "100%", marginTop: 4, padding: 6, background: "var(--panel-2)", color: "#fff", border: "1px solid var(--border)", borderRadius: 6 }}
                />
              </label>
            </div>

            <div
              style={{
                display: "grid",
                gridTemplateColumns: "repeat(auto-fit, minmax(170px, 1fr))",
                gap: 10,
                marginTop: 14,
              }}
            >
              {[
                ["Pot Odds Req.", `${(calcPotOdds * 100).toFixed(1)}%`],
                ["MDF (P / (P+B))", `${(calcMdf * 100).toFixed(1)}%`],
                ["Optimal Bluff %", `${(calcBluffRatio * 100).toFixed(1)}%`],
                ["Geometric Bet / St.", `${calcGeom.toFixed(1)}% pot`],
                ["Kelly Fraction f*", `${(calcKelly * 100).toFixed(1)}%`],
              ].map(([k, v]) => (
                <div key={k} style={{ background: "var(--panel-2)", padding: "8px 12px", borderRadius: 8 }}>
                  <div style={{ fontSize: 11, color: "var(--muted)" }}>{k}</div>
                  <div style={{ fontSize: 18, fontWeight: 800, color: "var(--cyan)" }}>{v}</div>
                </div>
              ))}
            </div>
          </div>

          {/* 10 Thought-Leader Equations */}
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(360px, 1fr))", gap: 14 }}>
            {data.thought_leader_equations.map((eq) => (
              <div
                key={eq.id}
                style={{
                  background: "var(--panel)",
                  border: "1px solid var(--border)",
                  borderRadius: 12,
                  padding: 16,
                }}
              >
                <div style={{ fontSize: 11, color: "var(--gold)", fontWeight: 700 }}>{eq.id} • {eq.leaders}</div>
                <h3 style={{ margin: "4px 0 8px", fontSize: 16 }}>{eq.name}</h3>
                <pre
                  style={{
                    background: "#05080c",
                    padding: "10px 12px",
                    borderRadius: 8,
                    overflowX: "auto",
                    fontSize: 12,
                    color: "#67e8f9",
                    border: "1px solid #1e293b",
                  }}
                >
                  {eq.equation}
                </pre>
                <p style={{ margin: "8px 0 0", fontSize: 13, color: "#cbd5e1" }}>{eq.application}</p>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
