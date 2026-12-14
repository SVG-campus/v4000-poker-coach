import type { VariantId, Street, VillainStyle } from "./pokerEngine";

export type ActionName = "FOLD" | "CHECK_CALL" | "BET_SMALL_33" | "BET_POT_75" | "ALL_IN_OVERBET";
export type BjActionName = "HIT" | "STAND" | "DOUBLE" | "SPLIT" | "SURRENDER";
export type BaccActionName = "BET_BANKER" | "BET_PLAYER" | "SKIP_NO_BET" | "PRESS_KELLY" | "AVOID_TIE_TRAP";

export interface CompactWeightsGeneric<T extends string = string> {
  in_dim: number;
  hidden_dim: number;
  k_steps: number;
  gamma: number;
  actions: T[];
  in_proj_w: number[][];
  in_proj_b: number[];
  outer_ln_w: number[];
  outer_ln_b: number[];
  w_lin: number[][];
  w_cheb: number[][];
  deq_gate: number;
  metric_head_0_w: number[][];
  metric_head_0_b: number[];
  metric_head_2_w: number[][];
  metric_head_2_b: number[];
  policy_head_0_w: number[][];
  policy_head_0_b: number[];
  policy_head_2_w: number[][];
  policy_head_2_b: number[];
}

export type CompactWeights = CompactWeightsGeneric<ActionName>;

export interface PokerSpotInput {
  variant: VariantId | "STUD" | "RAZZ" | "TD_27" | "OFC_PINEAPPLE" | "HORSE_MIXED";
  handEquity: number;
  potSize: number;
  betToCall: number;
  effectiveStack: number;
  isInPosition: boolean;
  street: Street;
  boardWetness: number;
  nutAdvantage: number;
  rangeAdvantage: number;
  blockerScore: number;
  icmPressure: number;
  sessionDrawdownPct: number;
  villainStyle: VillainStyle;
}

export interface V4000CoachingResult {
  recommendedAction: ActionName;
  actionLabel: string;
  actionProbs: Record<ActionName, number>;
  gtoEv: number;
  exploitGain: number;
  hjbSafety: number;
  banachResidual: number;
  potOdds: number;
  mdf: number;
  bluffRatio: number;
  geometricBetPct: number;
  kellyFraction: number;
  spr: number;
  hjbStatus: "SAFE" | "CAUTION" | "STOP_LOSS_TRIGGER";
  thoughtLeaderRule: string;
  coachingExplanation: string;
}

export interface BlackjackSpotInput {
  playerTotal: number;
  dealerUp: number; // 2..11 (11 = Ace)
  isSoft: boolean;
  isPair: boolean;
  pairRank: number;
  trueCount: number;
  decksRemaining: number;
  canDouble: boolean;
  canSplit: boolean;
  canSurrender: boolean;
  sessionDrawdownPct: number;
}

export interface BlackjackCoachingResult {
  recommendedAction: BjActionName;
  actionProbs: Record<BjActionName, number>;
  playerEvScore: number;
  countAdvantageScore: number;
  hjbSafety: number;
  banachResidual: number;
  kellyUnits: number;
  estimatedEdgePct: number;
  thoughtLeaderRule: string;
  coachingExplanation: string;
}

export interface BaccaratSpotInput {
  shoeRichnessHigh: number;
  shoeRichness456: number;
  streakBanker: number;
  streakPlayer: number;
  sessionDrawdownPct: number;
}

export interface BaccaratCoachingResult {
  recommendedAction: BaccActionName;
  actionProbs: Record<BaccActionName, number>;
  netEvScore: number;
  kellyFraction: number;
  hjbSafety: number;
  banachResidual: number;
  bankerHouseEdgePct: number;
  playerHouseEdgePct: number;
  tieHouseEdgePct: number;
  thoughtLeaderRule: string;
  coachingExplanation: string;
}

const VARIANT_ORDER = [
  "NLH",
  "PLO",
  "PLO5",
  "SHORT_DECK",
  "PLO8",
  "BIG_O",
  "STUD",
  "RAZZ",
  "TD_27",
  "OFC_PINEAPPLE",
  "HORSE_MIXED",
];

function sigmoid(x: number): number {
  const c = Math.max(-40, Math.min(40, x));
  return 1 / (1 + Math.exp(-c));
}

function silu(x: number): number {
  return x * sigmoid(x);
}

function matVec(w: number[][], x: number[], b?: number[]): number[] {
  const out = new Array<number>(w.length);
  for (let i = 0; i < w.length; i++) {
    let sum = b ? b[i] : 0;
    const row = w[i];
    for (let j = 0; j < x.length; j++) {
      sum += row[j] * x[j];
    }
    out[i] = sum;
  }
  return out;
}

function layerNorm(x: number[], w: number[], b: number[], eps = 1e-5): number[] {
  const n = x.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;
  let v = 0;
  for (let i = 0; i < n; i++) {
    const d = x[i] - mean;
    v += d * d;
  }
  v /= n;
  const invStd = 1 / Math.sqrt(v + eps);
  return x.map((val, i) => ((val - mean) * invStd) * w[i] + b[i]);
}

function softmax(logits: number[]): number[] {
  const mx = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - mx));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

function runSpectralDeqKanForward<T extends string>(
  x: number[],
  weights: CompactWeightsGeneric<T>
): {
  recommendedAction: T;
  actionProbs: Record<T, number>;
  metrics: number[];
  banachResidual: number;
} {
  const u = matVec(weights.in_proj_w, x, weights.in_proj_b);
  const uNormed = layerNorm(u, weights.outer_ln_w, weights.outer_ln_b).map((v) => Math.tanh(v));
  let z = uNormed.map((v) => 0.3 * v);
  let res = 0;

  for (let k = 0; k < weights.k_steps; k++) {
    const lin = matVec(weights.w_lin, z);
    const t2 = z.map((v) => 2 * Math.tanh(v) ** 2 - 1);
    const cheb = matVec(weights.w_cheb, t2);
    const fz = uNormed.map((un, i) => Math.tanh(0.3 * un + 0.22 * lin[i] + 0.08 * cheb[i]));
    const zNext = z.map((zv, i) => (1 - weights.gamma) * zv + weights.gamma * fz[i]);
    res = Math.max(...zNext.map((zn, i) => Math.abs(zn - z[i])));
    z = zNext;
  }

  const gate = sigmoid(weights.deq_gate);
  const h = u.map((uv, i) => uv + gate * z[i]);

  const mHidden = matVec(weights.metric_head_0_w, h, weights.metric_head_0_b).map(silu);
  const metrics = matVec(weights.metric_head_2_w, mHidden, weights.metric_head_2_b).map(sigmoid);

  const pHidden = matVec(weights.policy_head_0_w, h, weights.policy_head_0_b).map(silu);
  const logits = matVec(weights.policy_head_2_w, pHidden, weights.policy_head_2_b);
  const probsArr = softmax(logits);

  let bestIdx = 0;
  for (let i = 1; i < probsArr.length; i++) {
    if (probsArr[i] > probsArr[bestIdx]) bestIdx = i;
  }
  const recommendedAction = weights.actions[bestIdx];
  const actionProbs = {} as Record<T, number>;
  weights.actions.forEach((a, idx) => {
    actionProbs[a] = Number(probsArr[idx].toFixed(4));
  });

  return { recommendedAction, actionProbs, metrics, banachResidual: res };
}

export function evaluateSpotWithV4000(
  input: PokerSpotInput,
  weights: CompactWeights
): V4000CoachingResult {
  const potOdds = input.betToCall > 0 ? input.betToCall / (input.potSize + input.betToCall) : 0;
  const mdf = input.betToCall > 0 ? input.potSize / (input.potSize + input.betToCall) : 1;
  const spr = input.effectiveStack / Math.max(input.potSize, 1);
  const sprNorm = Math.min(spr / 15, 1);
  const streetMap: Record<Street, number> = {
    preflop: 0,
    flop: 0.33,
    turn: 0.67,
    river: 1.0,
    showdown: 1.0,
  };
  const streetNorm = streetMap[input.street] ?? 0.33;
  const kelly = Math.max(0.02, Math.min(0.95, (input.handEquity - potOdds) * 1.4));

  const villainStats =
    input.villainStyle === "LAG_MANIAC"
      ? { vpip: 0.48, fold: 0.32, agg: 0.68 }
      : input.villainStyle === "NIT_PASSIVE"
      ? { vpip: 0.17, fold: 0.64, agg: 0.18 }
      : { vpip: 0.27, fold: 0.48, agg: 0.38 };

  const x = new Array<number>(weights.in_dim).fill(0);
  x[0] = input.handEquity;
  x[1] = potOdds;
  x[2] = mdf;
  x[3] = sprNorm;
  x[4] = input.isInPosition ? 1 : 0;
  x[5] = streetNorm;
  x[6] = input.boardWetness;
  x[7] = input.nutAdvantage;
  x[8] = input.rangeAdvantage;
  x[9] = input.blockerScore;
  x[10] = input.icmPressure;
  x[11] = kelly;
  x[12] = input.sessionDrawdownPct;
  x[13] = villainStats.vpip;
  x[14] = villainStats.fold;
  x[15] = villainStats.agg;

  const vIdx = VARIANT_ORDER.indexOf(input.variant);
  if (16 + (vIdx >= 0 ? vIdx : 0) < x.length) {
    x[16 + (vIdx >= 0 ? vIdx : 0)] = 1;
  }

  const { recommendedAction, actionProbs, metrics, banachResidual } = runSpectralDeqKanForward(x, weights);

  const streetsLeft = input.street === "preflop" ? 3 : input.street === "flop" ? 2 : 1;
  const geomBet =
    ((Math.pow(1 + (2 * input.effectiveStack) / Math.max(input.potSize, 1), 1 / streetsLeft) - 1) / 2) * 100;
  const bluffRatio = input.betToCall > 0 ? input.betToCall / (input.potSize + 2 * input.betToCall) : 0.33;

  const hjbStatus: "SAFE" | "CAUTION" | "STOP_LOSS_TRIGGER" =
    input.sessionDrawdownPct >= 0.75 ? "STOP_LOSS_TRIGGER" : input.sessionDrawdownPct >= 0.45 ? "CAUTION" : "SAFE";

  const labelMap: Record<ActionName, string> = {
    FOLD: "Fold (Discipline)",
    CHECK_CALL: input.betToCall > 0 ? `Call $${Math.round(input.betToCall)}` : "Check (Pot Control)",
    BET_SMALL_33: input.betToCall > 0 ? "Min-Raise / Value 33%" : `Bet 33% Pot ($${Math.max(10, Math.round(input.potSize * 0.33))})`,
    BET_POT_75: input.betToCall > 0 ? `Raise 75% Pot ($${Math.max(20, Math.round(input.potSize * 0.75 + input.betToCall))})` : `Bet 75% Pot ($${Math.max(15, Math.round(input.potSize * 0.75))})`,
    ALL_IN_OVERBET: `All-In / Overbet ($${Math.round(input.effectiveStack)})`,
  };

  let thoughtLeaderRule = "Chen & Ankenman Indifference + CFR+ Nash Equilibrium";
  let coachingExplanation = "";

  if (input.betToCall > 0) {
    if (recommendedAction === "FOLD") {
      thoughtLeaderRule = "Sklansky FTOP + Chen-Ankenman Pot Odds";
      coachingExplanation = `Your estimated equity (${(input.handEquity * 100).toFixed(1)}%) is below the ${(potOdds * 100).toFixed(1)}% pot-odds threshold, and your blocker score (${(input.blockerScore * 100).toFixed(0)}%) does not justify a bluff-raise. Folding preserves bankroll under Kelly & HJB constraints.`;
    } else if (recommendedAction === "CHECK_CALL") {
      thoughtLeaderRule = `Chen-Ankenman MDF (${(mdf * 100).toFixed(1)}%)`;
      coachingExplanation = `You need ${(potOdds * 100).toFixed(1)}% equity to call and hold ${(input.handEquity * 100).toFixed(1)}%. Defending here satisfies Minimum Defense Frequency (${(mdf * 100).toFixed(1)}%) so villain cannot profitably auto-bluff.`;
    } else {
      thoughtLeaderRule = "Zinkevich-Brown-Sandholm CFR+ & Nut-Advantage Polarization";
      coachingExplanation = `Strong equity (${(input.handEquity * 100).toFixed(1)}%) or high blocker leverage (${(input.blockerScore * 100).toFixed(0)}%) favors raising to capture fold equity and geometric pot growth (${geomBet.toFixed(0)}% per street).`;
    }
  } else {
    if (recommendedAction === "CHECK_CALL") {
      thoughtLeaderRule = "Sklansky Pot Control & Range Protection";
      coachingExplanation = `With ${(input.handEquity * 100).toFixed(1)}% equity and moderate range advantage, checking protects your medium-strength check-back range and controls SPR (${spr.toFixed(1)}).`;
    } else if (recommendedAction === "BET_SMALL_33") {
      thoughtLeaderRule = "Libratus/Pluribus Range-Advantage Small C-Bet (33%)";
      coachingExplanation = `High range advantage (${(input.rangeAdvantage * 100).toFixed(0)}%) on this texture favors a 33% pot bet to deny equity cheaply and force villain's marginal hands into tough MDF decisions.`;
    } else {
      thoughtLeaderRule = "Chen-Ankenman Geometric Sizing & Polarized Value/Bluff";
      coachingExplanation = `Nut advantage (${(input.nutAdvantage * 100).toFixed(0)}%) + ${(input.handEquity * 100).toFixed(1)}% equity supports a polarized large bet (~${Math.min(125, Math.round(geomBet))}% geometric target) to maximize EV.`;
    }
  }

  return {
    recommendedAction,
    actionLabel: labelMap[recommendedAction],
    actionProbs,
    gtoEv: Number(metrics[0].toFixed(4)),
    exploitGain: Number(metrics[1].toFixed(4)),
    hjbSafety: Number(metrics[2].toFixed(4)),
    banachResidual: Number(banachResidual.toFixed(7)),
    potOdds: Number(potOdds.toFixed(4)),
    mdf: Number(mdf.toFixed(4)),
    bluffRatio: Number(bluffRatio.toFixed(4)),
    geometricBetPct: Number(geomBet.toFixed(1)),
    kellyFraction: Number(kelly.toFixed(4)),
    spr: Number(spr.toFixed(2)),
    hjbStatus,
    thoughtLeaderRule,
    coachingExplanation,
  };
}

export function evaluateBlackjackWithV4000(
  input: BlackjackSpotInput,
  weights: CompactWeightsGeneric<BjActionName>
): BlackjackCoachingResult {
  const rawEdge = -0.005 + 0.005 * input.trueCount;
  const kelly = Math.max(0.05, Math.min(0.95, Math.max(0, rawEdge) * 18.0));
  const x = [
    input.playerTotal / 21.0,
    input.dealerUp / 11.0,
    input.isSoft ? 1 : 0,
    input.isPair ? 1 : 0,
    input.pairRank / 11.0,
    Math.max(0, Math.min(1, (input.trueCount + 6.0) / 12.0)),
    Math.max(0, Math.min(1, input.decksRemaining / 6.0)),
    input.canDouble ? 1 : 0,
    input.canSplit ? 1 : 0,
    input.canSurrender ? 1 : 0,
    input.sessionDrawdownPct,
    kelly,
  ];

  const { recommendedAction, actionProbs, metrics, banachResidual } = runSpectralDeqKanForward(x, weights);

  // Enforce legality if Double/Split/Surrender is unavailable after hit
  let finalAction = recommendedAction;
  if (finalAction === "DOUBLE" && !input.canDouble) finalAction = "HIT";
  if (finalAction === "SPLIT" && !input.canSplit) finalAction = input.playerTotal >= 17 ? "STAND" : "HIT";
  if (finalAction === "SURRENDER" && !input.canSurrender) finalAction = "HIT";

  let kellyUnits = 1;
  if (input.trueCount >= 5) kellyUnits = 12;
  else if (input.trueCount >= 4) kellyUnits = 8;
  else if (input.trueCount >= 3) kellyUnits = 6;
  else if (input.trueCount >= 2) kellyUnits = 4;
  else if (input.trueCount >= 1) kellyUnits = 2;

  const edgePct = Number((rawEdge * 100).toFixed(2));
  const isIllustrious =
    (input.playerTotal === 16 && input.dealerUp === 10 && input.trueCount >= 0) ||
    (input.playerTotal === 15 && input.dealerUp === 10 && input.trueCount >= 4) ||
    (input.playerTotal === 12 && input.dealerUp === 3 && input.trueCount >= 2) ||
    (input.playerTotal === 12 && input.dealerUp === 2 && input.trueCount >= 3) ||
    (input.playerTotal === 11 && input.dealerUp === 11 && input.trueCount >= 1);

  const thoughtLeaderRule = isIllustrious
    ? "Don Schlesinger Illustrious 18 Count Deviation"
    : "Edward Thorp Basic Strategy + Hi-Lo Kelly Bet Ramp";

  const coachingExplanation = `Player ${input.isSoft ? "Soft " : ""}${input.playerTotal} vs Dealer ${input.dealerUp === 11 ? "A" : input.dealerUp} at True Count ${input.trueCount >= 0 ? "+" : ""}${input.trueCount.toFixed(1)} (Edge: ${edgePct >= 0 ? "+" : ""}${edgePct}%). Optimal play: ${finalAction}. Kelly Bet Ramp: ${kellyUnits}x base unit.`;

  return {
    recommendedAction: finalAction,
    actionProbs,
    playerEvScore: Number(metrics[0].toFixed(4)),
    countAdvantageScore: Number(metrics[1].toFixed(4)),
    hjbSafety: Number(metrics[2].toFixed(4)),
    banachResidual: Number(banachResidual.toFixed(7)),
    kellyUnits,
    estimatedEdgePct: edgePct,
    thoughtLeaderRule,
    coachingExplanation,
  };
}

export function evaluateBaccaratWithV4000(
  input: BaccaratSpotInput,
  weights: CompactWeightsGeneric<BaccActionName>
): BaccaratCoachingResult {
  const bEdge = -0.0106 + (input.shoeRichness456 - 0.5) * 0.024;
  const pEdge = -0.0124 + (0.5 - input.shoeRichness456) * 0.020;
  const tieEdge = -0.1436 + (input.shoeRichnessHigh - 0.5) * 0.04;
  const d7Edge = -0.0761 + (input.shoeRichnessHigh - 0.5) * 0.08;
  const kelly = Math.max(0.02, Math.min(0.95, Math.max(0, Math.max(bEdge, pEdge)) * 45.0));

  const x = [
    Math.max(0, Math.min(1, 0.5 + bEdge * 12.0)),
    Math.max(0, Math.min(1, 0.5 + pEdge * 12.0)),
    input.shoeRichnessHigh,
    input.shoeRichness456,
    input.streakBanker,
    input.streakPlayer,
    Math.max(0, Math.min(1, 0.5 + tieEdge * 2.5)),
    Math.max(0, Math.min(1, 0.5 + d7Edge * 5.0)),
    input.sessionDrawdownPct,
    kelly,
  ];

  const { recommendedAction, actionProbs, metrics, banachResidual } = runSpectralDeqKanForward(x, weights);

  const bankerHouseEdgePct = Number((-bEdge * 100).toFixed(2));
  const playerHouseEdgePct = Number((-pEdge * 100).toFixed(2));
  const tieHouseEdgePct = Number((-tieEdge * 100).toFixed(2));

  const thoughtLeaderRule =
    recommendedAction === "SKIP_NO_BET"
      ? "HJB Viscosity Stop-Loss Barrier"
      : "Scarne-Thorp-Shackleford House-Edge Minimization";

  const coachingExplanation =
    recommendedAction === "SKIP_NO_BET"
      ? `Session drawdown (${(input.sessionDrawdownPct * 100).toFixed(0)}%) triggered HJB stop-loss discipline. Do not chase losses with Martingale progressions.`
      : `Banker (${bankerHouseEdgePct}% HE) beats Player (${playerHouseEdgePct}% HE) and crushes Tie (${tieHouseEdgePct}% HE). Play minimum flat Banker bets and ignore Bead/Big Road streaks.`;

  return {
    recommendedAction,
    actionProbs,
    netEvScore: Number(metrics[0].toFixed(4)),
    kellyFraction: Number(metrics[1].toFixed(4)),
    hjbSafety: Number(metrics[2].toFixed(4)),
    banachResidual: Number(banachResidual.toFixed(7)),
    bankerHouseEdgePct,
    playerHouseEdgePct,
    tieHouseEdgePct,
    thoughtLeaderRule,
    coachingExplanation,
  };
}
