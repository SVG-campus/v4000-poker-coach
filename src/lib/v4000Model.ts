import type { VariantId, Street, VillainStyle } from "./pokerEngine";

export type ActionName = "FOLD" | "CHECK_CALL" | "BET_SMALL_33" | "BET_POT_75" | "ALL_IN_OVERBET";

export interface CompactWeights {
  in_dim: number;
  hidden_dim: number;
  k_steps: number;
  gamma: number;
  actions: ActionName[];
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

export interface PokerSpotInput {
  variant: VariantId | "STUD" | "RAZZ" | "TD_27" | "HORSE_MIXED";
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

const VARIANT_ORDER = ["NLH", "PLO", "SHORT_DECK", "PLO8", "STUD", "RAZZ", "TD_27", "HORSE_MIXED"];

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

  const x = new Array<number>(24).fill(0);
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
  x[16 + (vIdx >= 0 ? vIdx : 0)] = 1;

  // Forward pass: PokerSpectralDEQKANV4000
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
  // Enforce legal action sanity: if facing a bet, BET_SMALL_33 maps to min-raise/call
  const recommendedAction = weights.actions[bestIdx];
  const actionProbs = {} as Record<ActionName, number>;
  weights.actions.forEach((a, idx) => {
    actionProbs[a] = Number(probsArr[idx].toFixed(4));
  });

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
    banachResidual: Number(res.toFixed(7)),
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
