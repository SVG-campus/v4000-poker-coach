import { Card, Suit } from "./pokerEngine";

export interface BlackjackHandEval {
  total: number;
  isSoft: boolean;
  isBlackjack: boolean;
  isBust: boolean;
  isPair: boolean;
  pairRank: number; // 2..11 (11 = Ace), 0 if not pair
}

export function createBlackjackShoe(numDecks: number = 6): Card[] {
  const suits: Suit[] = ["s", "h", "d", "c"];
  const shoe: Card[] = [];
  for (let d = 0; d < numDecks; d++) {
    for (let r = 2; r <= 14; r++) {
      for (const s of suits) {
        shoe.push({ rank: r, suit: s });
      }
    }
  }
  for (let i = shoe.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [shoe[i], shoe[j]] = [shoe[j], shoe[i]];
  }
  return shoe;
}

export function cardBjValue(c: Card): number {
  if (c.rank === 14) return 11;
  if (c.rank >= 10) return 10;
  return c.rank;
}

export function hiLoDelta(c: Card): number {
  if (c.rank >= 2 && c.rank <= 6) return 1;
  if (c.rank >= 10 || c.rank === 14) return -1;
  return 0;
}

export function evaluateBjHand(cards: Card[]): BlackjackHandEval {
  let total = 0;
  let aces = 0;
  for (const c of cards) {
    if (c.rank === 14) {
      aces += 1;
      total += 11;
    } else if (c.rank >= 10) {
      total += 10;
    } else {
      total += c.rank;
    }
  }
  while (total > 21 && aces > 0) {
    total -= 10;
    aces -= 1;
  }
  const isSoft = aces > 0 && total <= 21;
  const isBlackjack = cards.length === 2 && total === 21;
  const isBust = total > 21;
  const isPair = cards.length === 2 && cardBjValue(cards[0]) === cardBjValue(cards[1]);
  const pairRank = isPair ? cardBjValue(cards[0]) : 0;
  return { total, isSoft, isBlackjack, isBust, isPair, pairRank };
}

export function computeTrueCount(runningCount: number, cardsRemaining: number): number {
  const decksRem = Math.max(0.5, cardsRemaining / 52);
  return runningCount / decksRem;
}

export function recommendedKellyUnits(trueCount: number, baseUnit: number = 10): { units: number; betAmount: number; playerEdgePct: number } {
  const edge = -0.005 + 0.005 * trueCount;
  let units = 1;
  if (trueCount >= 5) units = 12;
  else if (trueCount >= 4) units = 8;
  else if (trueCount >= 3) units = 6;
  else if (trueCount >= 2) units = 4;
  else if (trueCount >= 1) units = 2;
  return {
    units,
    betAmount: units * baseUnit,
    playerEdgePct: Number((edge * 100).toFixed(2)),
  };
}
