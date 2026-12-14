export type Suit = "s" | "h" | "d" | "c";
export type VariantId = "NLH" | "PLO" | "PLO5" | "SHORT_DECK" | "PLO8" | "BIG_O";
export type Street = "preflop" | "flop" | "turn" | "river" | "showdown";
export type VillainStyle = "GTO_CFR" | "LAG_MANIAC" | "NIT_PASSIVE";

export interface Card {
  rank: number; // 2..14 (14 = Ace)
  suit: Suit;
}

export interface EvaluatedHand {
  category: number; // 8=StraightFlush, 7=Quads, 6=FullHouse, 5=Flush, 4=Straight, 3=Trips, 2=TwoPair, 1=OnePair, 0=HighCard
  score: number;
  label: string;
}

const RANK_LABELS: Record<number, string> = {
  14: "A",
  13: "K",
  12: "Q",
  11: "J",
  10: "T",
  9: "9",
  8: "8",
  7: "7",
  6: "6",
  5: "5",
  4: "4",
  3: "3",
  2: "2",
};

export const SUIT_SYMBOLS: Record<Suit, string> = {
  s: "♠",
  h: "♥",
  d: "♦",
  c: "♣",
};

export function cardLabel(c: Card): string {
  return `${RANK_LABELS[c.rank] ?? c.rank}${SUIT_SYMBOLS[c.suit]}`;
}

export function createDeck(variant: VariantId): Card[] {
  const suits: Suit[] = ["s", "h", "d", "c"];
  const minRank = variant === "SHORT_DECK" ? 6 : 2;
  const deck: Card[] = [];
  for (let r = minRank; r <= 14; r++) {
    for (const s of suits) {
      deck.push({ rank: r, suit: s });
    }
  }
  return deck;
}

export function shuffleDeck(deck: Card[]): Card[] {
  const arr = [...deck];
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

const CATEGORY_NAMES = [
  "High Card",
  "One Pair",
  "Two Pair",
  "Three of a Kind",
  "Straight",
  "Flush",
  "Full House",
  "Four of a Kind",
  "Straight Flush",
];

function encodeScore(cat: number, tiebreakers: number[]): number {
  let s = cat * 15 ** 5;
  for (let i = 0; i < 5; i++) {
    s += (tiebreakers[i] ?? 0) * 15 ** (4 - i);
  }
  return s;
}

export function evaluateFiveCards(cards: Card[], shortDeck: boolean = false): EvaluatedHand {
  const ranks = cards.map((c) => c.rank).sort((a, b) => b - a);
  const suits = cards.map((c) => c.suit);
  const isFlush = suits.every((s) => s === suits[0]);

  const counts = new Map<number, number>();
  for (const r of ranks) counts.set(r, (counts.get(r) ?? 0) + 1);
  const groups = Array.from(counts.entries()).sort((a, b) => b[1] - a[1] || b[0] - a[0]);

  const uniqueRanks = Array.from(new Set(ranks)).sort((a, b) => b - a);
  let straightHigh = 0;
  if (uniqueRanks.length === 5) {
    if (uniqueRanks[0] - uniqueRanks[4] === 4) {
      straightHigh = uniqueRanks[0];
    } else if (!shortDeck && uniqueRanks[0] === 14 && uniqueRanks[1] === 5 && uniqueRanks[4] === 2) {
      straightHigh = 5; // A-2-3-4-5 wheel
    } else if (shortDeck && uniqueRanks[0] === 14 && uniqueRanks[1] === 9 && uniqueRanks[4] === 6) {
      straightHigh = 9; // A-6-7-8-9 Short Deck wheel
    }
  }
  const isStraight = straightHigh > 0;

  let cat = 0;
  let tb: number[] = ranks;

  if (isStraight && isFlush) {
    cat = 8;
    tb = [straightHigh];
  } else if (groups[0][1] === 4) {
    cat = 7;
    tb = [groups[0][0], groups[1][0]];
  } else if (groups[0][1] === 3 && groups[1][1] === 2) {
    // In Short Deck, Flush (rank 6) beats Full House (rank 5)
    cat = shortDeck ? 5 : 6;
    tb = [groups[0][0], groups[1][0]];
  } else if (isFlush) {
    cat = shortDeck ? 6 : 5;
    tb = ranks;
  } else if (isStraight) {
    cat = 4;
    tb = [straightHigh];
  } else if (groups[0][1] === 3) {
    cat = 3;
    tb = [groups[0][0], groups[1][0], groups[2][0]];
  } else if (groups[0][1] === 2 && groups[1][1] === 2) {
    cat = 2;
    tb = [groups[0][0], groups[1][0], groups[2][0]];
  } else if (groups[0][1] === 2) {
    cat = 1;
    tb = [groups[0][0], groups[1][0], groups[2][0], groups[3][0]];
  }

  const displayCat =
    shortDeck && cat === 6 ? "Flush (Beats FH)" : shortDeck && cat === 5 ? "Full House" : CATEGORY_NAMES[cat];

  return {
    category: cat,
    score: encodeScore(cat, tb),
    label: displayCat,
  };
}

function combinations<T>(arr: T[], k: number): T[][] {
  const res: T[][] = [];
  function bt(start: number, cur: T[]) {
    if (cur.length === k) {
      res.push([...cur]);
      return;
    }
    for (let i = start; i < arr.length; i++) {
      cur.push(arr[i]);
      bt(i + 1, cur);
      cur.pop();
    }
  }
  bt(0, []);
  return res;
}

export function evaluateBestHand(hole: Card[], board: Card[], variant: VariantId): EvaluatedHand {
  const shortDeck = variant === "SHORT_DECK";
  if (variant === "PLO" || variant === "PLO8" || variant === "PLO5" || variant === "BIG_O") {
    if (board.length < 3) {
      return { category: 0, score: 0, label: `Preflop ${variant}` };
    }
    const holePairs = combinations(hole, 2);
    const boardTrips = combinations(board, 3);
    let best: EvaluatedHand | null = null;
    for (const hp of holePairs) {
      for (const bt of boardTrips) {
        const ev = evaluateFiveCards([...hp, ...bt], false);
        if (!best || ev.score > best.score) best = ev;
      }
    }
    return best ?? { category: 0, score: 0, label: "High Card" };
  }

  const all = [...hole, ...board];
  if (all.length < 5) {
    const sorted = [...hole].sort((a, b) => b.rank - a.rank);
    const isPair = sorted.length >= 2 && sorted[0].rank === sorted[1].rank;
    return {
      category: isPair ? 1 : 0,
      score: isPair ? sorted[0].rank * 20 : sorted[0]?.rank ?? 0,
      label: isPair ? `Pair of ${RANK_LABELS[sorted[0].rank]}s` : `${RANK_LABELS[sorted[0]?.rank ?? 14]}-High`,
    };
  }
  const combos = combinations(all, 5);
  let best: EvaluatedHand | null = null;
  for (const c of combos) {
    const ev = evaluateFiveCards(c, shortDeck);
    if (!best || ev.score > best.score) best = ev;
  }
  return best!;
}

export function evaluateOmahaLow8(hole: Card[], board: Card[]): { score: number; label: string } | null {
  if (board.length < 3) return null;
  const lowVal = (r: number) => (r === 14 ? 1 : r);
  const holePairs = combinations(hole, 2);
  const boardTrips = combinations(board, 3);
  let bestScore = Infinity;
  let bestRanks: number[] | null = null;

  for (const hp of holePairs) {
    for (const bt of boardTrips) {
      const five = [...hp, ...bt].map((c) => lowVal(c.rank));
      const uniq = Array.from(new Set(five));
      if (uniq.length !== 5) continue;
      if (uniq.some((v) => v > 8)) continue;
      const sortedDesc = [...uniq].sort((a, b) => b - a);
      const score =
        sortedDesc[0] * 10000 +
        sortedDesc[1] * 1000 +
        sortedDesc[2] * 100 +
        sortedDesc[3] * 10 +
        sortedDesc[4];
      if (score < bestScore) {
        bestScore = score;
        bestRanks = sortedDesc;
      }
    }
  }
  if (!bestRanks) return null;
  return {
    score: bestScore,
    label: `${bestRanks.join("-")}-Low`,
  };
}

export function estimateHandEquity(
  hole: Card[],
  board: Card[],
  variant: VariantId,
  trials: number = 220
): number {
  const used = new Set([...hole, ...board].map((c) => `${c.rank}${c.suit}`));
  const remaining = createDeck(variant).filter((c) => !used.has(`${c.rank}${c.suit}`));
  const holeCount =
    variant === "PLO" || variant === "PLO8"
      ? 4
      : variant === "PLO5" || variant === "BIG_O"
      ? 5
      : 2;
  const neededBoard = 5 - board.length;

  let wins = 0;
  for (let t = 0; t < trials; t++) {
    // Partial Fisher-Yates for speed
    const pool = [...remaining];
    const drawCount = holeCount + neededBoard;
    for (let i = 0; i < drawCount; i++) {
      const j = i + Math.floor(Math.random() * (pool.length - i));
      [pool[i], pool[j]] = [pool[j], pool[i]];
    }
    const vHole = pool.slice(0, holeCount);
    const fullBoard = [...board, ...pool.slice(holeCount, drawCount)];
    const heroEval = evaluateBestHand(hole, fullBoard, variant);
    const vilEval = evaluateBestHand(vHole, fullBoard, variant);
    if (heroEval.score > vilEval.score) wins += 1.0;
    else if (heroEval.score === vilEval.score) wins += 0.5;
  }
  return wins / trials;
}

export function computeBoardWetness(board: Card[]): number {
  if (board.length < 3) return 0.35;
  const suitCounts = new Map<Suit, number>();
  for (const c of board) suitCounts.set(c.suit, (suitCounts.get(c.suit) ?? 0) + 1);
  const maxSuit = Math.max(...Array.from(suitCounts.values()));
  const flushDrawScore = maxSuit >= 3 ? 0.45 : maxSuit === 2 ? 0.2 : 0.0;

  const ranks = Array.from(new Set(board.map((c) => c.rank))).sort((a, b) => a - b);
  let conn = 0;
  for (let i = 1; i < ranks.length; i++) {
    if (ranks[i] - ranks[i - 1] <= 2) conn += 1;
  }
  const connScore = Math.min(conn * 0.2, 0.55);
  return Math.min(1.0, flushDrawScore + connScore);
}
