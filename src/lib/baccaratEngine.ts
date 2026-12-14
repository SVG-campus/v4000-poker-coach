import { Card, Suit } from "./pokerEngine";

export type BaccaratSide = "BANKER" | "PLAYER" | "TIE";

export interface BaccaratHandResult {
  playerCards: Card[];
  bankerCards: Card[];
  playerTotal: number;
  bankerTotal: number;
  winner: BaccaratSide;
  isNatural: boolean;
  isDragon7: boolean; // EZ Baccarat: Banker wins with 3-card 7
  remainingShoe: Card[];
  delta456: number;
  deltaHigh: number;
}

export function createBaccaratShoe(numDecks: number = 8): Card[] {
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

export function baccaratPoint(c: Card): number {
  if (c.rank === 14) return 1;
  if (c.rank >= 10) return 0;
  return c.rank;
}

export function handModulo10(cards: Card[]): number {
  return cards.reduce((s, c) => s + baccaratPoint(c), 0) % 10;
}

/**
 * Official Punto Banco third-card drawing rules.
 */
export function dealBaccaratRound(shoe: Card[]): BaccaratHandResult {
  const activeShoe = shoe.length < 12 ? createBaccaratShoe(8) : [...shoe];
  const pCards: Card[] = [activeShoe[0], activeShoe[2]];
  const bCards: Card[] = [activeShoe[1], activeShoe[3]];
  let idx = 4;

  let pTot = handModulo10(pCards);
  let bTot = handModulo10(bCards);
  const isNatural = pTot >= 8 || bTot >= 8;

  if (!isNatural) {
    let pThirdVal: number | null = null;
    if (pTot <= 5) {
      const p3 = activeShoe[idx++];
      pCards.push(p3);
      pThirdVal = baccaratPoint(p3);
      pTot = handModulo10(pCards);
    }

    if (pThirdVal === null) {
      // Player stood (6 or 7): Banker draws on 0-5
      if (bTot <= 5) {
        bCards.push(activeShoe[idx++]);
        bTot = handModulo10(bCards);
      }
    } else {
      // Official Banker 3rd-card tableau
      const shouldDraw =
        bTot <= 2 ||
        (bTot === 3 && pThirdVal !== 8) ||
        (bTot === 4 && pThirdVal >= 2 && pThirdVal <= 7) ||
        (bTot === 5 && pThirdVal >= 4 && pThirdVal <= 7) ||
        (bTot === 6 && (pThirdVal === 6 || pThirdVal === 7));
      if (shouldDraw) {
        bCards.push(activeShoe[idx++]);
        bTot = handModulo10(bCards);
      }
    }
  }

  const dealt = [...pCards, ...bCards];
  let delta456 = 0;
  let deltaHigh = 0;
  for (const c of dealt) {
    if (c.rank >= 4 && c.rank <= 6) delta456 += 1;
    if (c.rank >= 10 || c.rank === 14) deltaHigh += 1;
  }

  let winner: BaccaratSide = "TIE";
  if (bTot > pTot) winner = "BANKER";
  else if (pTot > bTot) winner = "PLAYER";

  const isDragon7 = winner === "BANKER" && bCards.length === 3 && bTot === 7;

  return {
    playerCards: pCards,
    bankerCards: bCards,
    playerTotal: pTot,
    bankerTotal: bTot,
    winner,
    isNatural,
    isDragon7,
    remainingShoe: activeShoe.slice(idx),
    delta456,
    deltaHigh,
  };
}
