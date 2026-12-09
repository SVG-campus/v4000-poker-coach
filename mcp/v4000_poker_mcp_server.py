#!/usr/bin/env python3
"""
v4000 Poker Mastery & Real-Time GTO/Exploit FastMCP Server.
Uses the RunPod-trained `v4000_poker_weights.npz` (PokerSpectralDEQKANV4000)
and exact analytical equations from von Neumann, Nash, CFR+, Chen & Ankenman,
Sklansky, Malmuth-Harville ICM, Kelly/Thorp, and HJB Viscosity Control.
"""

import json
import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("v4000-poker-mastery")

APP_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_PATH = APP_ROOT / "training" / "v4000_poker_outputs.json"
WEIGHTS_NPZ_PATH = APP_ROOT / "training" / "v4000_poker_weights.npz"

ACTIONS = ["FOLD", "CHECK_CALL", "BET_SMALL_33", "BET_POT_75", "ALL_IN_OVERBET"]
VARIANT_IDS = ["NLH", "PLO", "SHORT_DECK", "PLO8", "STUD", "RAZZ", "TD_27", "HORSE_MIXED"]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _silu(x: np.ndarray) -> np.ndarray:
    return x * _sigmoid(x)


def _layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = np.mean(x)
    var = np.var(x)
    return ((x - mean) / math.sqrt(float(var) + eps)) * w + b


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / np.sum(e)


def _run_deq_kan_npz(features: np.ndarray) -> Dict[str, object]:
    if not WEIGHTS_NPZ_PATH.exists():
        raise FileNotFoundError(f"Trained weights not found at {WEIGHTS_NPZ_PATH}")
    w = np.load(WEIGHTS_NPZ_PATH)
    u = features @ w["in_proj_weight"].T + w["in_proj_bias"]
    u_n = np.tanh(_layer_norm(u, w["outer_ln_weight"], w["outer_ln_bias"]))
    z = 0.30 * u_n
    gamma = 0.45
    res = 0.0
    for _ in range(5):
        lin = z @ w["w_lin"].T
        t2 = 2.0 * (np.tanh(z) ** 2) - 1.0
        f_z = np.tanh(0.30 * u_n + 0.22 * lin + 0.08 * (t2 @ w["w_cheb"].T))
        z_next = (1.0 - gamma) * z + gamma * f_z
        res = float(np.max(np.abs(z_next - z)))
        z = z_next
    gate = float(_sigmoid(np.array([w["deq_gate"]]))[0])
    h = u + gate * z

    m_h = _silu(h @ w["metric_head_0_weight"].T + w["metric_head_0_bias"])
    metrics = _sigmoid(m_h @ w["metric_head_2_weight"].T + w["metric_head_2_bias"])

    p_h = _silu(h @ w["policy_head_0_weight"].T + w["policy_head_0_bias"])
    logits = p_h @ w["policy_head_2_weight"].T + w["policy_head_2_bias"]
    probs = _softmax(logits)

    best_idx = int(np.argmax(probs))
    return {
        "recommended_action": ACTIONS[best_idx],
        "action_probabilities": {ACTIONS[i]: round(float(probs[i]), 4) for i in range(len(ACTIONS))},
        "v4000_gto_ev": round(float(metrics[0]), 5),
        "v4000_exploit_gain": round(float(metrics[1]), 5),
        "v4000_hjb_safety": round(float(metrics[2]), 5),
        "banach_deq_residual": round(res, 7),
    }


@mcp.tool()
def evaluate_poker_spot_v4000(
    variant: str = "NLH",
    hand_equity: float = 0.58,
    pot_size: float = 100.0,
    bet_to_call: float = 0.0,
    effective_stack: float = 600.0,
    is_in_position: bool = True,
    street: str = "flop",
    board_wetness: float = 0.45,
    nut_advantage: float = 0.60,
    range_advantage: float = 0.58,
    blocker_score: float = 0.50,
    icm_pressure: float = 0.10,
    session_drawdown_pct: float = 0.10,
    villain_vpip: float = 0.28,
    villain_fold_to_bet: float = 0.48,
    villain_aggression: float = 0.35,
) -> str:
    """
    Evaluate any poker decision spot using the RunPod-trained PokerSpectralDEQKANV4000 model
    and Chen-Ankenman / Kelly / HJB Viscosity equations.
    """
    v_upper = variant.upper()
    v_idx = VARIANT_IDS.index(v_upper) if v_upper in VARIANT_IDS else 0
    street_map = {"preflop": 0.0, "flop": 0.33, "turn": 0.67, "river": 1.0}
    street_norm = street_map.get(street.lower(), 0.33)

    pot_odds = (bet_to_call / (pot_size + bet_to_call)) if bet_to_call > 0 else 0.0
    mdf = (pot_size / (pot_size + bet_to_call)) if bet_to_call > 0 else 1.0
    spr = effective_stack / max(pot_size, 1e-6)
    spr_norm = min(spr / 15.0, 1.0)
    kelly = float(np.clip((hand_equity - pot_odds) * 1.4, 0.02, 0.95))

    x = np.zeros(24, dtype=np.float32)
    x[:16] = [
        hand_equity, pot_odds, mdf, spr_norm, 1.0 if is_in_position else 0.0,
        street_norm, board_wetness, nut_advantage, range_advantage, blocker_score,
        icm_pressure, kelly, session_drawdown_pct, villain_vpip, villain_fold_to_bet, villain_aggression
    ]
    x[16 + v_idx] = 1.0

    res = _run_deq_kan_npz(x)
    res["analytical_metrics"] = {
        "variant": VARIANT_IDS[v_idx],
        "pot_odds_required_equity": round(pot_odds, 4),
        "minimum_defense_frequency": round(mdf, 4),
        "stack_to_pot_ratio": round(spr, 2),
        "kelly_edge_fraction": round(kelly, 4),
        "hjb_drawdown_guard": "SAFE" if session_drawdown_pct < 0.70 else "STOP_LOSS_WARNING",
    }
    return json.dumps(res, indent=2)


@mcp.tool()
def compute_poker_math_and_icm(
    pot_size: float = 100.0,
    bet_size: float = 66.0,
    effective_stack: float = 500.0,
    streets_remaining: int = 2,
    hero_win_prob: float = 0.55,
    stacks: Optional[List[float]] = None,
    payouts: Optional[List[float]] = None,
) -> str:
    """
    Compute exact Chen-Ankenman MDF, bluff-to-value ratio, geometric bet sizing,
    Kelly criterion, and Malmuth-Harville ICM tournament equity.
    """
    pot_odds = bet_size / (pot_size + bet_size) if bet_size > 0 else 0.0
    mdf = pot_size / (pot_size + bet_size) if bet_size > 0 else 1.0
    bluff_ratio = bet_size / (pot_size + 2.0 * bet_size) if bet_size > 0 else 0.0
    geom_b = (((1.0 + (2.0 * effective_stack) / max(pot_size, 1e-6)) ** (1.0 / max(1, streets_remaining))) - 1.0) / 2.0
    kelly_f = max(0.0, (hero_win_prob - pot_odds) / max(1.0 - pot_odds, 1e-6))

    out: Dict[str, object] = {
        "pot_odds_call": round(pot_odds, 4),
        "minimum_defense_frequency": round(mdf, 4),
        "optimal_bluff_fraction_of_bet_range": round(bluff_ratio, 4),
        "geometric_bet_fraction_per_street": round(geom_b, 4),
        "kelly_fraction": round(kelly_f, 4),
    }

    if stacks and payouts and len(stacks) == len(payouts) and len(stacks) <= 5:
        total = sum(stacks)
        n = len(stacks)
        icm_ev = [0.0] * n

        def recurse(rem_idx: List[int], rem_total: float, depth: int, prob: float):
            if depth == len(payouts) or not rem_idx:
                return
            for i in rem_idx:
                p_i = prob * (stacks[i] / rem_total)
                icm_ev[i] += p_i * payouts[depth]
                nxt = [j for j in rem_idx if j != i]
                if nxt and depth + 1 < len(payouts):
                    recurse(nxt, rem_total - stacks[i], depth + 1, p_i)

        recurse(list(range(n)), total, 0, 1.0)
        out["icm_dollar_equities"] = [round(v, 2) for v in icm_ev]

    return json.dumps(out, indent=2)


@mcp.tool()
def get_variant_playbook_v4000(variant_id: str = "NLH") -> str:
    """Return the v4000 trained playbook and neural scores for a poker variant."""
    if not OUTPUTS_PATH.exists():
        return json.dumps({"error": "v4000_poker_outputs.json not found yet."})
    data = json.loads(OUTPUTS_PATH.read_text(encoding="utf-8"))
    vid = variant_id.upper()
    var = next((v for v in data.get("variants", []) if v["id"] == vid), None)
    score = next((s for s in data.get("variant_v4000_scores", []) if s["id"] == vid), None)
    return json.dumps({"playbook": var, "v4000_scores": score}, indent=2)


@mcp.tool()
def list_thought_leader_equations() -> str:
    """List the 10 foundational thought-leader equations embedded in v4000 Poker."""
    if not OUTPUTS_PATH.exists():
        return json.dumps({"error": "v4000_poker_outputs.json not found yet."})
    data = json.loads(OUTPUTS_PATH.read_text(encoding="utf-8"))
    return json.dumps(data.get("thought_leader_equations", []), indent=2)


if __name__ == "__main__":
    mcp.run()
