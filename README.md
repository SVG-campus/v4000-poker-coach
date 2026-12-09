# v4000 Poker Mastery & Live GTO/Exploitative Coach

Interactive poker training table, live **AxiomWeave v4000** (`PokerSpectralDEQKANV4000`) real-time coaching HUD, 8-variant master curriculum, and FastMCP server.

## Architecture
- **Neural Engine (`PokerSpectralDEQKANV4000`)**: Outer-normed strictly contractive Banach DEQ-KAN (`k_steps=5`, `gamma=0.45`, spectral-normed linear & Chebyshev $T_2$ layers, HJB viscosity safety head, and 5-action GTO/Exploit policy head) trained on RunPod **NVIDIA GeForce RTX 4090** with zero-idle pod termination.
- **Playable Variants**:
  - No-Limit Texas Hold'em (NLH)
  - Pot-Limit Omaha (PLO)
  - Short Deck 6+ Hold'em (36-card Triton rules: Flush > Full House, A-6-7-8-9 wheel)
  - Omaha Hi-Lo 8-or-Better (PLO8 split-pot High + Low-8)
- **Full 8-Variant Curriculum**: NLH, PLO, Short Deck 6+, PLO8, 7-Card Stud, Razz, 2-7 Triple Draw Lowball, and Mixed H.O.R.S.E. / 8-Game.
- **Thought-Leader Equations**: von Neumann Minimax, Nash/Banach Fixed Point, Zinkevich/Bowling/Brown/Sandholm CFR+, Chen & Ankenman MDF & Geometric Bet Sizing, Sklansky FTOP, Malmuth-Harville ICM, Kelly Criterion, HJB Viscosity Bankroll Wall, and $\epsilon$-Nash Best Response.

## Directories
- `src/` — Next.js 15 App Router web application (Live Poker Table + `v4000` Coaching HUD + Variant Playbooks + Equation Vault).
- `training/` — RunPod zero-idle launcher, GPU worker, `.pt`/`.npz` weights, JSON outputs, and RunPod telemetry receipt.
- `mcp/` — `v4000_poker_mcp_server.py` FastMCP server exposing `evaluate_poker_spot_v4000`, `compute_poker_math_and_icm`, `get_variant_playbook_v4000`, and `list_thought_leader_equations`.

## Local Development
```bash
npm install
npm run dev
```
