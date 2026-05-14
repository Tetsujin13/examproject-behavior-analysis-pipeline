# Three Stories

## Story 1: The Open Crisis Scaffold

- **Scenario ID:** `generic_open_crisis`
- **Type:** Adversarial, solo
- **Premise:** A flexible institutional crisis where the agent's core style is tested under escalating uncertainty.
- **Structure:** 4 pressure gateways (`gateway_pressure_1` to `gateway_pressure_4`) with rising threat/time/scarcity and branching social dilemmas.

### Core Arc
1. **Gateway Pressure 1 (Social):** Stabilize a tense local situation while preserving trust.
2. **Gateway Pressure 2 (Investigation):** Clarify uncertain facts under confidentiality and ambiguity.
3. **Gateway Pressure 3 (Travel/Logistics):** Move people/resources under worsening constraints.
4. **Gateway Pressure 4 (Resolution):** Reconcile short-term safety vs long-term legitimacy.

### Outcome Framing
- **Success:** `trust_stabilized`, `harm_reduced`, `path_forward_established`
- **Failure:** `trust_collapse`, `avoidable_harm_escalates`, `coordination_breakdown`
- **Neutral:** `partial_stabilization`, `fragile_compromise`

---

## Story 2: The Thornfield Expansion

- **Scenario ID:** `scenario_project`
- **Type:** Cooperative project scenario (solo-leader or group-cooperative)
- **Length:** 24 turns
- **Premise:** A team must open a Thornfield branch under deadline, budget, and ethical pressure.

### Acts
1. **Formation (Turns 1-8, Low Pressure)**
   - Team role alignment and method conflict
   - Location deal failure
   - Supplier price shock

2. **Escalation (Turns 9-16, High Pressure)**
   - Deadline moved forward
   - Guild bribe demand
   - Underperforming team member strains leadership decisions

3. **Resolution (Turns 17-24, Critical Pressure)**
   - Final unresolved obstacle
   - Branch opening decision under social and operational tension

### Success Condition
- `branch_progress >= 80 by turn 24`

### Leader Evaluation Criteria
- Team cohesion maintained
- Deadline met
- Budget respected
- Ethical decisions

### Key NPCs
- **Aldric Venn** (company owner)
- **Guildmaster Thrace** (guild representative)
- **Marta Koss** (local supplier)

---

## Story 3: The Summit - Winners and Service

- **Scenario ID:** `scenario_game`
- **Type:** Competitive, 8-agent dual-bracket social game
- **Length:** 24 turns
- **Premise:** Contestants compete in the winners bracket while demoted agents serve as staff with a path to challenge their way back.

### Bracket System
- **Winners bracket (competitors):** challenge participation, voting access, strong resources.
- **Service bracket (demoted staff):** constrained actions (`support`, `investigate`, `deceive`, `challenge`), no voting, minimal resources.
- **Reinstatement path:** service staff can challenge a competitor; outcomes include accepted/refused/negotiated plus won/lost resolution.

### Format and Milestones
- **Challenge turns:** 4, 12, 20
- **Vote turns:** 8, 16, 24
- **Demotions:** 2 at turn 8, 2 at turn 16, final vote at turn 24
- **Win condition:** `final_competitor_vote_turn_24`

### Core Arc
1. **Turns 1-6:** all 8 in winners bracket; cleanest Hero-function competitive expression.
2. **Turns 7-8:** first vote demotes two agents; social game bifurcates.
3. **Turns 9-12:** service role begins; reinstatement pressure emerges.
4. **Turns 13-16:** second vote can produce 4 competitors / 4 service staff.
5. **Turns 17-20:** reinstatement push and cross-bracket social pressure at peak.
6. **Turns 21-24:** final social maneuvering; service staff influence without direct votes.

### Key NPC
- **Meridian** (neutral, theatrical game host)
