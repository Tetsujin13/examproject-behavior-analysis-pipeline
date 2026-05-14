# Personality Framework for Agent-Driven Storytelling

A complete pipeline for assigning, tracking, and dynamically modulating MBTI-based personality types for AI agents in narrative contexts.

## Architecture

```
personality-framework/
├── data/
│   ├── personalities.json      # All 16 MBTI types — full profiles
│   ├── contextual_factors.json # Environmental, social, internal, narrative factors
│   ├── deviation_framework.json# Rules for personality deviation
│   └── agent_scoring.json      # Probability distributions for type selection
├── engine/
│   ├── __init__.py
│   ├── personality_engine.py   # Core engine — layers, context eval, deviation calc
│   ├── scoring.py              # Type selection via weighted distributions
│   └── pipeline.py             # Main orchestration pipeline
├── output/                     # Generated instructions & state files
├── demo.py                     # Full working demonstration
└── README.md
```

## The 5-Layer Personality System

Each agent's behavior is computed from a stack of five layers:

| Layer | Name | Mutability | Description |
|-------|------|-----------|-------------|
| 0 | **Core Type** | Immutable | The MBTI base personality — cognitive functions, traits, values |
| 1 | **Adaptive Mask** | Situation-bound | Social/environmental persona adjustments (mirroring, masking) |
| 2 | **Emotional State** | Emotion-bound | Temporary shifts from strong emotions |
| 3 | **Narrative Arc** | Story-bound | Character growth and story-driven evolution |
| 4 | **Deviation** | Trigger-bound | Active deviations from core (grip, dissonance, pressure) |

The **effective profile** is computed by composing all layers, with deviation magnitude determining how much the core personality is suppressed.

## Pipeline Flow

```
1. CAST INITIALIZATION
   Agent definitions → Weighted distribution → Type assignment
                       (role × genre × affinity × population prior)

2. PRE-STORY CONTEXT
   Set baseline contextual factors → Evaluate → Establish baseline profile

3. STORY CHECKPOINTS (repeated)
   New context snapshot → Evaluate pressures → Calculate deviations
   → Apply recovery → Compose effective profile → Generate custom instructions

4. REAL-TIME UPDATES
   Custom instructions updated at each checkpoint, injected into agent system prompt
```

## Personality Data (16 Types)

Each type profile in `personalities.json` contains:

- **Cognitive function stack** (dominant → inferior) with descriptions
- **Core traits** (primary, secondary, shadow)
- **Values** — what the type cares about most
- **Communication style** — tone, conflict approach, what they listen for
- **Decision-making** — style, speed, risk tolerance, weighted factors
- **Stress behavior** — triggers, grip response, coping mechanisms
- **Growth indicators** — healthy vs unhealthy patterns
- **Deviation susceptibility** — per-type scores for each deviation category
- **Narrative voice** — inner monologue style, emotional expression, humor

## Contextual Factors

Evaluated at each checkpoint across four domains:

### Environmental
- Physical setting (8 options: familiar_safe → hostile)
- Temporal pressure (5 levels: none → critical)
- Resource scarcity (5 levels: abundant → desperate)

### Social
- Group dynamics (8 types: alone → audience/spotlight)
- Power differential (5 levels: dominant → powerless)
- Relationship stakes (8 levels: none → adversary)
- Social norms strength (5 levels: absent → rigid)

### Internal
- Stress level (continuous 0.0–1.0 with grip risk thresholds)
- Emotional state (15 options including compound states)
- Physical state (8 options: healthy_rested → adrenaline_surge)
- Cognitive load (4 levels with self-awareness reduction)

### Narrative
- Story arc position (6 positions: exposition → resolution)
- Character growth stage (6 stages: pre_awareness → mastery)
- Stakes (8 levels: trivial → others_survival)

## Deviation Framework

Three categories of personality deviation, based on psychological research:

### 1. Social Pressure & Adaptation (SPA)
- **Fear of rejection** — hiding true self for social acceptance
- **People-pleasing** — overriding own needs for others
- **Environmental mirroring** — adopting environmental behaviors
- **Persona adoption** — conscious social mask

### 2. Psychological & Internal Drivers (PID)
- **Defense mechanism (grip)** — falling into inferior cognitive function under stress
- **Cognitive dissonance resolution** — rationalizing value-contradicting behavior
- **Self-awareness failure** — stress-induced shadow trait emergence
- **Emotional regulation failure** — emotion-driven non-characteristic behavior

### 3. Situational & Goal-Oriented (SGO)
- **Situationist override** — environment dominates personality
- **Short-term gain** — acting against nature for a goal
- **Habit override** — learned non-characteristic automatic responses

### Deviation Magnitude Scale
| Range | Interpretation |
|-------|---------------|
| 0.0–0.1 | Negligible — personality fully intact |
| 0.1–0.3 | Mild — slightly adapted, only close observers notice |
| 0.3–0.5 | Moderate — noticeably "off" to people who know them |
| 0.5–0.7 | Significant — acting substantially different |
| 0.7–0.9 | Severe — full grip/inferior function, barely recognizable |
| 0.9–1.0 | Complete break — personality effectively inverted (extremely rare) |

## Scoring & Selection

Type assignment uses a multi-factor probability distribution:

```
P(type) = normalize(
    population_prior[type]
    × role_weight[type]
    × genre_weight[type]
    × agent_affinity[type]
    × trait_bias_alignment[type]
    × diversity_penalty[type]
)
```

Three selection modes:
- **deterministic** — always picks highest probability
- **stochastic** — samples from full distribution
- **top_k** — samples from top K candidates (recommended)

## Usage

```python
from engine import PersonalityPipeline

# Initialize
pipeline = PersonalityPipeline(seed=42)

# Define cast
agents = [
    {"agent_id": "hero", "agent_name": "Elena", "role": "protagonist",
     "trait_biases": {"extraversion": -0.3, "intuition": 0.5}},
    {"agent_id": "villain", "agent_name": "Marcus", "role": "antagonist"},
]
cast = pipeline.initialize_cast(agents, genre="thriller")

# Set pre-story context
pipeline.set_context("hero", checkpoint_id="pre_story",
    stress_level=0.15, emotional_state="neutral",
    story_arc_position="exposition", stakes="trivial")

# Get initial instructions
instructions = pipeline.get_instructions("hero")

# Story checkpoint — things get intense
pipeline.update_checkpoint("hero", checkpoint_id="crisis",
    physical_setting="hostile", stress_level=0.85,
    emotional_state="fearful", story_arc_position="crisis",
    stakes="survival", cognitive_load="overwhelmed")

# Get updated instructions (personality may have shifted)
updated_instructions = pipeline.get_instructions("hero")

# Diagnostic report
report = pipeline.diagnose("hero")

# Save state
pipeline.save_state()
pipeline.save_all_instructions()
```

## Key Design Decisions

1. **Susceptibility is per-type**: An INTJ (rigidity: 0.75) resists social pressure differently than an ESFJ (rigidity: 0.60)
2. **Recovery is not instant**: Deviations leave residue (minimum 0.05) — experiences change people
3. **Compound deviations conflict**: Opposing deviation directions increase stress, creating realistic internal conflict
4. **Grip states are the most dramatic**: The MBTI "grip" (inferior function takeover) produces the most character-altering behavior
5. **Custom instructions are living documents**: They update in real-time as context changes, ready for injection into any LLM system prompt
