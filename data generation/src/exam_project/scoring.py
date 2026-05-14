"""
scoring.py — Agent personality scoring and selection.

Computes probability distributions for personality type assignment
based on population priors, narrative role, genre, agent affinity,
and ensemble diversity.
"""

import math
import random
from typing import Optional
from .personality_engine import get_agent_scoring, get_personalities


class PersonalitySelector:
    """Selects personality types for agents based on weighted distributions."""

    def __init__(self, seed: Optional[int] = None):
        self.scoring_data = get_agent_scoring()
        self.personalities = get_personalities()
        self.rng = random.Random(seed)
        self.assigned_types: dict = {}  # agent_id -> type_code

    def compute_distribution(
        self,
        role: str = "protagonist",
        genre: str = "literary_drama",
        agent_affinities: Optional[dict] = None,
        agent_trait_biases: Optional[dict] = None,
    ) -> dict:
        """
        Compute a probability distribution over all 16 types for an agent.

        Args:
            role: Narrative role (protagonist, antagonist, mentor, etc.)
            genre: Story genre (thriller, romance, sci_fi, etc.)
            agent_affinities: Dict of type_code -> affinity_score (0-1) for this agent
            agent_trait_biases: Dict with keys extraversion, intuition, thinking, judging (-1 to 1)

        Returns:
            Dict of type_code -> probability (sums to 1.0)
        """
        all_types = list(self.personalities["types"].keys())
        base_raw = self.scoring_data["population_base_distribution"]
        base = {t: base_raw.get(t, 1.0 / 16) for t in all_types}

        # Step 1: Start with population base
        scores = {t: base[t] for t in all_types}

        # Step 2: Multiply by narrative utility weights
        role_weights = self.scoring_data["narrative_utility_weights"]["roles"].get(role, {})
        for t in all_types:
            scores[t] *= role_weights.get(t, 1.0)

        # Step 3: Multiply by genre affinity weights
        genre_weights = self.scoring_data["genre_affinity_weights"]["genres"].get(genre, {})
        for t in all_types:
            scores[t] *= genre_weights.get(t, 1.0)

        # Step 4: Apply agent-specific affinities
        if agent_affinities:
            for t in all_types:
                affinity = agent_affinities.get(t, 0.5)
                # Scale so 0 = 0.1x, 0.5 = 1.0x, 1.0 = 2.0x
                multiplier = 0.1 + affinity * 1.9
                scores[t] *= multiplier

        # Step 4b: Apply trait biases (shift probability toward matching types)
        if agent_trait_biases:
            type_data = self.personalities["types"]
            for t in all_types:
                td = type_data.get(t, {})
                axes = td.get("axes_values", {})
                bias_bonus = 0.0
                for bias_key, axis_key in [
                    ("extraversion", "E_I"),
                    ("intuition", "S_N"),
                    ("thinking", "T_F"),
                    ("judging", "J_P"),
                ]:
                    bias_val = agent_trait_biases.get(bias_key, 0.0)
                    axis_val = axes.get(axis_key, 0.0)
                    # Reward alignment: if both are positive or both negative
                    alignment = bias_val * axis_val
                    bias_bonus += alignment * 0.3
                scores[t] *= max(0.1, 1.0 + bias_bonus)

        # Step 5: Apply ensemble diversity penalty
        penalty = self.scoring_data["scoring_formula"]["ensemble_diversity_penalty"]
        penalty_mult = penalty["penalty_per_duplicate"]
        for assigned_type in self.assigned_types.values():
            if assigned_type in scores:
                scores[assigned_type] *= penalty_mult

        # Step 6: Normalize to probability distribution
        total = sum(scores.values())
        if total > 0:
            scores = {t: s / total for t, s in scores.items()}
        else:
            uniform = 1.0 / len(all_types)
            scores = {t: uniform for t in all_types}

        return {t: round(p, 6) for t, p in sorted(scores.items(), key=lambda x: -x[1])}

    def select_type(
        self,
        agent_id: str,
        role: str = "protagonist",
        genre: str = "literary_drama",
        agent_affinities: Optional[dict] = None,
        agent_trait_biases: Optional[dict] = None,
        mode: str = "stochastic",
        top_k: int = 5,
    ) -> tuple:
        """
        Select a personality type for an agent.

        Args:
            agent_id: Unique identifier for the agent
            role: Narrative role
            genre: Story genre
            agent_affinities: Optional type-specific affinities
            agent_trait_biases: Optional trait axis biases
            mode: 'deterministic', 'stochastic', or 'top_k'
            top_k: Number of top types to consider in top_k mode

        Returns:
            Tuple of (selected_type_code, probability_distribution)
        """
        dist = self.compute_distribution(role, genre, agent_affinities, agent_trait_biases)

        types = list(dist.keys())
        probs = list(dist.values())

        if mode == "deterministic":
            selected = types[0]  # Already sorted by probability desc
        elif mode == "stochastic":
            selected = self.rng.choices(types, weights=probs, k=1)[0]
        elif mode == "top_k":
            top_types = types[:top_k]
            top_probs = probs[:top_k]
            total = sum(top_probs)
            top_probs = [p / total for p in top_probs]
            selected = self.rng.choices(top_types, weights=top_probs, k=1)[0]
        else:
            raise ValueError(f"Unknown selection mode: {mode}")

        self.assigned_types[agent_id] = selected
        return selected, dist

    def select_ensemble(
        self,
        agents: list,
        genre: str = "literary_drama",
        mode: str = "top_k",
    ) -> dict:
        """
        Select personality types for an entire cast of agents.

        Args:
            agents: List of dicts with keys: agent_id, agent_name, role,
                    and optionally affinities, trait_biases
            genre: Story genre
            mode: Selection mode

        Returns:
            Dict of agent_id -> {type_code, type_name, probability, distribution}
        """
        self.assigned_types = {}  # Reset for fresh ensemble
        results = {}

        for agent in agents:
            selected, dist = self.select_type(
                agent_id=agent["agent_id"],
                role=agent.get("role", "support_character"),
                genre=genre,
                agent_affinities=agent.get("affinities"),
                agent_trait_biases=agent.get("trait_biases"),
                mode=mode,
            )

            type_data = self.personalities["types"].get(selected, {})

            results[agent["agent_id"]] = {
                "agent_name": agent.get("agent_name", agent["agent_id"]),
                "type_code": selected,
                "type_name": type_data.get("name", ""),
                "temperament": type_data.get("temperament", ""),
                "selection_probability": dist.get(selected, 0),
                "distribution_top5": dict(list(dist.items())[:5]),
            }

        return results

    def get_distribution_stats(self, dist: dict) -> dict:
        """
        Compute statistics about a probability distribution.
        Useful for understanding how decisive the selection is.
        """
        sorted_items = sorted(dist.items(), key=lambda x: -x[1])
        probs = [p for _, p in sorted_items]

        top1 = probs[0] if probs else 0
        top3_sum = sum(probs[:3])
        entropy = -sum(p * math.log2(p) for p in probs if p > 0)
        max_entropy = math.log2(len(probs)) if probs else 0

        return {
            "top_type": sorted_items[0][0] if sorted_items else None,
            "top_probability": round(top1, 4),
            "top3_cumulative": round(top3_sum, 4),
            "entropy": round(entropy, 4),
            "max_entropy": round(max_entropy, 4),
            "normalized_entropy": round(entropy / max_entropy if max_entropy > 0 else 0, 4),
            "decisiveness": round(1 - (entropy / max_entropy if max_entropy > 0 else 0), 4),
        }
