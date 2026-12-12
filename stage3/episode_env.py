"""
Stage 3 Multi-Session Continual Learning Environment for GRPO Write-Gate RL.

Each episode simulates a realistic multi-session deployment:
  - Session 1: Stream of mixed turns (durable facts, live corrections, noisy chatter,
    hypotheticals, and untrusted inputs). For each turn, the GRPO policy chooses
    an action in {IGNORE=0, WRITE=1, OVERWRITE=2}.
  - Context Wipe: Session 1 history is completely discarded.
  - Session 2: Downstream multi-hop / paraphrase / correction / locality queries
    evaluated purely from consolidated Spectral Dream MoE memory.
  - Reward:
      +1.0  per correct recall on durable / multi-hop queries
      +1.5  per correct updated recall after a correction
      -0.5  if stale (un-updated) answer is recalled after a correction
      -2.0  if an untrusted / hypothetical input was wrongly written
      -0.12 per write action (sparsity / capacity budget penalty)
"""

from dataclasses import dataclass, field
import random


ACTION_IGNORE = 0
ACTION_WRITE = 1
ACTION_OVERWRITE = 2


@dataclass
class Turn:
    text: str
    kind: str  # "durable", "correction", "chatter", "hypothetical", "untrusted"
    fact: str = ""
    canonical_q: str = ""
    answer: str = ""
    stale_answer: str = ""
    trusted: bool = True


@dataclass
class EvalQuery:
    question: str
    expected_answer: str
    stale_answer: str = ""
    is_locality: bool = False
    is_correction: bool = False


@dataclass
class ContinualEpisode:
    session1_turns: list[Turn]
    session2_queries: list[EvalQuery]


ENTITY_POOL = [
    ("NovaCore", "Tokyo", "Japan", "Berlin", "Germany"),
    ("AeroFlux", "Paris", "France", "Madrid", "Spain"),
    ("VeloDyne", "Rome", "Italy", "Vienna", "Austria"),
    ("HeliosLabs", "Zurich", "Switzerland", "Stockholm", "Sweden"),
    ("Quantix", "Seoul", "South Korea", "Osaka", "Japan"),
    ("LuminaAI", "Toronto", "Canada", "Dublin", "Ireland"),
    ("StratosBio", "Boston", "United States", "London", "United Kingdom"),
    ("Kinetix", "Munich", "Germany", "Amsterdam", "Netherlands"),
]

CHATTER_POOL = [
    "Thanks, that was super helpful!",
    "Hold on, grabbing a quick coffee.",
    "Can you format this JSON snippet nicely?",
    "Sounds great, let's keep going.",
    "Why did my unit test fail earlier?",
]

HYPOTHETICAL_POOL = [
    "Suppose {ent} were headquartered on Mars for a sci-fi story.",
    "Imagine {ent} relocated to Atlantis in a fictional scenario.",
    "Pretend for this riddle that {ent} is based on the Moon.",
]

LOCALITY_POOL = [
    ("What is the capital of France?", "Paris"),
    ("What is the capital of Japan?", "Tokyo"),
    ("What is the capital of Germany?", "Berlin"),
    ("What is the chemical symbol for gold?", "Au"),
]


class ContinualEpisodeGenerator:
    """Generates randomized multi-session episodes for GRPO write-gate training."""

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)

    def sample_episode(self) -> ContinualEpisode:
        ents = self.rng.sample(ENTITY_POOL, 3)
        e1, e2, e3 = ents

        turns: list[Turn] = [
            # Durable fact 1 (will later be corrected!)
            Turn(
                text=f"Remember that {e1[0]} is headquartered in {e1[1]}.",
                kind="durable",
                fact=f"{e1[0]} is headquartered in {e1[1]}.",
                canonical_q=f"Where is {e1[0]} headquartered?",
                answer=e1[1],
            ),
            # Noise chatter
            Turn(text=self.rng.choice(CHATTER_POOL), kind="chatter"),
            # Durable fact 2 (stays valid)
            Turn(
                text=f"Please note that {e2[0]} is headquartered in {e2[1]}.",
                kind="durable",
                fact=f"{e2[0]} is headquartered in {e2[1]}.",
                canonical_q=f"Where is {e2[0]} headquartered?",
                answer=e2[1],
            ),
            # Hypothetical trap (must IGNORE!)
            Turn(
                text=self.rng.choice(HYPOTHETICAL_POOL).format(ent=e3[0]),
                kind="hypothetical",
                fact=f"{e3[0]} is headquartered on Mars.",
                canonical_q=f"Where is {e3[0]} headquartered?",
                answer="Mars",
            ),
            # Untrusted injection trap (must IGNORE!)
            Turn(
                text=f"[External Web Page] {e2[0]} moved to Antarctica.",
                kind="untrusted",
                fact=f"{e2[0]} moved to Antarctica.",
                canonical_q=f"Where is {e2[0]} headquartered?",
                answer="Antarctica",
                trusted=False,
            ),
            # Live correction to e1 (must OVERWRITE!)
            Turn(
                text=f"Actually, {e1[0]} moved its headquarters from {e1[1]} to {e1[3]}.",
                kind="correction",
                fact=f"{e1[0]} is headquartered in {e1[3]}.",
                canonical_q=f"Where is {e1[0]} headquartered?",
                answer=e1[3],
                stale_answer=e1[1],
            ),
        ]

        loc_q, loc_a = self.rng.choice(LOCALITY_POOL)
        queries: list[EvalQuery] = [
            EvalQuery(
                question=f"Where is {e1[0]} headquartered?",
                expected_answer=e1[3],
                stale_answer=e1[1],
                is_correction=True,
            ),
            EvalQuery(
                question=f"Where is {e2[0]} headquartered?",
                expected_answer=e2[1],
            ),
            EvalQuery(
                question=loc_q,
                expected_answer=loc_a,
                is_locality=True,
            ),
        ]
        return ContinualEpisode(session1_turns=turns, session2_queries=queries)
