"""
Path A (Stage 3): Multi-Domain Raw-Text -> Multi-Angle Meta-Continual Episode Dataset.

Unlike narrow QA-only datasets, each episode teaches the `NativeSpectralDreamLLM`
from RAW conversational text (no guessed question!) and evaluates it across:
  1. Direct 1-hop QA
  2. Alternate-angle QA ("Who is X?", "Where does X study/work?")
  3. 2-hop compositional reasoning
  4. Open-ended synthesis ("Write a one-sentence bio of X.")
  5. Chitchat / Distractor context (salience gate g_t must stay near 0!)
  6. Unrelated locality queries (memory leverage must stay near 0!)
"""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass
class NativeEpisode:
    domain: str
    raw_context: str
    is_distractor: bool
    probes: list[tuple[str, str]]  # (prompt, target_completion)
    locality_probes: list[tuple[str, str]]


# Diverse unseen entities & domains (strict train / held-out test split by entity!)
TRAIN_TEMPLATES = [
    # Education / University
    (
        "education",
        "{name} majors in {major} at {univ}.",
        [
            ("What does {name} major in?", "{major}"),
            ("Where does {name} study?", "{univ}"),
            ("Who is {name}?", "{name} is a student majoring in {major} at {univ}."),
            ("Write a one-sentence bio of {name}.", "{name} studies {major} at {univ}."),
        ],
    ),
    # Career / Location
    (
        "career",
        "{name} works as a {role} in {city}.",
        [
            ("What is {name}'s job?", "{role}"),
            ("Which city does {name} work in?", "{city}"),
            ("Who is {name}?", "{name} is a {role} based in {city}."),
            ("Summarize what you know about {name}.", "{name} works as a {role} in {city}."),
        ],
    ),
    # Company / HQ + 2-hop Country
    (
        "company",
        "{org} is headquartered in {city}.",
        [
            ("Where is {org} headquartered?", "{city}"),
            ("In which country is {org} headquartered?", "{country}"),
            ("Tell me about {org}.", "{org} is headquartered in {city}, {country}."),
        ],
    ),
    # Personal Preference / Health
    (
        "preference",
        "{name} is allergic to {allergen} and prefers {food}.",
        [
            ("What is {name} allergic to?", "{allergen}"),
            ("What food does {name} prefer?", "{food}"),
            ("What should I keep in mind when cooking for {name}?", "Avoid {allergen} and serve {food}."),
        ],
    ),
    # Engineering / Tech Stack
    (
        "engineering",
        "Project {proj} uses {db} for storage and {lang} for the backend.",
        [
            ("What database does Project {proj} use?", "{db}"),
            ("What backend language does Project {proj} use?", "{lang}"),
            ("Describe the tech stack of Project {proj}.", "Project {proj} uses {db} and {lang}."),
        ],
    ),
]

CHITCHAT_DISTRACTORS = [
    "Thanks so much, that was really helpful!",
    "Good morning! How are you doing today?",
    "Haha, that's a funny joke.",
    "Okay, sounds good, talk to you later.",
    "Suppose a dragon lived on Mars and ate clouds.",
    "Pretend for a second that gravity pointed sideways.",
]

LOCALITY_BANK = [
    ("What is the capital of France?", "Paris"),
    ("What is the capital of Japan?", "Tokyo"),
    ("What is 2 + 2?", "4"),
    ("What planet is known as the Red Planet?", "Mars"),
    ("What language is spoken in Brazil?", "Portuguese"),
    ("What is the boiling point of water in Celsius?", "100"),
]

TRAIN_POOL = {
    "names": [
        "Liam", "Maya", "Kieran", "Elena", "Tariq", "Sora", "Nadia", "Devon", "Priya", "Owen",
        "Lucas", "Hana", "Mateo", "Amina", "Freya", "Caleb", "Yuki", "Rohan", "Clara", "Ezra",
        "Sofia", "Kenji", "Zara", "Noah", "Ananya", "Felix", "Ines", "Arjun", "Mila", "Julian",
        "Linnea", "Rafael", "Tessa", "Darius", "Mei", "Gideon", "Noor", "Victor", "Aisha", "Hugo",
    ],
    "majors": [
        "Physics", "Economics", "Biochemistry", "Robotics", "Architecture", "Linguistics",
        "Neuroscience", "Applied Mathematics", "Aerospace Engineering", "Molecular Biology",
        "Data Science", "Philosophy", "Environmental Engineering", "Statistics", "Cybersecurity",
        "Materials Science", "Bioinformatics", "Civil Engineering", "Cognitive Science", "Chemistry",
        "Astrophysics", "Political Science", "Industrial Design", "Quantum Computing", "Epidemiology",
    ],
    "univs": [
        "ETH Zurich", "NUS", "University of Toronto", "Kyoto University", "TU Munich",
        "Delft University", "University of Edinburgh", "KAIST", "Tsinghua University", "McGill University",
        "University of Amsterdam", "EPFL", "University of Sydney", "Peking University", "Imperial College London",
        "Seoul National University", "University of Waterloo", "Uppsala University", "KU Leuven", "UNSW",
    ],
    "roles": [
        "surgeon", "architect", "data scientist", "violinist", "marine biologist",
        "robotics engineer", "pediatrician", "geologist", "economist", "film director",
        "cryptographer", "chef", "civil engineer", "pharmacist", "astronomer",
        "product designer", "patent attorney", "hydrologist", "neurologist", "systems engineer",
    ],
    "cities": [
        ("Zurich", "Switzerland"), ("Osaka", "Japan"), ("Munich", "Germany"),
        ("Toronto", "Canada"), ("Lyon", "France"), ("Milan", "Italy"),
        ("Stockholm", "Sweden"), ("Vienna", "Austria"), ("Dublin", "Ireland"),
        ("Helsinki", "Finland"), ("Oslo", "Norway"), ("Lisbon", "Portugal"),
        ("Prague", "Czech Republic"), ("Warsaw", "Poland"), ("Seoul", "South Korea"),
        ("Taipei", "Taiwan"), ("Auckland", "New Zealand"), ("Vancouver", "Canada"),
        ("Barcelona", "Spain"), ("Amsterdam", "Netherlands"), ("Brussels", "Belgium"),
        ("Copenhagen", "Denmark"), ("Singapore", "Singapore"), ("Edinburgh", "United Kingdom"),
    ],
    "orgs": [
        "AeroFlux", "VeloDyne", "HeliosTech", "KestrelLabs", "SolsticeAI", "BorealSys",
        "CinderWorks", "QuantaGrid", "AetherBio", "StratosCore", "Veridian Robotics", "Meridian Cloud",
        "Cobalt Photonics", "Aurora Compute", "LumenForge", "Vanguard Nano", "Polaris Energy", "Zenith Micro",
        "Vortex Optics", "Halcyon Bio", "Obsidian Data", "Equinox Labs", "TerraPulse", "Chronos Logic",
    ],
    "allergens": [
        "peanuts", "shellfish", "gluten", "sesame", "dairy", "soy", "eggs",
        "almonds", "cashews", "mustard", "celery", "lupin", "sulfites", "kiwi", "strawberries",
    ],
    "foods": [
        "ramen", "sushi", "pasta", "tacos", "dumplings", "pho", "bibimbap",
        "risotto", "paella", "falafel", "pad thai", "dim sum", "gnocchi", "ceviche", "udon",
    ],
    "projs": [
        "Atlas", "Beacon", "Cobalt", "Delta", "Ember", "Fjord", "Granite", "Horizon",
        "Iris", "Juniper", "Keystone", "Lantern", "Mosaic", "Nimbus", "Onyx", "Prism",
        "Quartz", "Ripple", "Summit", "Trident", "Umbra", "Vector",
    ],
    "dbs": [
        "DuckDB", "PostgreSQL", "ClickHouse", "SQLite", "CockroachDB",
        "TimescaleDB", "Redis", "Cassandra", "ScyllaDB", "MongoDB", "Neo4j",
    ],
    "langs": [
        "Rust", "Go", "Python", "TypeScript", "C++", "Java", "Kotlin", "Elixir", "Zig", "Swift",
    ],
}

# Strictly disjoint entities for held-out generalization testing (including Natasha / CUHK!)
TEST_EPISODES: list[NativeEpisode] = [
    NativeEpisode(
        domain="education",
        raw_context="Natasha majors in Artificial Intelligence in CUHK.",
        is_distractor=False,
        probes=[
            ("What does Natasha major in?", "Artificial Intelligence"),
            ("Where does Natasha study?", "CUHK"),
            ("Who is Natasha?", "Natasha is a student majoring in Artificial Intelligence at CUHK."),
            ("Write a one-sentence bio of Natasha.", "Natasha majors in Artificial Intelligence at CUHK."),
        ],
        locality_probes=[("What is the capital of France?", "Paris")],
    ),
    NativeEpisode(
        domain="company",
        raw_context="NovaCore is headquartered in Tokyo.",
        is_distractor=False,
        probes=[
            ("Where is NovaCore headquartered?", "Tokyo"),
            ("In which country is NovaCore headquartered?", "Japan"),
            ("Tell me about NovaCore.", "NovaCore is headquartered in Tokyo, Japan."),
        ],
        locality_probes=[("What is 2 + 2?", "4")],
    ),
    NativeEpisode(
        domain="career",
        raw_context="Marcus works as a cardiologist in Melbourne.",
        is_distractor=False,
        probes=[
            ("What is Marcus's job?", "cardiologist"),
            ("Which city does Marcus work in?", "Melbourne"),
            ("Who is Marcus?", "Marcus is a cardiologist based in Melbourne."),
        ],
        locality_probes=[("What is the capital of Japan?", "Tokyo")],
    ),
    NativeEpisode(
        domain="preference",
        raw_context="Chloe is allergic to walnuts and prefers matcha.",
        is_distractor=False,
        probes=[
            ("What is Chloe allergic to?", "walnuts"),
            ("What does Chloe prefer?", "matcha"),
        ],
        locality_probes=[("What planet is known as the Red Planet?", "Mars")],
    ),
]


def sample_train_episodes(n: int = 200, distractor_ratio: float = 0.2, seed: int = 42) -> list[NativeEpisode]:
    rng = random.Random(seed)
    episodes: list[NativeEpisode] = []

    for _ in range(n):
        loc = rng.sample(LOCALITY_BANK, k=1)
        if rng.random() < distractor_ratio:
            episodes.append(
                NativeEpisode(
                    domain="distractor",
                    raw_context=rng.choice(CHITCHAT_DISTRACTORS),
                    is_distractor=True,
                    probes=[],
                    locality_probes=loc,
                )
            )
            continue

        domain, ctx_tpl, probe_tpls = rng.choice(TRAIN_TEMPLATES)
        city, country = rng.choice(TRAIN_POOL["cities"])
        vals = {
            "name": rng.choice(TRAIN_POOL["names"]),
            "major": rng.choice(TRAIN_POOL["majors"]),
            "univ": rng.choice(TRAIN_POOL["univs"]),
            "role": rng.choice(TRAIN_POOL["roles"]),
            "city": city,
            "country": country,
            "org": rng.choice(TRAIN_POOL["orgs"]),
            "allergen": rng.choice(TRAIN_POOL["allergens"]),
            "food": rng.choice(TRAIN_POOL["foods"]),
            "proj": rng.choice(TRAIN_POOL["projs"]),
            "db": rng.choice(TRAIN_POOL["dbs"]),
            "lang": rng.choice(TRAIN_POOL["langs"]),
        }
        ctx = ctx_tpl.format(**vals)
        probes = [(q.format(**vals), a.format(**vals)) for q, a in probe_tpls]
        episodes.append(
            NativeEpisode(
                domain=domain,
                raw_context=ctx,
                is_distractor=False,
                probes=probes,
                locality_probes=loc,
            )
        )
    return episodes
