"""10 Multi-turn test conversations for benchmarking."""
from dataclasses import dataclass
from typing import Callable


@dataclass
class Conversation:
    """A multi-turn conversation for testing."""
    id: int
    name: str
    turns: list[str]
    expected_memory_types: list[str]
    description: str


CONVERSATIONS = [
    Conversation(
        id=1,
        name="Shopping Cart",
        turns=[
            "Add 3 apples to my cart",
            "What did I just add?",
            "Remove one apple",
            "What's in my cart now?",
        ],
        expected_memory_types=["buffer", "buffer", "buffer", "buffer"],
        description="Tests short-term buffer memory for current shopping state",
    ),
    Conversation(
        id=2,
        name="Restaurant Reservation",
        turns=[
            "Book a table for 4 at 7pm tonight",
            "Confirm my reservation details",
            "Change the time to 8pm",
            "What time is my reservation?",
        ],
        expected_memory_types=["buffer", "buffer", "buffer", "buffer"],
        description="Tests buffer memory for reservation state",
    ),
    Conversation(
        id=3,
        name="Fact Recall",
        turns=[
            "Remember that my birthday is June 15th",
            "What is my birthday?",
            "Also remember I prefer Italian food",
            "What food do I like?",
        ],
        expected_memory_types=["buffer", "redis", "buffer", "redis"],
        description="Tests Redis for factual recall",
    ),
    Conversation(
        id=4,
        name="Learning Concept",
        turns=[
            "Explain what machine learning is",
            "What did I just learn about?",
            "Teach me about neural networks",
            "What were the topics I learned?",
        ],
        expected_memory_types=["buffer", "buffer", "buffer", "semantic"],
        description="Tests semantic memory for learned concepts",
    ),
    Conversation(
        id=5,
        name="Event History",
        turns=[
            "I visited Tokyo last year",
            "Where did I travel?",
            "I also visited Paris in 2024",
            "What cities have I visited?",
        ],
        expected_memory_types=["episodic", "episodic", "episodic", "episodic"],
        description="Tests episodic memory for event recall",
    ),
    Conversation(
        id=6,
        name="Mixed Memory",
        turns=[
            "My favorite movie is Inception",
            "I watched it in 2023",
            "What's my favorite movie?",
            "When did I watch it?",
        ],
        expected_memory_types=["buffer", "episodic", "redis", "redis"],
        description="Tests multiple memory types in combination",
    ),
    Conversation(
        id=7,
        name="Preference Learning",
        turns=[
            "I prefer dark mode interfaces",
            "What interface preference did I mention?",
            "I also like minimalist design",
            "Summarize my design preferences",
        ],
        expected_memory_types=["buffer", "redis", "semantic", "semantic"],
        description="Tests semantic and Redis for preferences",
    ),
    Conversation(
        id=8,
        name="Task Tracking",
        turns=[
            "I need to finish the report by Friday",
            "What's my pending task?",
            "The deadline is actually Thursday",
            "When is the report due?",
        ],
        expected_memory_types=["buffer", "buffer", "buffer", "buffer"],
        description="Tests buffer for current task context",
    ),
    Conversation(
        id=9,
        name="Complex Recall",
        turns=[
            "I worked at Google from 2020-2022",
            "Where did I work?",
            "Then I joined a startup",
            "What's my work history?",
        ],
        expected_memory_types=["buffer", "redis", "episodic", "semantic"],
        description="Tests recall across multiple memory systems",
    ),
    Conversation(
        id=10,
        name="Long Conversation",
        turns=[
            "Start a new project",
            "Call it Project Alpha",
            "Set deadline to next month",
            "What's the project name and deadline?",
            "Add team member Alice",
            "Who is on the team?",
            "Also add Bob",
            "List all team members",
        ],
        expected_memory_types=["buffer"] * 8,
        description="Tests buffer with extended conversation",
    ),
    Conversation(
        id=11,
        name="Conflict Update - Allergy",
        turns=[
            "I am allergic to cow's milk",
            "What am I allergic to?",
            "Actually I made a mistake, I am allergic to soybeans, not milk",
            "What is my allergy?",
            "Wait, I need to correct myself again - I am allergic to peanuts",
            "What is my current allergy?",
        ],
        expected_memory_types=["buffer", "redis", "buffer", "redis", "buffer", "redis"],
        description="Tests conflict resolution: newer facts should override older ones",
    ),
    Conversation(
        id=12,
        name="Token Budget Test",
        turns=[
            "Remember that I worked at Company A from 2018 to 2020 as a senior engineer",
            "I also worked at Company B from 2020 to 2022 as a tech lead",
            "Then at Company C from 2022 to 2024 as a director",
            "Also remember I have a pet dog named Max",
            "And I prefer working remotely",
            "What was my job title at Company B?",
            "What pet do I have?",
            "Where do I prefer to work?",
        ],
        expected_memory_types=["buffer", "buffer", "buffer", "buffer", "buffer", "redis", "redis", "redis"],
        description="Tests that profile facts are stored and retrieved correctly despite many conversation turns",
    ),
    Conversation(
        id=13,
        name="Episodic Recall After Multiple Turns",
        turns=[
            "I visited Kyoto last spring during cherry blossom season",
            "I also went to Tokyo for a tech conference in summer",
            "What cities have I visited in Japan?",
            "When did I visit Kyoto?",
            "What event happened in Tokyo?",
            "I also visited Osaka on a food tour last autumn",
            "Now what cities have I visited in Japan?",
        ],
        expected_memory_types=["episodic", "episodic", "episodic", "episodic", "episodic", "episodic", "episodic"],
        description="Tests episodic memory accumulation and recall after multiple related events",
    ),
]


def get_all_conversations() -> list[Conversation]:
    """Return all test conversations."""
    return CONVERSATIONS


def get_conversation_by_id(conv_id: int) -> Conversation | None:
    """Get a conversation by ID."""
    for conv in CONVERSATIONS:
        if conv.id == conv_id:
            return conv
    return None
