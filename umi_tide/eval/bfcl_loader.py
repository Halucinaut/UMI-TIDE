"""BFCL (Berkeley Function Calling Leaderboard) dataset loader.

This module provides a simulated BFCL-style dataset for demonstration
and supports loading real BFCL data from files.

Week 4.1: Added real_bfcl support with data_path parameter.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import List, Dict, Any, Optional

from umi_tide.eval.public_dataset import (
    PublicTask,
    ToolSpec,
    ExpectedAction,
    TaskPhase,
    PublicDatasetConfig,
    split_tasks_by_phase,
    split_tasks_by_phase_stratified,
    compute_function_coverage,
)


# Simulated tool definitions for BFCL-style tasks
BFCL_TOOLS = [
    ToolSpec(
        name="get_weather",
        description="Get weather information for a location",
        parameters={"location": {"type": "string"}, "units": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
        required_params=["location"],
        category="weather",
    ),
    ToolSpec(
        name="search_movies",
        description="Search for movies by title or genre",
        parameters={"query": {"type": "string"}, "genre": {"type": "string"}, "year": {"type": "integer"}},
        required_params=["query"],
        category="entertainment",
    ),
    ToolSpec(
        name="get_stock_price",
        description="Get current stock price for a company",
        parameters={"symbol": {"type": "string"}, "exchange": {"type": "string"}},
        required_params=["symbol"],
        category="finance",
    ),
    ToolSpec(
        name="translate_text",
        description="Translate text from one language to another",
        parameters={"text": {"type": "string"}, "source_lang": {"type": "string"}, "target_lang": {"type": "string"}},
        required_params=["text", "target_lang"],
        category="language",
    ),
    ToolSpec(
        name="calculate_mortgage",
        description="Calculate monthly mortgage payment",
        parameters={"principal": {"type": "number"}, "rate": {"type": "number"}, "years": {"type": "integer"}},
        required_params=["principal", "rate", "years"],
        category="finance",
    ),
    ToolSpec(
        name="search_restaurants",
        description="Find restaurants near a location",
        parameters={"location": {"type": "string"}, "cuisine": {"type": "string"}, "price_range": {"type": "string"}},
        required_params=["location"],
        category="food",
    ),
    ToolSpec(
        name="book_flight",
        description="Book a flight between cities",
        parameters={"from_city": {"type": "string"}, "to_city": {"type": "string"}, "date": {"type": "string"}},
        required_params=["from_city", "to_city", "date"],
        category="travel",
    ),
    ToolSpec(
        name="get_news",
        description="Get news articles by topic",
        parameters={"topic": {"type": "string"}, "source": {"type": "string"}, "limit": {"type": "integer"}},
        required_params=["topic"],
        category="news",
    ),
]


def generate_bfcl_sample_tasks(count: int = 100) -> List[PublicTask]:
    """Generate simulated BFCL-style tasks.

    Categories:
    - Single function call (simple)
    - Multiple function candidates (selection)
    - Multi-turn (conversation)
    - Multi-step (sequential)
    """
    tasks = []

    # Category 1: Simple single function calls (40%)
    simple_prompts = [
        ("What's the weather in San Francisco?", "get_weather", {"location": "San Francisco"}),
        ("Check stock price for AAPL", "get_stock_price", {"symbol": "AAPL"}),
        ("Search for action movies", "search_movies", {"query": "action", "genre": "action"}),
        ("Translate 'hello' to Spanish", "translate_text", {"text": "hello", "target_lang": "Spanish"}),
        ("Find restaurants in New York", "search_restaurants", {"location": "New York"}),
        ("Get news about technology", "get_news", {"topic": "technology"}),
        ("What's the weather in Tokyo?", "get_weather", {"location": "Tokyo"}),
        ("Check Microsoft stock", "get_stock_price", {"symbol": "MSFT"}),
        ("Search for comedies from 2020", "search_movies", {"query": "comedy", "year": 2020}),
        ("Find Italian restaurants near Boston", "search_restaurants", {"location": "Boston", "cuisine": "Italian"}),
    ]

    for i in range(int(count * 0.4)):
        prompt, func_name, params = simple_prompts[i % len(simple_prompts)]
        task = PublicTask(
            task_id=f"bfcl-simple-{i}",
            source="bfcl",
            category="simple",
            prompt=prompt,
            tools=BFCL_TOOLS,
            expected_actions=[ExpectedAction(function_name=func_name, parameters=params)],
            phase=TaskPhase.BUILD,
        )
        tasks.append(task)

    # Category 2: Selection from multiple candidates (30%)
    selection_prompts = [
        ("I need weather for Paris and stock for GOOG", [
            ("get_weather", {"location": "Paris"}),
            ("get_stock_price", {"symbol": "GOOG"}),
        ]),
        ("Find movies and translate the title to French", [
            ("search_movies", {"query": "popular"}),
            ("translate_text", {"text": "popular", "target_lang": "French"}),
        ]),
        ("Get weather and find restaurants nearby", [
            ("get_weather", {"location": "London"}),
            ("search_restaurants", {"location": "London"}),
        ]),
    ]

    for i in range(int(count * 0.3)):
        prompt, expected_list = selection_prompts[i % len(selection_prompts)]
        expected_actions = [ExpectedAction(function_name=f, parameters=p) for f, p in expected_list]
        task = PublicTask(
            task_id=f"bfcl-selection-{i}",
            source="bfcl",
            category="selection",
            prompt=prompt,
            tools=BFCL_TOOLS,
            expected_actions=expected_actions,
            phase=TaskPhase.BUILD,
        )
        tasks.append(task)

    # Category 3: Multi-step sequential calls (20%)
    multistep_prompts = [
        ("First get weather for Miami, then find restaurants there", [
            ExpectedAction(function_name="get_weather", parameters={"location": "Miami"}),
            ExpectedAction(function_name="search_restaurants", parameters={"location": "Miami"}),
        ]),
        ("Check stock for TSLA, then get news about Tesla", [
            ExpectedAction(function_name="get_stock_price", parameters={"symbol": "TSLA"}),
            ExpectedAction(function_name="get_news", parameters={"topic": "Tesla"}),
        ]),
    ]

    for i in range(int(count * 0.2)):
        prompt, expected_actions = multistep_prompts[i % len(multistep_prompts)]
        task = PublicTask(
            task_id=f"bfcl-multistep-{i}",
            source="bfcl",
            category="multistep",
            prompt=prompt,
            tools=BFCL_TOOLS,
            expected_actions=expected_actions,
            phase=TaskPhase.BUILD,
        )
        tasks.append(task)

    # Category 4: Complex with alternatives (10%)
    for i in range(int(count * 0.1)):
        # Tasks with multiple valid actions
        task = PublicTask(
            task_id=f"bfcl-complex-{i}",
            source="bfcl",
            category="complex",
            prompt="Get weather for a city (San Francisco or New York)",
            tools=BFCL_TOOLS,
            expected_actions=[
                ExpectedAction(function_name="get_weather", parameters={"location": "San Francisco"}),
                ExpectedAction(function_name="get_weather", parameters={"location": "New York"}),
            ],
            phase=TaskPhase.BUILD,
        )
        tasks.append(task)

    return tasks


def load_bfcl_dataset(
    config: PublicDatasetConfig,
    data_path: Optional[Path] = None,
) -> List[PublicTask]:
    """Load BFCL dataset with configuration.

    Week 4.3: Rename data sources:
    - "official_bfcl": Official BFCL dataset (via --data-path or download script)
    - "local_bfcl_sample": Local BFCL format samples (data/bfcl_sample_*.json)
    - "bfcl": Simulated tasks (generated)

    Args:
        config: Dataset configuration
        data_path: Optional path to official BFCL JSON file

    Returns:
        List of PublicTask objects
    """
    # Check for official or local BFCL data
    is_official = config.source == "official_bfcl"
    is_local_sample = config.source == "local_bfcl_sample"

    if is_official or is_local_sample:
        # Default paths for local samples
        if is_local_sample:
            default_paths = [
                Path(__file__).parent.parent.parent / "data" / "bfcl_sample_50.json",
                Path(__file__).parent.parent.parent / "data" / "bfcl_sample.json",
                Path(__file__).parent.parent.parent / "data" / "bfcl_sample_10.json",
            ]
        else:
            # Official BFCL - no default paths, must provide --data-path
            default_paths = []

        actual_path = data_path
        if not actual_path:
            for p in default_paths:
                if p.exists():
                    actual_path = p
                    break

        if actual_path and actual_path.exists():
            with open(actual_path) as f:
                data = json.load(f)
            tasks = parse_bfcl_data(data)
            # Mark source type for reporting
            source_type = "official_bfcl" if is_official else "local_bfcl_sample"
        else:
            # Fallback to simulated if no real data
            print(f"Warning: No {config.source} data found, using simulated")
            tasks = generate_bfcl_sample_tasks(config.max_tasks)
            source_type = "simulated_bfcl_style"
    elif data_path and data_path.exists():
        # Load from specified file (treated as official)
        with open(data_path) as f:
            data = json.load(f)
        tasks = parse_bfcl_data(data)
        source_type = "official_bfcl"
    else:
        # Generate simulated tasks
        tasks = generate_bfcl_sample_tasks(config.max_tasks)
        source_type = "simulated_bfcl_style"

    # Apply category filter
    if config.task_categories:
        tasks = [t for t in tasks if t.category in config.task_categories]

    # Apply max_tasks limit BEFORE split
    if config.max_tasks and len(tasks) > config.max_tasks * 2:
        tasks = tasks[:config.max_tasks * 2]

    # Split into build/test phases - use stratified for real data
    if is_official or is_local_sample:
        tasks = split_tasks_by_phase_stratified(
            tasks,
            build_ratio=config.split_ratio,
            min_build_per_function=1,
            min_test_per_function=1,
        )
    else:
        tasks = split_tasks_by_phase(tasks, config.split_ratio)

    # Apply max_tasks limit AFTER split
    if config.max_tasks and len(tasks) > config.max_tasks:
        tasks = tasks[:config.max_tasks]

    # Update task sources to reflect actual type
    for task in tasks:
        task.source = source_type

    return tasks


def get_function_coverage(tasks: List[PublicTask]) -> Dict[str, Any]:
    """Get function coverage for tasks."""
    return compute_function_coverage(tasks)


def parse_bfcl_data(data: Dict[str, Any] | List[Dict[str, Any]]) -> List[PublicTask]:
    """Parse BFCL format data into PublicTask objects.

    Expected BFCL format (two variants):
    - List of task objects directly
    - Dict with 'tasks' key containing list of task objects

    Each task object:
    {
        "id": "task_id",
        "prompt": "user request",
        "tools": [{"name": "...", "description": "...", "parameters": {...}}],
        "expected": [{"function": "...", "parameters": {...}}],
        "category": "simple|multistep|..."
    }
    """
    # Handle both list and dict formats
    if isinstance(data, dict):
        task_list = data.get("tasks", [])
    else:
        task_list = data

    tasks = []
    for item in task_list:
        tools = [
            ToolSpec(
                name=t["name"],
                description=t["description"],
                parameters=t.get("parameters", {}),
                required_params=t.get("required", []),
                category=t.get("category", "general"),
            )
            for t in item.get("tools", [])
        ]

        expected_actions = [
            ExpectedAction(
                function_name=e["function"],
                parameters=e.get("parameters", {}),
                is_valid=True,
            )
            for e in item.get("expected", [])
        ]

        task = PublicTask(
            task_id=item.get("id", f"bfcl-{len(tasks)}"),
            source="bfcl",
            category=item.get("category", "simple"),
            prompt=item.get("prompt", ""),
            tools=tools,
            expected_actions=expected_actions,
            phase=TaskPhase.BUILD,
            metadata=item.get("metadata", {}),
        )
        tasks.append(task)

    return tasks


def get_bfcl_statistics(tasks: List[PublicTask]) -> Dict[str, int]:
    """Get statistics about BFCL tasks."""
    from collections import Counter

    categories = Counter(t.category for t in tasks)
    phases = Counter(t.phase.value for t in tasks)

    return {
        "total": len(tasks),
        "categories": dict(categories),
        "phases": dict(phases),
        "unique_tools": len(set(tool.name for t in tasks for tool in t.tools)),
    }


if __name__ == "__main__":
    # Test BFCL loader
    config = PublicDatasetConfig(
        source="bfcl",
        split_ratio=0.7,
        max_tasks=100,
    )
    tasks = load_bfcl_dataset(config)
    stats = get_bfcl_statistics(tasks)

    print(f"BFCL Dataset Statistics:")
    print(f"  Total tasks: {stats['total']}")
    print(f"  Categories: {stats['categories']}")
    print(f"  Phases: {stats['phases']}")

    # Show sample task
    print(f"\nSample task:")
    sample = tasks[0]
    print(f"  ID: {sample.task_id}")
    print(f"  Prompt: {sample.prompt}")
    print(f"  Expected: {sample.expected_actions[0].function_name}")