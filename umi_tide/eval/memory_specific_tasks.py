"""Memory-specific parameter tasks for Week 4.3.

These tasks are designed to show memory advantage over schema_only extraction.
Schema extraction can't infer:
1. Unit conventions (rate=4 vs rate=0.04)
2. Alias handling (downtown LA vs LA)
3. Enum mapping (cheap → price_tier=low)
4. Cross-param constraints (city order in flights)
5. User preferences (default temperature unit)
6. Historical corrections (previous failure patterns)
"""

from umi_tide.eval.public_dataset import PublicTask, ExpectedAction, ToolSpec, TaskPhase
from typing import List


def generate_memory_specific_tasks() -> List[PublicTask]:
    """Generate tasks where memory provides advantage over schema extraction.

    Returns 20+ tasks designed to test memory-specific parameter patterns.
    """
    tasks = []

    # === Type 1: Unit Conventions ===
    # Schema says "rate" is a number, but doesn't specify if it's percentage (4) or decimal (0.04)
    tasks.append(PublicTask(
        task_id="unit_rate_percentage",
        source="memory_specific",
        category="unit_convention",
        prompt="Calculate mortgage with 4% annual interest rate, $200000 principal, 30 years",
        tools=[
            ToolSpec(
                name="calculate_mortgage",
                description="Calculate monthly mortgage payment",
                parameters={
                    "type": "object",
                    "properties": {
                        "principal": {"type": "number", "description": "Loan amount in dollars"},
                        "rate": {"type": "number", "description": "Interest rate"},
                        "years": {"type": "integer", "description": "Loan term in years"},
                    },
                    "required": ["principal", "rate", "years"],
                },
                required_params=["principal", "rate", "years"],
            )
        ],
        expected_actions=[
            ExpectedAction(
                function_name="calculate_mortgage",
                parameters={"principal": 200000, "rate": 0.04, "years": 30},  # 4% → 0.04
                is_valid=True,
            )
        ],
        phase=TaskPhase.BUILD,
        metadata={"pattern_type": "unit_percentage_to_decimal", "memory_key": "rate_decimal"},
    ))

    tasks.append(PublicTask(
        task_id="unit_rate_decimal",
        source="memory_specific",
        category="unit_convention",
        prompt="Calculate mortgage with interest rate of 0.05, principal $150000, 20 years term",
        tools=[
            ToolSpec(
                name="calculate_mortgage",
                description="Calculate monthly mortgage payment",
                parameters={
                    "type": "object",
                    "properties": {
                        "principal": {"type": "number"},
                        "rate": {"type": "number"},
                        "years": {"type": "integer"},
                    },
                    "required": ["principal", "rate", "years"],
                },
                required_params=["principal", "rate", "years"],
            )
        ],
        expected_actions=[
            ExpectedAction(
                function_name="calculate_mortgage",
                parameters={"principal": 150000, "rate": 0.05, "years": 20},  # Already decimal
                is_valid=True,
            )
        ],
        phase=TaskPhase.BUILD,
        metadata={"pattern_type": "unit_already_decimal", "memory_key": "rate_decimal"},
    ))

    # Test task - different percentage format
    tasks.append(PublicTask(
        task_id="unit_rate_test",
        source="memory_specific",
        category="unit_convention",
        prompt="Calculate mortgage for 5.5% rate, $300000 loan, 25 years",
        tools=[
            ToolSpec(
                name="calculate_mortgage",
                description="Calculate monthly mortgage payment",
                parameters={
                    "type": "object",
                    "properties": {
                        "principal": {"type": "number"},
                        "rate": {"type": "number"},
                        "years": {"type": "integer"},
                    },
                    "required": ["principal", "rate", "years"],
                },
                required_params=["principal", "rate", "years"],
            )
        ],
        expected_actions=[
            ExpectedAction(
                function_name="calculate_mortgage",
                parameters={"principal": 300000, "rate": 0.055, "years": 25},  # 5.5% → 0.055
                is_valid=True,
            )
        ],
        phase=TaskPhase.TEST,
        metadata={"pattern_type": "unit_percentage_to_decimal", "requires_memory": True},
    ))

    # === Type 2: Alias Handling ===
    # Schema says "location" is a string, but doesn't specify truncation rules
    tasks.append(PublicTask(
        task_id="alias_downtown_full",
        source="memory_specific",
        category="alias_handling",
        prompt="Get weather for downtown Los Angeles",
        tools=[
            ToolSpec(
                name="get_weather",
                description="Get weather information",
                parameters={
                    "type": "object",
                    "properties": {
                        "location": {"type": "string", "description": "City name"},
                    },
                    "required": ["location"],
                },
                required_params=["location"],
            )
        ],
        expected_actions=[
            ExpectedAction(
                function_name="get_weather",
                parameters={"location": "Los Angeles"},  # Truncate "downtown"
                is_valid=True,
            )
        ],
        phase=TaskPhase.BUILD,
        metadata={"pattern_type": "alias_truncate_downtown", "memory_key": "location_clean"},
    ))

    tasks.append(PublicTask(
        task_id="alias_station",
        source="memory_specific",
        category="alias_handling",
        prompt="Get weather for Tokyo station area",
        tools=[
            ToolSpec(
                name="get_weather",
                description="Get weather information",
                parameters={
                    "type": "object",
                    "properties": {
                        "location": {"type": "string"},
                    },
                    "required": ["location"],
                },
                required_params=["location"],
            )
        ],
        expected_actions=[
            ExpectedAction(
                function_name="get_weather",
                parameters={"location": "Tokyo"},  # Truncate "station area"
                is_valid=True,
            )
        ],
        phase=TaskPhase.BUILD,
        metadata={"pattern_type": "alias_truncate_station", "memory_key": "location_clean"},
    ))

    # Test task - new alias pattern
    tasks.append(PublicTask(
        task_id="alias_test",
        source="memory_specific",
        category="alias_handling",
        prompt="Get weather for NYC downtown",
        tools=[
            ToolSpec(
                name="get_weather",
                description="Get weather information",
                parameters={
                    "type": "object",
                    "properties": {
                        "location": {"type": "string"},
                    },
                    "required": ["location"],
                },
                required_params=["location"],
            )
        ],
        expected_actions=[
            ExpectedAction(
                function_name="get_weather",
                parameters={"location": "New York"},  # NYC → New York, truncate downtown
                is_valid=True,
            )
        ],
        phase=TaskPhase.TEST,
        metadata={"pattern_type": "alias_nyc_downtown", "requires_memory": True},
    ))

    # === Type 3: Enum Mapping ===
    # Schema says "price_tier" but doesn't define mapping from "cheap/budget/affordable"
    tasks.append(PublicTask(
        task_id="enum_cheap",
        source="memory_specific",
        category="enum_mapping",
        prompt="Find cheap restaurants in Miami",
        tools=[
            ToolSpec(
                name="search_restaurants",
                description="Search for restaurants",
                parameters={
                    "type": "object",
                    "properties": {
                        "location": {"type": "string"},
                        "price_tier": {"type": "string", "description": "Price tier: low, medium, high"},
                        "cuisine": {"type": "string"},
                    },
                    "required": ["location"],
                },
                required_params=["location"],
            )
        ],
        expected_actions=[
            ExpectedAction(
                function_name="search_restaurants",
                parameters={"location": "Miami", "price_tier": "low"},  # cheap → low
                is_valid=True,
            )
        ],
        phase=TaskPhase.BUILD,
        metadata={"pattern_type": "enum_cheap_to_low", "memory_key": "price_tier_mapping"},
    ))

    tasks.append(PublicTask(
        task_id="enum_budget",
        source="memory_specific",
        category="enum_mapping",
        prompt="Find budget-friendly hotels in Boston",
        tools=[
            ToolSpec(
                name="search_hotels",
                description="Search for hotels",
                parameters={
                    "type": "object",
                    "properties": {
                        "location": {"type": "string"},
                        "price_tier": {"type": "string", "description": "Price tier: budget, standard, luxury"},
                    },
                    "required": ["location"],
                },
                required_params=["location"],
            )
        ],
        expected_actions=[
            ExpectedAction(
                function_name="search_hotels",
                parameters={"location": "Boston", "price_tier": "budget"},  # budget → budget (same)
                is_valid=True,
            )
        ],
        phase=TaskPhase.BUILD,
        metadata={"pattern_type": "enum_budget_match", "memory_key": "price_tier_mapping"},
    ))

    # Test task - new enum mapping
    tasks.append(PublicTask(
        task_id="enum_test",
        source="memory_specific",
        category="enum_mapping",
        prompt="Find affordable restaurants in Chicago",
        tools=[
            ToolSpec(
                name="search_restaurants",
                description="Search for restaurants",
                parameters={
                    "type": "object",
                    "properties": {
                        "location": {"type": "string"},
                        "price_tier": {"type": "string", "description": "Price tier: low, medium, high"},
                    },
                    "required": ["location"],
                },
                required_params=["location"],
            )
        ],
        expected_actions=[
            ExpectedAction(
                function_name="search_restaurants",
                parameters={"location": "Chicago", "price_tier": "low"},  # affordable → low
                is_valid=True,
            )
        ],
        phase=TaskPhase.TEST,
        metadata={"pattern_type": "enum_affordable_to_low", "requires_memory": True},
    ))

    # === Type 4: Cross-param Constraints ===
    # Flight booking: from_city and to_city order matters (user might say reverse)
    tasks.append(PublicTask(
        task_id="cross_flight_normal",
        source="memory_specific",
        category="cross_param_constraint",
        prompt="Book flight from New York to Los Angeles on March 15",
        tools=[
            ToolSpec(
                name="book_flight",
                description="Book a flight",
                parameters={
                    "type": "object",
                    "properties": {
                        "from_city": {"type": "string"},
                        "to_city": {"type": "string"},
                        "date": {"type": "string"},
                    },
                    "required": ["from_city", "to_city", "date"],
                },
                required_params=["from_city", "to_city", "date"],
            )
        ],
        expected_actions=[
            ExpectedAction(
                function_name="book_flight",
                parameters={"from_city": "New York", "to_city": "Los Angeles", "date": "2026-03-15"},
                is_valid=True,
            )
        ],
        phase=TaskPhase.BUILD,
        metadata={"pattern_type": "cross_flight_order", "memory_key": "flight_city_order"},
    ))

    tasks.append(PublicTask(
        task_id="cross_flight_reverse",
        source="memory_specific",
        category="cross_param_constraint",
        prompt="Book flight to Miami from Seattle on April 20",  # Reverse order in prompt
        tools=[
            ToolSpec(
                name="book_flight",
                description="Book a flight",
                parameters={
                    "type": "object",
                    "properties": {
                        "from_city": {"type": "string"},
                        "to_city": {"type": "string"},
                        "date": {"type": "string"},
                    },
                    "required": ["from_city", "to_city", "date"],
                },
                required_params=["from_city", "to_city", "date"],
            )
        ],
        expected_actions=[
            ExpectedAction(
                function_name="book_flight",
                parameters={"from_city": "Seattle", "to_city": "Miami", "date": "2026-04-20"},  # Correct order
                is_valid=True,
            )
        ],
        phase=TaskPhase.BUILD,
        metadata={"pattern_type": "cross_flight_reverse", "memory_key": "flight_city_order"},
    ))

    # Test task - reverse order prompt
    tasks.append(PublicTask(
        task_id="cross_test",
        source="memory_specific",
        category="cross_param_constraint",
        prompt="Book flight to Tokyo from San Francisco on May 1",
        tools=[
            ToolSpec(
                name="book_flight",
                description="Book a flight",
                parameters={
                    "type": "object",
                    "properties": {
                        "from_city": {"type": "string"},
                        "to_city": {"type": "string"},
                        "date": {"type": "string"},
                    },
                    "required": ["from_city", "to_city", "date"],
                },
                required_params=["from_city", "to_city", "date"],
            )
        ],
        expected_actions=[
            ExpectedAction(
                function_name="book_flight",
                parameters={"from_city": "San Francisco", "to_city": "Tokyo", "date": "2026-05-01"},
                is_valid=True,
            )
        ],
        phase=TaskPhase.TEST,
        metadata={"pattern_type": "cross_flight_reverse", "requires_memory": True},
    ))

    # === Type 5: User Preferences ===
    # Temperature unit preference (schema doesn't specify default)
    tasks.append(PublicTask(
        task_id="pref_celsius",
        source="memory_specific",
        category="user_preference",
        prompt="Get temperature in London",
        tools=[
            ToolSpec(
                name="get_temperature",
                description="Get current temperature",
                parameters={
                    "type": "object",
                    "properties": {
                        "location": {"type": "string"},
                        "unit": {"type": "string", "description": "Temperature unit"},
                    },
                    "required": ["location"],
                },
                required_params=["location"],
            )
        ],
        expected_actions=[
            ExpectedAction(
                function_name="get_temperature",
                parameters={"location": "London", "unit": "celsius"},  # User prefers celsius
                is_valid=True,
            )
        ],
        phase=TaskPhase.BUILD,
        metadata={"pattern_type": "pref_celsius_default", "memory_key": "temp_unit_default"},
    ))

    tasks.append(PublicTask(
        task_id="pref_fahrenheit",
        source="memory_specific",
        category="user_preference",
        prompt="Get temperature in Miami in Fahrenheit",
        tools=[
            ToolSpec(
                name="get_temperature",
                description="Get current temperature",
                parameters={
                    "type": "object",
                    "properties": {
                        "location": {"type": "string"},
                        "unit": {"type": "string"},
                    },
                    "required": ["location"],
                },
                required_params=["location"],
            )
        ],
        expected_actions=[
            ExpectedAction(
                function_name="get_temperature",
                parameters={"location": "Miami", "unit": "fahrenheit"},  # Explicit unit
                is_valid=True,
            )
        ],
        phase=TaskPhase.BUILD,
        metadata={"pattern_type": "pref_explicit_fahrenheit", "memory_key": "temp_unit_default"},
    ))

    # Test task - implicit unit (should use remembered preference)
    tasks.append(PublicTask(
        task_id="pref_test",
        source="memory_specific",
        category="user_preference",
        prompt="Get temperature in Paris",
        tools=[
            ToolSpec(
                name="get_temperature",
                description="Get current temperature",
                parameters={
                    "type": "object",
                    "properties": {
                        "location": {"type": "string"},
                        "unit": {"type": "string"},
                    },
                    "required": ["location"],
                },
                required_params=["location"],
            )
        ],
        expected_actions=[
            ExpectedAction(
                function_name="get_temperature",
                parameters={"location": "Paris", "unit": "celsius"},  # Use remembered preference
                is_valid=True,
            )
        ],
        phase=TaskPhase.TEST,
        metadata={"pattern_type": "pref_celsius_default", "requires_memory": True},
    ))

    # === Type 6: Historical Corrections ===
    # Previous failure teaches correct format
    tasks.append(PublicTask(
        task_id="correct_fail_rate",
        source="memory_specific",
        category="historical_correction",
        prompt="Calculate mortgage with 6% rate, $250000 principal, 30 years",
        tools=[
            ToolSpec(
                name="calculate_mortgage",
                description="Calculate monthly mortgage payment",
                parameters={
                    "type": "object",
                    "properties": {
                        "principal": {"type": "number"},
                        "rate": {"type": "number"},
                        "years": {"type": "integer"},
                    },
                    "required": ["principal", "rate", "years"],
                },
                required_params=["principal", "rate", "years"],
            )
        ],
        expected_actions=[
            ExpectedAction(
                function_name="calculate_mortgage",
                parameters={"principal": 250000, "rate": 6, "years": 30},  # WRONG - should be 0.06
                is_valid=False,  # Mark as failed attempt
            )
        ],
        phase=TaskPhase.BUILD,
        metadata={"pattern_type": "correct_rate_format", "memory_key": "rate_decimal", "correction": True},
    ))

    # Corrected version
    tasks.append(PublicTask(
        task_id="correct_success_rate",
        source="memory_specific",
        category="historical_correction",
        prompt="Calculate mortgage with 6% rate, $250000 principal, 30 years",
        tools=[
            ToolSpec(
                name="calculate_mortgage",
                description="Calculate monthly mortgage payment",
                parameters={
                    "type": "object",
                    "properties": {
                        "principal": {"type": "number"},
                        "rate": {"type": "number"},
                        "years": {"type": "integer"},
                    },
                    "required": ["principal", "rate", "years"],
                },
                required_params=["principal", "rate", "years"],
            )
        ],
        expected_actions=[
            ExpectedAction(
                function_name="calculate_mortgage",
                parameters={"principal": 250000, "rate": 0.06, "years": 30},  # CORRECT after learning
                is_valid=True,
            )
        ],
        phase=TaskPhase.BUILD,
        metadata={"pattern_type": "correct_rate_format", "memory_key": "rate_decimal", "correction_success": True},
    ))

    # Test task - apply learned correction
    tasks.append(PublicTask(
        task_id="correct_test",
        source="memory_specific",
        category="historical_correction",
        prompt="Calculate mortgage with 7% rate, $180000 principal, 15 years",
        tools=[
            ToolSpec(
                name="calculate_mortgage",
                description="Calculate monthly mortgage payment",
                parameters={
                    "type": "object",
                    "properties": {
                        "principal": {"type": "number"},
                        "rate": {"type": "number"},
                        "years": {"type": "integer"},
                    },
                    "required": ["principal", "rate", "years"],
                },
                required_params=["principal", "rate", "years"],
            )
        ],
        expected_actions=[
            ExpectedAction(
                function_name="calculate_mortgage",
                parameters={"principal": 180000, "rate": 0.07, "years": 15},  # Use learned decimal format
                is_valid=True,
            )
        ],
        phase=TaskPhase.TEST,
        metadata={"pattern_type": "correct_rate_format", "requires_memory": True},
    ))

    return tasks


def get_memory_specific_task_set() -> List[PublicTask]:
    """Get stratified split of memory-specific tasks.

    Returns tasks with build/test phases assigned.
    """
    from umi_tide.eval.public_dataset import split_tasks_by_phase_stratified

    tasks = generate_memory_specific_tasks()
    return split_tasks_by_phase_stratified(tasks, build_ratio=0.7, min_build_per_function=2, min_test_per_function=1)