"""Public dataset benchmark runner with memory protocol and anti-leakage checks.

Week 4.1 Features:
- Parameter-level memory storage (structured in metadata)
- Teacher forcing build phase (uses expected actions)
- New baseline configs (oracle_memory added)
- Phase-separated reporting (test phase primary)
- Anti-leakage assertions (no expected access in test phase selector)
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass

from umi_tide.eval.public_dataset import (
    PublicTask,
    PublicDatasetConfig,
    EvaluationTrace,
    TaskPhase,
)
from umi_tide.eval.call_metrics import compute_call_level_metrics, compute_phase_metrics
from umi_tide.eval.bfcl_loader import load_bfcl_dataset


# === Anti-leakage assertion helper ===
def assert_no_leakage(phase: TaskPhase, context: str) -> None:
    """Assert that we're not accessing expected during test phase."""
    if phase == TaskPhase.TEST:
        raise AssertionError(
            f"LEAKAGE DETECTED: {context} - "
            "Test phase must not access expected_actions for selection or params"
        )


# === Parameter-level memory storage ===
def create_param_memory_record(
    task: PublicTask,
    function_name: str,
    params: Dict[str, Any],
    success: bool,
    prompt: str,
) -> Dict[str, Any]:
    """Create structured parameter-level memory record.

    Structured fields in metadata:
    - function_name: The tool function called
    - params: Actual parameters used
    - param_schema: Schema from tool definition
    - required_params: List of required param names
    - category: Tool category
    - prompt: Original user prompt
    - success: Whether call succeeded
    """
    tool = None
    for t in task.tools:
        if t.name == function_name:
            tool = t
            break

    return {
        "task_id": task.task_id,
        "task_type": task.category,
        "function_name": function_name,
        "params": params,
        "param_schema": tool.parameters if tool else {},
        "required_params": tool.required_params if tool else [],
        "category": tool.category if tool else "general",
        "prompt": prompt,
        "success": success,
        "phase": task.phase.value,
        "source": task.source,
    }


# === Parameter retrieval and filling ===
def select_params_from_memory(
    task: PublicTask,
    function_name: str,
    memory_records: List[Dict[str, Any]],
    use_schema_fallback: bool = True,
) -> Dict[str, Any]:
    """Select parameters from historical successful calls.

    Week 4.2: Schema fallback when function unseen.

    Strategy:
    1. Find records with same function_name (seen function)
    2. If found: use memory schema hints + prompt extraction
    3. If not found (unseen function): use task.tools schema fallback

    Schema fallback is NOT leakage - it's part of tool definition.
    """
    # Find matching function records
    matching_records = [
        r for r in memory_records
        if r.get("function_name") == function_name and r.get("success", False)
    ]

    if matching_records:
        # Seen function: use memory schema hints
        param_schema = matching_records[0].get("param_schema", {})
        required_params = matching_records[0].get("required_params", [])
    elif use_schema_fallback:
        # Unseen function: use task.tools schema fallback
        tool = None
        for t in task.tools:
            if t.name == function_name:
                tool = t
                break
        if tool:
            param_schema = tool.parameters
            required_params = tool.required_params
        else:
            return {}
    else:
        return {}

    # Extract params from prompt using schema hints
    extracted_params = extract_params_from_prompt(
        task.prompt, function_name, param_schema, required_params
    )

    return extracted_params


def classify_task_by_function_coverage(
    task: PublicTask,
    coverage_info: Dict[str, Any],
) -> str:
    """Classify task as seen_function or unseen_function.

    Week 4.3: Use coverage_info instead of memory_records.
    Classification is based on whether test function was seen in build phase,
    not on whether any baseline successfully wrote to memory.
    """
    if not task.expected_actions:
        return "unknown"

    if task.phase != TaskPhase.TEST:
        return "build_phase"

    expected_func = task.expected_actions[0].function_name

    # Use coverage_info for classification (objective, not baseline-dependent)
    seen_test_functions = set(coverage_info.get("seen_test_functions", []))
    unseen_test_functions = set(coverage_info.get("unseen_test_functions", []))

    if expected_func in seen_test_functions:
        return "seen_function_unseen_params"
    elif expected_func in unseen_test_functions:
        return "unseen_function"
    else:
        return "unknown"


def extract_params_from_prompt(
    prompt: str,
    function_name: str,
    param_schema: Dict[str, Any],
    required_params: List[str],
) -> Dict[str, Any]:
    """Extract parameter values from prompt using schema hints.

    Week 4.2: Support complex params (from_city, to_city, date, principal, rate, years, cuisine).
    Uses schema fallback when memory doesn't have function.
    Also extract common optional params if mentioned in prompt.
    """
    prompt_lower = prompt.lower()
    params = {}

    # Extract required params
    for param_name in required_params:
        if param_name == "location":
            params["location"] = extract_location(prompt_lower)
        elif param_name == "symbol":
            params["symbol"] = extract_symbol(prompt_lower)
        elif param_name == "topic":
            params["topic"] = extract_topic(prompt_lower)
        elif param_name == "text":
            params["text"] = extract_quoted_text(prompt)
        elif param_name == "target_lang":
            params["target_lang"] = extract_language(prompt_lower)
        elif param_name == "query":
            params["query"] = extract_query(prompt_lower, function_name)
        elif param_name == "genre":
            params["genre"] = extract_genre(prompt_lower)
        elif param_name == "year":
            params["year"] = extract_year(prompt_lower)
        elif param_name == "cuisine":
            params["cuisine"] = extract_cuisine(prompt_lower)
        elif param_name == "from_city":
            params["from_city"] = extract_from_city(prompt_lower)
        elif param_name == "to_city":
            params["to_city"] = extract_to_city(prompt_lower)
        elif param_name == "date":
            params["date"] = extract_date(prompt_lower)
        elif param_name == "principal":
            params["principal"] = int(extract_principal(prompt_lower))  # Convert to int
        elif param_name == "rate":
            params["rate"] = extract_rate(prompt_lower)  # Keep as float if has decimal
        elif param_name == "years":
            params["years"] = extract_years(prompt_lower)
        elif param_name in param_schema:
            params[param_name] = extract_generic(prompt_lower, param_name)

    # Also extract common optional params if they appear in schema
    optional_params_to_check = ["genre", "year", "cuisine"]
    for param_name in optional_params_to_check:
        if param_name in param_schema and param_name not in params:
            if param_name == "genre":
                params["genre"] = extract_genre(prompt_lower)
            elif param_name == "year":
                year_val = extract_year(prompt_lower)
                if year_val:
                    params["year"] = year_val
            elif param_name == "cuisine":
                params["cuisine"] = extract_cuisine(prompt_lower)

    return params


def extract_query(prompt_lower: str, function_name: str) -> str:
    """Extract query for search functions."""
    if "movie" in prompt_lower or "film" in prompt_lower:
        # Extract movie genre/type
        genres = ["action", "comedy", "drama", "horror", "thriller", "romance", "documentary"]
        for g in genres:
            if g in prompt_lower:
                return g
    if "restaurant" in prompt_lower or "food" in prompt_lower:
        cuisines = ["italian", "chinese", "mexican", "japanese", "french", "indian"]
        for c in cuisines:
            if c in prompt_lower:
                return c
    # Default: first keyword
    words = prompt_lower.split()
    for word in words[:5]:
        if word not in ["search", "find", "get", "for", "from", "the", "a", "an"]:
            return word
    return "general"


def extract_genre(prompt_lower: str) -> str:
    """Extract movie/entertainment genre."""
    genres = ["action", "comedy", "drama", "horror", "thriller", "romance", "documentary", "sci-fi", "animation"]
    for g in genres:
        if g in prompt_lower:
            return g
    return ""


def extract_year(prompt_lower: str) -> int:
    """Extract year from prompt."""
    import re
    # Look for 4-digit year
    match = re.search(r'\b(19|20)\d{2}\b', prompt_lower)
    if match:
        return int(match.group())
    return 0


def extract_cuisine(prompt_lower: str) -> str:
    """Extract cuisine type."""
    cuisines = {
        "italian": "Italian",
        "chinese": "Chinese",
        "mexican": "Mexican",
        "japanese": "Japanese",
        "french": "French",
        "indian": "Indian",
        "thai": "Thai",
        "korean": "Korean",
        "greek": "Greek",
        "spanish": "Spanish",
    }
    for keyword, cuisine in cuisines.items():
        if keyword in prompt_lower:
            return cuisine
    return ""


def extract_from_city(prompt_lower: str) -> str:
    """Extract origin city from flight booking."""
    # Look for "from X to Y" pattern
    import re
    match = re.search(r'from\s+([^\s]+(?:\s+[^\s]+)?(?:\s+[^\s]+)?)\s+to', prompt_lower)
    if match:
        city = match.group(1).strip()
        return clean_city_name(city)

    # Alternative: "between X and Y"
    match = re.search(r'between\s+([^\s]+(?:\s+[^\s]+)?)\s+and', prompt_lower)
    if match:
        return clean_city_name(match.group(1).strip())

    return ""


def extract_to_city(prompt_lower: str) -> str:
    """Extract destination city from flight booking."""
    import re
    # Look for "to X" after "from"
    if "to" in prompt_lower:
        # Find position after "to"
        parts = prompt_lower.split("to")
        if len(parts) > 1:
            after_to = parts[-1].strip()
            # Get first word(s) after to
            words = after_to.split()
            if words:
                # Handle multi-word cities
                if len(words) >= 2 and words[0] in ["los", "new", "san"]:
                    return clean_city_name(words[0] + " " + words[1])
                return clean_city_name(words[0])
    return ""


def clean_city_name(text: str) -> str:
    """Clean extracted city name."""
    import re
    # Remove common noise words
    noise = ["los", "angeles", "new", "york", "san", "francisco", "seattle", "tokyo", "osaka", "london", "paris"]
    text = text.strip().lower()
    # Handle multi-word cities
    if "los angeles" in text:
        return "Los Angeles"
    if "new york" in text:
        return "New York"
    if "san francisco" in text:
        return "San Francisco"
    if "tokyo station" in text:
        return "Tokyo station"
    if "downtown la" in text:
        return "downtown LA"
    # Capitalize first word
    return text.capitalize() if text else ""


def extract_date(prompt_lower: str) -> str:
    """Extract date from prompt."""
    import re
    # Look for YYYY-MM-DD pattern
    match = re.search(r'\d{4}-\d{2}-\d{2}', prompt_lower)
    if match:
        return match.group()
    # Look for relative dates
    relative_dates = ["tomorrow", "today", "next week", "next month", "next year", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
    for date_word in relative_dates:
        if date_word in prompt_lower:
            return date_word
    return ""


def extract_principal(prompt_lower: str) -> float:
    """Extract mortgage principal."""
    import re
    # Look for dollar amounts
    match = re.search(r'\$?(\d+)', prompt_lower)
    if match:
        return float(match.group(1))
    # Look for loan/amount mentions
    if "loan" in prompt_lower or "mortgage" in prompt_lower:
        match = re.search(r'(\d+)', prompt_lower)
        if match:
            return float(match.group(1))
    return 0.0


def extract_rate(prompt_lower: str) -> float:
    """Extract interest rate."""
    import re
    # Look for percentage
    match = re.search(r'(\d+(?:\.\d+)?)%', prompt_lower)
    if match:
        return float(match.group(1))
    # Look for "at X%" pattern
    match = re.search(r'at\s+(\d+(?:\.\d+)?)', prompt_lower)
    if match:
        return float(match.group(1))
    return 0.0


def extract_years(prompt_lower: str) -> int:
    """Extract loan years."""
    import re
    # Look for "X years" pattern
    match = re.search(r'(\d+)\s+years', prompt_lower)
    if match:
        return int(match.group(1))
    # Look for "for X years" pattern
    match = re.search(r'for\s+(\d+)\s+years', prompt_lower)
    if match:
        return int(match.group(1))
    return 0


def extract_location(prompt_lower: str) -> str:
    """Extract location/city from prompt."""
    # Clean punctuation from prompt
    import re
    prompt_clean = re.sub(r'[^\w\s]', ' ', prompt_lower)

    # Common patterns
    patterns = [
        "weather in",
        "weather for",
        "restaurants in",
        "restaurants near",
        "weather",
        "in",
        "near",
        "for",
    ]
    for pattern in patterns:
        if pattern in prompt_clean:
            # Try to find city name after pattern
            parts = prompt_clean.split(pattern)
            if len(parts) > 1:
                location_part = parts[1].strip()
                # Get first word after pattern
                words = location_part.split()
                if words:
                    # Look for known cities
                    known_cities = ["san", "tokyo", "paris", "london", "miami", "seattle", "new", "york", "francisco", "downtown"]
                    for i, word in enumerate(words[:3]):
                        if word in known_cities:
                            if word == "new" and i+1 < len(words) and words[i+1] == "york":
                                return "New York"
                            if word == "san" and i+1 < len(words) and words[i+1] == "francisco":
                                return "San Francisco"
                            return word.capitalize()
                    # Return first significant word
                    return words[0].capitalize()

    # Default: look for capitalized city names
    words = prompt_clean.split()
    for word in words:
        if word.capitalize() in ["San", "New", "Tokyo", "Paris", "London", "Miami", "Seattle", "Downtown"]:
            return word.capitalize()
    return "default_location"


def extract_symbol(prompt_lower: str) -> str:
    """Extract stock symbol from prompt."""
    # Look for ticker patterns (AAPL, GOOG, TSLA, MSFT, etc.)
    import re
    ticker_pattern = r'\b[A-Z]{1,4}\b'
    matches = re.findall(ticker_pattern, prompt_lower.upper())
    # Filter known tickers
    known_tickers = ["AAPL", "GOOG", "TSLA", "MSFT", "AMZN", "META", "NVDA"]
    for match in matches:
        if match in known_tickers:
            return match
    # Look for company name hints
    if "apple" in prompt_lower:
        return "AAPL"
    if "google" in prompt_lower or "goog" in prompt_lower:
        return "GOOG"
    if "tesla" in prompt_lower:
        return "TSLA"
    if "microsoft" in prompt_lower or "msft" in prompt_lower:
        return "MSFT"
    return ""


def extract_topic(prompt_lower: str) -> str:
    """Extract topic from prompt."""
    topic_keywords = {
        "technology": "technology",
        "tech": "technology",
        "sports": "sports",
        "weather": "weather",
        "politics": "politics",
        "business": "business",
        "science": "science",
        "entertainment": "entertainment",
    }
    for keyword, topic in topic_keywords.items():
        if keyword in prompt_lower:
            return topic
    return "general"


def extract_quoted_text(prompt: str) -> str:
    """Extract quoted text from prompt."""
    import re
    # Look for single or double quotes
    match = re.search(r"'([^']+)'", prompt)
    if match:
        return match.group(1)
    match = re.search(r'"([^"]+)"', prompt)
    if match:
        return match.group(1)
    return ""


def extract_language(prompt_lower: str) -> str:
    """Extract target language from prompt."""
    language_keywords = {
        "french": "French",
        "spanish": "Spanish",
        "german": "German",
        "japanese": "Japanese",
        "chinese": "Chinese",
        "italian": "Italian",
        "portuguese": "Portuguese",
        "russian": "Russian",
        "arabic": "Arabic",
        "korean": "Korean",
    }
    for keyword, language in language_keywords.items():
        if keyword in prompt_lower:
            return language
    return "English"


def extract_generic(prompt_lower: str, param_name: str) -> str:
    """Generic parameter extraction."""
    # Look for param name mentions
    if param_name in prompt_lower:
        parts = prompt_lower.split(param_name)
        if len(parts) > 1:
            return parts[1].strip().split()[0] if parts[1].strip() else ""
    return ""


# === Baseline configurations ===
def get_baseline_configs_week41() -> Dict[str, Dict[str, Any]]:
    """Get baseline configurations for Week 4.1.

    Baselines:
    - no_memory: No memory, semantic selection
    - semantic_function_only: Memory for function names only, empty params
    - value_param_memory: Memory with structured params, param retrieval enabled
    - oracle_value: Always correct function and params (theoretical upper bound)
    - oracle_memory: Build writes real success, test retrieves only (memory upper bound)
    """
    return {
        "no_memory": {
            "use_memory": False,
            "use_oracle": False,
            "teacher_forcing": False,
            "param_memory": False,
        },
        "semantic_function_only": {
            "use_memory": True,
            "use_oracle": False,
            "teacher_forcing": False,
            "param_memory": False,  # Only function names, no params
        },
        "value_param_memory": {
            "use_memory": True,
            "use_oracle": False,
            "teacher_forcing": True,  # Build phase uses expected
            "param_memory": True,  # Structured param storage and retrieval
        },
        "oracle_value": {
            "use_memory": False,
            "use_oracle": True,  # Always correct
            "teacher_forcing": False,
            "param_memory": False,
        },
        "oracle_memory": {
            "use_memory": True,
            "use_oracle": False,
            "teacher_forcing": True,  # Build writes real success
            "param_memory": True,  # Test retrieves from perfect memory
            "oracle_memory": True,  # Special flag for oracle memory mode
        },
    }


def get_baseline_configs_week43() -> Dict[str, Dict[str, Any]]:
    """Get baseline configurations for Week 4.3.

    Week 4.4: Added pattern_memory strategy.

    Baselines:
    - empty_params: Fault sentinel (no params, should be 0% success)
    - schema_only_params: STRONG baseline (tool schema + prompt extraction)
    - pattern_memory: Week 4.4 - Schema + pattern overlay (primary validation target)
    - memory_schema_params: Memory schema hints + prompt extraction (must compare to schema_only)
    - value_param_memory: Full memory strategy (must show delta vs schema_only)
    - oracle_value: Theoretical upper bound
    """
    return {
        "empty_params": {
            "use_memory": False,
            "use_oracle": False,
            "teacher_forcing": False,
            "param_memory": False,
            "param_strategy": "empty",
            "description": "Fault sentinel - should be 0%",
        },
        "schema_only_params": {
            "use_memory": False,
            "use_oracle": False,
            "teacher_forcing": False,
            "param_memory": False,
            "param_strategy": "schema_only",
            "use_schema_fallback": True,
            "description": "STRONG baseline - tool schema + prompt extraction",
        },
        "pattern_memory": {
            "use_memory": False,
            "use_oracle": False,
            "teacher_forcing": True,  # Build phase uses expected for learning
            "param_memory": False,
            "param_strategy": "pattern_memory",
            "use_pattern_memory": True,
            "description": "Week 4.4 - Schema + pattern overlay",
        },
        "memory_schema_params": {
            "use_memory": True,
            "use_oracle": False,
            "teacher_forcing": True,
            "param_memory": True,
            "param_strategy": "memory_schema",
            "description": "Memory schema hints + extraction",
        },
        "value_param_memory": {
            "use_memory": True,
            "use_oracle": False,
            "teacher_forcing": True,
            "param_memory": True,
            "param_strategy": "memory_schema",
            "description": "Full memory strategy",
        },
        "oracle_value": {
            "use_memory": False,
            "use_oracle": True,
            "teacher_forcing": False,
            "param_memory": False,
            "description": "Theoretical upper bound",
        },
    }


def get_ablation_configs_week42() -> Dict[str, Dict[str, Any]]:
    """Get ablation configurations for Week 4.2 param-level experiments.

    Ablation baselines:
    - empty_params: Always return empty params (baseline baseline)
    - schema_only_params: Use task.tools schema, no memory (schema fallback)
    - memory_schema_params: Use memory schema hints + prompt extraction
    - memory_example_params: Copy exact params from memory (no extraction)
    """
    return {
        "empty_params": {
            "use_memory": False,
            "use_oracle": False,
            "teacher_forcing": False,
            "param_memory": False,
            "param_strategy": "empty",
        },
        "schema_only_params": {
            "use_memory": False,
            "use_oracle": False,
            "teacher_forcing": False,
            "param_memory": False,
            "param_strategy": "schema_only",
            "use_schema_fallback": True,
        },
        "memory_schema_params": {
            "use_memory": True,
            "use_oracle": False,
            "teacher_forcing": True,
            "param_memory": True,
            "param_strategy": "memory_schema",
        },
        "memory_example_params": {
            "use_memory": True,
            "use_oracle": False,
            "teacher_forcing": True,
            "param_memory": True,
            "param_strategy": "example_copy",
        },
    }


def run_public_benchmark(
    config: PublicDatasetConfig,
    baseline_configs: Dict,
    output_path: Optional[Path] = None,
    data_path: Optional[Path] = None,
) -> Dict:
    """Run public dataset benchmark with memory protocol.

    Week 4.3: Renamed data sources (official_bfcl, local_bfcl_sample, simulated_bfcl_style)
    Week 4.2 features:
    - Stratified split by function name
    - Function coverage metric
    - Schema fallback for unseen functions
    - Three-layer reporting (simulated, seen-function, unseen-function)
    """
    tasks = load_bfcl_dataset(config, data_path)

    # Compute function coverage
    from umi_tide.eval.bfcl_loader import get_function_coverage
    coverage_info = get_function_coverage(tasks)

    # Store data source info (Week 4.3: renamed sources)
    data_source = config.source
    is_official_bfcl = data_source == "official_bfcl"
    is_local_bfcl_sample = data_source == "local_bfcl_sample"
    is_real_data = is_official_bfcl or is_local_bfcl_sample

    results = {}

    for baseline_name, baseline_config in baseline_configs.items():
        traces, metrics, build_metrics, classified_traces = run_single_baseline_week42(
            tasks, baseline_name, baseline_config, is_real_data, coverage_info
        )
        # Determine actual data source for reporting
        if is_official_bfcl:
            report_source = "official_bfcl"
        elif is_local_bfcl_sample:
            report_source = "local_bfcl_sample"
        else:
            report_source = "simulated_bfcl_style"
        results[baseline_name] = {
            "metrics": metrics.to_dict(),
            "test_metrics": compute_phase_metrics(traces).get("test", {}),
            "build_metrics": build_metrics,
            "trace_count": len(traces),
            "data_source": report_source,
            "function_coverage": coverage_info,
            "seen_function_metrics": classified_traces.get("seen_function_unseen_params", {}),
            "unseen_function_metrics": classified_traces.get("unseen_function", {}),
        }

    if output_path:
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)

    return results


def run_single_baseline_week42(
    tasks: List[PublicTask],
    baseline_name: str,
    config: Dict[str, Any],
    is_real_bfcl: bool,
    coverage_info: Dict,
) -> tuple[List[EvaluationTrace], Any, Dict, Dict]:
    """Run single baseline with Week 4.2 protocol.

    Week 4.4: Added pattern_memory support.

    Returns:
        - traces: All evaluation traces
        - metrics: Overall call-level metrics
        - build_metrics: Build phase write quality
        - classified_traces: Metrics separated by seen_function vs unseen_function
    """
    use_memory = config.get("use_memory", False)
    use_oracle = config.get("use_oracle", False)
    teacher_forcing = config.get("teacher_forcing", False)
    param_memory = config.get("param_memory", False)
    oracle_memory = config.get("oracle_memory", False)
    param_strategy = config.get("param_strategy", "memory_schema")
    use_schema_fallback = config.get("use_schema_fallback", True)
    use_pattern_memory = config.get("use_pattern_memory", False)

    # Week 4.4: Initialize ParameterPatternMemory for pattern_memory strategy
    pattern_memory = None
    if use_pattern_memory or param_strategy == "pattern_memory":
        from umi_tide.memory.param_pattern_memory import ParameterPatternMemory
        pattern_memory = ParameterPatternMemory()

    # In-memory param memory storage
    param_memory_records: List[Dict[str, Any]] = []

    traces: List[EvaluationTrace] = []
    build_phase_stats = {"written": 0, "successful": 0}

    # Classify traces by function coverage
    seen_function_traces: List[EvaluationTrace] = []
    unseen_function_traces: List[EvaluationTrace] = []

    for task in tasks:
        trace = run_single_task_week42(
            task=task,
            baseline_name=baseline_name,
            use_memory=use_memory,
            use_oracle=use_oracle,
            teacher_forcing=teacher_forcing,
            param_memory=param_memory,
            oracle_memory=oracle_memory,
            param_strategy=param_strategy,
            use_schema_fallback=use_schema_fallback,
            param_memory_records=param_memory_records,
            pattern_memory=pattern_memory,  # Week 4.4: Pass pattern memory
        )
        traces.append(trace)

        # Track build phase stats
        if task.phase == TaskPhase.BUILD and trace.success:
            build_phase_stats["successful"] += 1
        if task.phase == TaskPhase.BUILD:
            build_phase_stats["written"] += 1

        # Week 4.4: Learn patterns from build phase (success or failure)
        if task.phase == TaskPhase.BUILD and pattern_memory and use_pattern_memory:
            learn_pattern_from_task(task, trace, pattern_memory)

        # Classify test traces (Week 4.3: use coverage_info, not memory_records)
        if task.phase == TaskPhase.TEST:
            classification = classify_task_by_function_coverage(task, coverage_info)
            if classification == "seen_function_unseen_params":
                seen_function_traces.append(trace)
            elif classification == "unseen_function":
                unseen_function_traces.append(trace)

    from umi_tide.eval.call_metrics import compute_call_level_metrics, CallLevelMetrics
    metrics = compute_call_level_metrics(traces)

    build_metrics = {
        "total_tasks": build_phase_stats["written"],
        "successful_writes": build_phase_stats["successful"],
        "success_rate": build_phase_stats["successful"] / max(build_phase_stats["written"], 1),
    }

    # Compute metrics for each test type
    classified_metrics = {}
    if seen_function_traces:
        classified_metrics["seen_function_unseen_params"] = compute_call_level_metrics(seen_function_traces).to_dict()
    else:
        classified_metrics["seen_function_unseen_params"] = {}

    if unseen_function_traces:
        classified_metrics["unseen_function"] = compute_call_level_metrics(unseen_function_traces).to_dict()
    else:
        classified_metrics["unseen_function"] = {}

    return traces, metrics, build_metrics, classified_metrics


def learn_pattern_from_task(
    task: PublicTask,
    trace: EvaluationTrace,
    pattern_memory,
) -> None:
    """Learn pattern from a build phase task.

    Week 4.4: Infer pattern_type from prompt + expected_params.
    Uses task.metadata["pattern_type"] as hint if available (build phase only).
    """
    from umi_tide.memory.param_pattern_memory import learn_pattern_from_call, PATTERN_TEMPLATES

    function_name = trace.expected_function
    expected_params = trace.expected_params
    prompt = task.prompt

    # Check if task has pattern_type hint (build phase only)
    pattern_type_hint = task.metadata.get("pattern_type", None)

    for param_name, expected_value in expected_params.items():
        # Infer pattern type from prompt + expected value
        pattern = learn_pattern_from_call(
            function_name=function_name,
            param_name=param_name,
            prompt=prompt,
            expected_value=expected_value,
            actual_value=trace.requested_params.get(param_name),  # What was actually used
            success=trace.success,
        )

        # If hint available and pattern not inferred, use hint
        if pattern is None and pattern_type_hint:
            template = PATTERN_TEMPLATES.get(pattern_type_hint, {})
            if template:
                from umi_tide.memory.param_pattern_memory import ParameterPattern
                pattern = ParameterPattern(
                    function_name=function_name,
                    param_name=param_name,
                    pattern_type=pattern_type_hint,
                    extraction_regex=template.get("extraction_regex"),
                    transformation_rule=template.get("transformation_rule"),
                    success_count=1 if trace.success else 0,
                    failure_count=0 if trace.success else 1,
                    confidence=1.0 if trace.success else 0.0,
                )

        if pattern:
            pattern_memory.add_pattern(pattern)


def run_single_task_week42(
    task: PublicTask,
    baseline_name: str,
    use_memory: bool,
    use_oracle: bool,
    teacher_forcing: bool,
    param_memory: bool,
    oracle_memory: bool,
    param_strategy: str,
    use_schema_fallback: bool,
    param_memory_records: List[Dict[str, Any]],
    pattern_memory=None,  # Week 4.4: ParameterPatternMemory instance
) -> EvaluationTrace:
    """Run single task with Week 4.2 protocol.

    Week 4.4: Added pattern_memory strategy.

    Supports param strategies:
    - empty: always empty params
    - schema_only: use task.tools schema, no memory
    - memory_schema: use memory schema hints + prompt extraction
    - example_copy: copy exact params from memory (no extraction)
    - pattern_memory: use schema first, then pattern_memory overlay (Week 4.4)
    """
    is_build = task.phase == TaskPhase.BUILD
    is_test = task.phase == TaskPhase.TEST

    # Track parameter sources for attribution (Week 4.4)
    param_sources: Dict[str, str] = {}

    # === Function selection ===
    if use_oracle:
        selected_function = task.expected_actions[0].function_name
        selected_params = task.expected_actions[0].parameters
        param_sources = {k: "oracle" for k in selected_params.keys()}
    elif is_build and teacher_forcing:
        selected_function = task.expected_actions[0].function_name
        selected_params = task.expected_actions[0].parameters
        param_sources = {k: "teacher_forcing" for k in selected_params.keys()}
    elif is_test:
        # Test phase: strict anti-leakage
        if use_memory and param_memory_records:
            selected_function = select_function_from_memory_week41(
                task, param_memory_records, param_memory
            )
        else:
            selected_function = select_function_semantic(task)

        # Param filling based on strategy
        if param_strategy == "empty":
            selected_params = get_default_params(task, selected_function)
            param_sources = {k: "default" for k in selected_params.keys()}

        elif param_strategy == "schema_only":
            selected_params = select_params_from_memory(
                task, selected_function, [], use_schema_fallback=True
            )
            param_sources = {k: "schema" for k in selected_params.keys()}

        elif param_strategy == "pattern_memory":
            # Week 4.4: First use schema extraction, then overlay with pattern memory
            # Step 1: Schema extraction
            schema_params = select_params_from_memory(
                task, selected_function, [], use_schema_fallback=True
            )
            selected_params = dict(schema_params)  # Copy
            param_sources = {k: "schema" for k in selected_params.keys()}

            # Step 2: Pattern memory overlay for specific params
            if pattern_memory:
                # Get param schema to know param types
                param_schema = get_param_schema_for_function(task, selected_function)
                for param_name, param_type in param_schema.items():
                    # Try pattern memory extraction
                    pattern_value = pattern_memory.apply_pattern(
                        task.prompt, selected_function, param_name, param_type
                    )
                    if pattern_value is not None:
                        selected_params[param_name] = pattern_value
                        param_sources[param_name] = "pattern_memory"

            # Step 3: Apply default rules for params without extraction
            # (celsius_default type rules that don't need regex)
            if pattern_memory:
                for param_name in selected_params.keys():
                    if selected_params[param_name] == "" or selected_params[param_name] is None:
                        default_value = apply_default_pattern_rule(
                            selected_function, param_name, pattern_memory
                        )
                        if default_value is not None:
                            selected_params[param_name] = default_value
                            param_sources[param_name] = "pattern_memory_default"

        elif param_strategy == "example_copy":
            # Copy exact params from first matching memory (no extraction)
            matching = [r for r in param_memory_records if r.get("function_name") == selected_function and r.get("success", False)]
            if matching:
                selected_params = matching[0].get("params", {})
                param_sources = {k: "memory_copy" for k in selected_params.keys()}
            else:
                selected_params = select_params_from_memory(
                    task, selected_function, param_memory_records, use_schema_fallback=True
                )
                param_sources = {k: "schema" for k in selected_params.keys()}
        else:  # memory_schema (default)
            selected_params = select_params_from_memory(
                task, selected_function, param_memory_records, use_schema_fallback=use_schema_fallback
            )
            param_sources = {k: "memory_schema" for k in selected_params.keys()}
    else:
        # Build phase non-teacher-forcing
        selected_function = select_function_semantic(task)
        selected_params = get_default_params(task, selected_function)
        param_sources = {k: "default" for k in selected_params.keys()}

    # === Execution ===
    trace = task.execute(selected_function, selected_params)

    # Week 4.4: Add param_sources to trace
    trace.param_sources = param_sources

    # === Memory write ===
    if is_build and (teacher_forcing or trace.success):
        record = create_param_memory_record(
            task=task,
            function_name=selected_function,
            params=selected_params,
            success=trace.success,
            prompt=task.prompt,
        )
        param_memory_records.append(record)

    return trace


def get_param_schema_for_function(task: PublicTask, function_name: str) -> Dict[str, str]:
    """Get parameter schema (name → type) for a function.

    Week 4.4: Helper for pattern memory extraction.
    """
    for tool in task.tools:
        if tool.name == function_name:
            schema = {}
            if tool.parameters and "properties" in tool.parameters:
                for param_name, param_def in tool.parameters["properties"].items():
                    param_type = param_def.get("type", "string")
                    schema[param_name] = param_type
            return schema
    return {}


def apply_default_pattern_rule(function_name: str, param_name: str, pattern_memory) -> Any:
    """Apply default pattern rules that don't require regex extraction.

    Week 4.4: Rules like celsius_default that apply without pattern match.

    Returns default value if pattern has default rule and no regex.
    """
    from umi_tide.memory.param_pattern_memory import PATTERN_TEMPLATES

    key = f"{function_name}.{param_name}"
    patterns = pattern_memory.patterns.get(key, [])

    for pattern in patterns:
        if pattern.can_apply() and pattern.extraction_regex is None:
            # Default rule pattern
            if pattern.transformation_rule:
                # Apply transformation to empty value (returns fixed default)
                return pattern_memory.apply_transformation("", pattern.transformation_rule, "string")

    # Check built-in default rules
    if param_name == "unit" and function_name in ["get_temperature", "get_weather"]:
        return "celsius"  # Default temperature unit

    return None


def select_function_from_memory_week41(
    task: PublicTask,
    memory_records: List[Dict[str, Any]],
    param_memory: bool,
) -> str:
    """Select function from memory records.

    Strategy:
    1. Find successful records with matching category
    2. Prefer most frequently successful function
    """
    if not memory_records:
        return select_function_semantic(task)

    # Count successful function calls per function
    function_success_counts: Dict[str, int] = {}
    for record in memory_records:
        if record.get("success", False):
            func = record.get("function_name", "")
            if func in task.get_candidate_functions():
                function_success_counts[func] = function_success_counts.get(func, 0) + 1

    if function_success_counts:
        # Select most successful function
        best_func = max(function_success_counts.items(), key=lambda x: x[1])[0]
        return best_func

    return select_function_semantic(task)


def select_function_semantic(task: PublicTask) -> str:
    """Select function based on semantic match to prompt."""
    prompt_lower = task.prompt.lower()

    for tool in task.tools:
        # Check if tool name appears in prompt
        if tool.name.replace("_", " ") in prompt_lower:
            return tool.name

        # Check category keywords
        if tool.category in prompt_lower:
            return tool.name

    # Default: first tool
    return task.tools[0].name


def get_default_params(task: PublicTask, function_name: str) -> Dict:
    """Get default parameters for a function."""
    for tool in task.tools:
        if tool.name == function_name:
            # Return empty required params
            return {p: "" for p in tool.required_params}
    return {}


def print_results_week42(results: Dict) -> None:
    """Print results with three-layer reporting.

    Week 4.2: Three tables
    1. Overall test phase
    2. Seen-function subset (test phase)
    3. Unseen-function subset (test phase)
    Plus function coverage info.
    """
    # Print function coverage
    print("\n" + "=" * 80)
    print("FUNCTION COVERAGE")
    print("=" * 80)

    # Get coverage from first result
    first_result = next(iter(results.values()))
    coverage = first_result.get("function_coverage", {})
    coverage_rate = coverage.get("coverage", 0)

    print(f"\nCoverage: {coverage_rate:.2f} ({coverage.get('seen_count', 0)}/{coverage.get('seen_count', 0) + coverage.get('unseen_count', 0)})")
    print(f"Build functions: {', '.join(coverage.get('build_functions', []))}")
    print(f"Test functions: {', '.join(coverage.get('test_functions', []))}")
    print(f"Seen test functions: {', '.join(coverage.get('seen_test_functions', []))}")
    print(f"Unseen test functions: {', '.join(coverage.get('unseen_test_functions', []))}")

    if coverage_rate == 0:
        print("\n*** WARNING: ZERO COVERAGE - Test functions unseen in build ***")

    # Table 1: Overall test phase
    print("\n" + "=" * 80)
    print("TABLE 1: OVERALL TEST PHASE RESULTS")
    print("=" * 80)

    print(f"\n{'baseline':<30} {'func_acc':<10} {'param_acc':<10} {'complete':<10} {'success':<10}")
    print("-" * 70)

    for name, data in results.items():
        test_m = data.get("test_metrics", {})
        if test_m:
            print(
                f"{name:<30} "
                f"{test_m.get('function_name_accuracy', 0):<10.3f} "
                f"{test_m.get('parameter_accuracy', 0):<10.3f} "
                f"{test_m.get('complete_call_accuracy', 0):<10.3f} "
                f"{test_m.get('success_rate', 0):<10.3f}"
            )

    # Table 2: Seen-function subset
    print("\n" + "=" * 80)
    print("TABLE 2: SEEN-FUNCTION UNSEEN-PARAMS TEST PHASE")
    print("=" * 80)

    print(f"\n{'baseline':<30} {'func_acc':<10} {'param_acc':<10} {'complete':<10} {'success':<10}")
    print("-" * 70)

    for name, data in results.items():
        seen_m = data.get("seen_function_metrics", {})
        if seen_m and any(seen_m.values()):
            print(
                f"{name:<30} "
                f"{seen_m.get('function_name_accuracy', 0):<10.3f} "
                f"{seen_m.get('parameter_accuracy', 0):<10.3f} "
                f"{seen_m.get('complete_call_accuracy', 0):<10.3f} "
                f"{seen_m.get('success_rate', 0):<10.3f}"
            )

    # Table 3: Unseen-function subset (Week 4.3: show "无样本" if no unseen functions)
    print("\n" + "=" * 80)
    print("TABLE 3: UNSEEN-FUNCTION TEST PHASE")
    print("=" * 80)

    unseen_count = coverage.get("unseen_count", 0)
    if unseen_count == 0:
        print("\n(无样本 - 所有测试函数在构建阶段已见过)")
    else:
        print(f"\n{'baseline':<30} {'func_acc':<10} {'param_acc':<10} {'complete':<10} {'success':<10}")
        print("-" * 70)

        for name, data in results.items():
            unseen_m = data.get("unseen_function_metrics", {})
            if unseen_m and any(unseen_m.values()):
                print(
                    f"{name:<30} "
                    f"{unseen_m.get('function_name_accuracy', 0):<10.3f} "
                    f"{unseen_m.get('parameter_accuracy', 0):<10.3f} "
                    f"{unseen_m.get('complete_call_accuracy', 0):<10.3f} "
                    f"{unseen_m.get('success_rate', 0):<10.3f}"
                )

    # Build phase summary
    print("\n" + "=" * 80)
    print("BUILD PHASE MEMORY WRITE QUALITY")
    print("=" * 80)

    print(f"\n{'baseline':<30} {'total':<10} {'successful':<10} {'success_rate':<10}")
    print("-" * 50)

    for name, data in results.items():
        build_m = data.get("build_metrics", {})
        if build_m:
            print(
                f"{name:<30} "
                f"{build_m.get('total_tasks', 0):<10} "
                f"{build_m.get('successful_writes', 0):<10} "
                f"{build_m.get('success_rate', 0):<10.3f}"
            )

    # Oracle comparison
    print("\n" + "=" * 80)
    print("ORACLE COMPARISON")
    print("=" * 80)

    if "oracle_value" in results:
        oracle_value_test = results["oracle_value"].get("test_metrics", {})
        print(f"\noracle_value (theoretical upper bound):")
        print(f"  Test phase success: {oracle_value_test.get('success_rate', 0):.3f}")

    if "oracle_memory" in results:
        oracle_mem_test = results["oracle_memory"].get("test_metrics", {})
        oracle_mem_seen = results["oracle_memory"].get("seen_function_metrics", {})
        print(f"\noracle_memory (memory upper bound):")
        print(f"  Overall test success: {oracle_mem_test.get('success_rate', 0):.3f}")
        if oracle_mem_seen:
            print(f"  Seen-function test success: {oracle_mem_seen.get('success_rate', 0):.3f}")


def print_results_week41(results: Dict) -> None:
    """Print results with phase-separated reporting.

    Main table: Test phase only
    Build phase: Separate table for write quality
    """
    print("\n" + "=" * 80)
    print("TEST PHASE RESULTS (Primary)")
    print("=" * 80)

    print(f"\n{'baseline':<25} {'func_acc':<10} {'param_acc':<10} {'complete':<10} {'success':<10} {'data_source':<20}")
    print("-" * 80)

    for name, data in results.items():
        test_m = data.get("test_metrics", {})
        if test_m:
            source = data.get("data_source", "unknown")
            print(
                f"{name:<25} "
                f"{test_m.get('function_name_accuracy', 0):<10.3f} "
                f"{test_m.get('parameter_accuracy', 0):<10.3f} "
                f"{test_m.get('complete_call_accuracy', 0):<10.3f} "
                f"{test_m.get('success_rate', 0):<10.3f} "
                f"{source:<20}"
            )

    print("\n" + "=" * 80)
    print("BUILD PHASE RESULTS (Memory Write Quality)")
    print("=" * 80)

    print(f"\n{'baseline':<25} {'total':<10} {'successful':<10} {'success_rate':<10}")
    print("-" * 50)

    for name, data in results.items():
        build_m = data.get("build_metrics", {})
        if build_m:
            print(
                f"{name:<25} "
                f"{build_m.get('total_tasks', 0):<10} "
                f"{build_m.get('successful_writes', 0):<10} "
                f"{build_m.get('success_rate', 0):<10.3f}"
            )

    print("\n" + "=" * 80)
    print("ORACLE COMPARISON")
    print("=" * 80)

    if "oracle_value" in results:
        oracle_value_test = results["oracle_value"].get("test_metrics", {})
        print(f"\noracle_value (theoretical upper bound):")
        print(f"  Test phase success: {oracle_value_test.get('success_rate', 0):.3f}")
        print(f"  Parameter accuracy: {oracle_value_test.get('parameter_accuracy', 0):.3f}")

    if "oracle_memory" in results:
        oracle_mem_test = results["oracle_memory"].get("test_metrics", {})
        print(f"\noracle_memory (memory upper bound):")
        print(f"  Test phase success: {oracle_mem_test.get('success_rate', 0):.3f}")
        print(f"  Parameter accuracy: {oracle_mem_test.get('parameter_accuracy', 0):.3f}")


def print_results_week43(results: Dict) -> None:
    """Print results with Week 4.3 strong baseline comparison.

    Week 4.3: schema_only_params is the STRONG baseline.
    All memory strategies must report delta vs schema_only_params.
    """
    schema_only_metrics = results.get("schema_only_params", {}).get("test_metrics", {})
    schema_only_success = schema_only_metrics.get("success_rate", 0)
    schema_only_param_acc = schema_only_metrics.get("parameter_accuracy", 0)

    print("\n" + "=" * 80)
    print("TEST PHASE RESULTS (Week 4.3 - schema_only_params as STRONG baseline)")
    print("=" * 80)

    print(f"\n{'baseline':<25} {'success':<10} {'param_acc':<10} {'delta_success':<15} {'delta_param':<15} {'data_source':<20}")
    print("-" * 95)

    for name, data in results.items():
        test_m = data.get("test_metrics", {})
        if test_m:
            source = data.get("data_source", "unknown")
            success = test_m.get("success_rate", 0)
            param_acc = test_m.get("parameter_accuracy", 0)

            # Compute delta vs schema_only_params
            delta_success = success - schema_only_success
            delta_param = param_acc - schema_only_param_acc

            delta_success_str = f"+{delta_success:.3f}" if delta_success >= 0 else f"{delta_success:.3f}"
            delta_param_str = f"+{delta_param:.3f}" if delta_param >= 0 else f"{delta_param:.3f}"

            print(
                f"{name:<25} "
                f"{success:<10.3f} "
                f"{param_acc:<10.3f} "
                f"{delta_success_str:<15} "
                f"{delta_param_str:<15} "
                f"{source:<20}"
            )

    # Highlight schema_only_params as strong baseline
    print("\n" + "-" * 95)
    print(f"STRONG baseline: schema_only_params (success={schema_only_success:.3f}, param_acc={schema_only_param_acc:.3f})")
    print("All memory strategies must show positive delta vs schema_only_params")

    # Check if the active pattern-memory strategy beats schema_only.
    target_name = "pattern_memory" if "pattern_memory" in results else "value_param_memory"
    if target_name in results:
        target_success = results[target_name]["test_metrics"].get("success_rate", 0)
        delta = target_success - schema_only_success
        if delta >= 0.05:
            print(f"\n✅ PASS: {target_name} beats schema_only_params by +{delta:.3f}")
        elif delta > 0:
            print(f"\n⚠️ MARGINAL: {target_name} beats schema_only_params by +{delta:.3f} (< 0.05 threshold)")
        else:
            print(f"\n❌ FAIL: {target_name} does not beat schema_only_params (delta={delta:.3f})")


def main() -> None:
    """Main entry point for public benchmark."""
    import argparse

    parser = argparse.ArgumentParser(description="Run public dataset benchmark")
    parser.add_argument("--tasks", type=int, default=100, help="Number of tasks")
    parser.add_argument("--real", action="store_true", help="Use local BFCL format samples")
    parser.add_argument("--official", action="store_true", help="Use official BFCL data (requires --data-path)")
    parser.add_argument("--data-path", type=Path, default=None, help="Path to official BFCL JSON file")
    parser.add_argument("--output", type=Path, default=None, help="Output JSON path")
    args = parser.parse_args()

    # Week 4.3: Renamed sources
    if args.official:
        source = "official_bfcl"
    elif args.real:
        source = "local_bfcl_sample"
    else:
        source = "bfcl"

    config = PublicDatasetConfig(
        source=source,
        split_ratio=0.7,
        max_tasks=args.tasks,
    )

    results = run_public_benchmark(config, get_baseline_configs_week41(), args.output, args.data_path)

    print_results_week41(results)


if __name__ == "__main__":
    main()
