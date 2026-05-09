"""Parameter Pattern Memory for Week 4.3.

Memory that stores extraction patterns, not parameter values.
Records:
- Source fragment (where the param value comes from in prompt)
- Transformation rule (how to convert extracted text to param value)
- Success/failure counts
- Confidence score

Usage:
- Build phase: Learn patterns from successful/failed calls
- Test phase: Apply learned patterns to extract new values
"""

from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
import re


@dataclass
class ParameterPattern:
    """A learned pattern for extracting a parameter value.

    Week 4.3: Patterns, not values.
    """
    function_name: str
    param_name: str
    pattern_type: str  # e.g., "percentage_to_decimal", "truncate_downtown"
    extraction_regex: Optional[str] = None  # Pattern to find in prompt
    transformation_rule: Optional[str] = None  # How to transform extracted value
    source_fragment_example: Optional[str] = None  # Example of source text
    success_count: int = 0
    failure_count: int = 0
    confidence: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def update_stats(self, success: bool):
        """Update success/failure counts and confidence."""
        if success:
            self.success_count += 1
        else:
            self.failure_count += 1
        total = self.success_count + self.failure_count
        if total > 0:
            self.confidence = self.success_count / total

    def can_apply(self) -> bool:
        """Check if pattern has enough confidence to apply."""
        return self.confidence >= 0.5 and self.success_count >= 1


@dataclass
class ParameterPatternMemory:
    """Collection of learned parameter patterns.

    Week 4.3: Memory stores patterns, not values.
    """
    patterns: Dict[str, List[ParameterPattern]] = field(default_factory=dict)  # key: function_name.param_name

    def add_pattern(self, pattern: ParameterPattern):
        """Add or update a pattern."""
        key = f"{pattern.function_name}.{pattern.param_name}"
        if key not in self.patterns:
            self.patterns[key] = []

        # Check if same pattern_type exists
        for existing in self.patterns[key]:
            if existing.pattern_type == pattern.pattern_type:
                # Merge stats
                existing.success_count += pattern.success_count
                existing.failure_count += pattern.failure_count
                total = existing.success_count + existing.failure_count
                if total > 0:
                    existing.confidence = existing.success_count / total
                return

        # Add new pattern
        self.patterns[key].append(pattern)

    def get_patterns(self, function_name: str, param_name: str) -> List[ParameterPattern]:
        """Get all patterns for a function+param."""
        key = f"{function_name}.{param_name}"
        return self.patterns.get(key, [])

    def get_best_pattern(self, function_name: str, param_name: str) -> Optional[ParameterPattern]:
        """Get the most confident pattern for a function+param."""
        patterns = self.get_patterns(function_name, param_name)
        if not patterns:
            return None
        # Return highest confidence pattern that can be applied
        applicable = [p for p in patterns if p.can_apply()]
        if not applicable:
            return None
        return max(applicable, key=lambda p: p.confidence)

    def apply_pattern(self, prompt: str, function_name: str, param_name: str, param_type: str = "string") -> Optional[Any]:
        """Apply learned pattern to extract value from prompt.

        Week 4.4: Support multi-param patterns like flight_reverse.
        Try all applicable patterns for this function+param, return first successful match.
        """
        patterns = self.get_patterns(function_name, param_name)
        applicable = [p for p in patterns if p.can_apply()]
        if not applicable:
            return None

        # Sort by confidence descending
        applicable.sort(key=lambda p: p.confidence, reverse=True)

        for pattern in applicable:
            # Apply extraction regex if available
            if pattern.extraction_regex:
                match = re.search(pattern.extraction_regex, prompt.lower())
                if match:
                    # Handle multi-group patterns (like flight_reverse)
                    if pattern.transformation_rule == "flight_reverse":
                        # flight_reverse has 2 groups: (to_city, from_city)
                        if len(match.groups()) >= 2:
                            to_city = match.group(1)
                            from_city = match.group(2)
                            if param_name == "to_city":
                                return to_city.title()
                            elif param_name == "from_city":
                                return from_city.title()

                    # Standard single-group extraction
                    elif match.groups():
                        extracted = match.group(1)
                    else:
                        extracted = match.group(0)

                    # Apply transformation rule (skip for flight_reverse already handled)
                    if pattern.transformation_rule and pattern.transformation_rule != "flight_reverse":
                        return self.apply_transformation(extracted, pattern.transformation_rule, param_type)

                    return extracted.title() if param_type == "string" else extracted

            # Default rule patterns (no regex needed)
            elif pattern.transformation_rule:
                return self.apply_transformation("", pattern.transformation_rule, param_type)

        return None

    def apply_transformation(self, extracted: str, rule: str, param_type: str) -> Any:
        """Apply transformation rule to extracted value.

        Supported rules:
        - "percentage_to_decimal": "4%" → 0.04
        - "truncate_downtown": "downtown LA" → "LA"
        - "truncate_station": "Tokyo station" → "Tokyo"
        - "enum_cheap_to_low": "cheap" → "low"
        - "enum_affordable_to_low": "affordable" → "low"
        - "nyc_to_new_york": "NYC" → "New York"
        - "celsius_default": return "celsius"
        """
        # Preserve case for city/location names
        extracted_clean = extracted.strip()

        if rule == "percentage_to_decimal":
            # Extract percentage number and convert to decimal
            match = re.search(r"(\d+(?:\.\d+)?)", extracted)
            if match:
                pct = float(match.group(1))
                return pct / 100

        elif rule == "truncate_downtown":
            # Return the city name after "downtown" (already extracted by regex)
            # Capitalize first letter of each word
            return extracted_clean.title()

        elif rule == "truncate_station":
            # Return the city name before "station" (already extracted by regex)
            return extracted_clean.title()

        elif rule == "enum_cheap_to_low":
            return "low" if extracted.lower() in ["cheap", "budget", "affordable"] else extracted

        elif rule == "enum_affordable_to_low":
            return "low" if extracted.lower() == "affordable" else extracted

        elif rule == "nyc_to_new_york":
            return "New York" if extracted.lower() == "nyc" else extracted_clean.title()

        elif rule == "celsius_default":
            return "celsius"

        # Default: return as-is with proper formatting
        if param_type == "number":
            try:
                return float(extracted_clean)
            except ValueError:
                return extracted_clean
        elif param_type == "integer":
            try:
                return int(float(extracted_clean))
            except ValueError:
                return extracted_clean
        elif param_type == "string":
            # Title case for location-like params
            return extracted_clean.title()

        return extracted_clean

    def to_dict(self) -> Dict[str, Any]:
        """Export memory to dict for JSON storage."""
        return {
            "patterns": {
                key: [
                    {
                        "function_name": p.function_name,
                        "param_name": p.param_name,
                        "pattern_type": p.pattern_type,
                        "extraction_regex": p.extraction_regex,
                        "transformation_rule": p.transformation_rule,
                        "source_fragment_example": p.source_fragment_example,
                        "success_count": p.success_count,
                        "failure_count": p.failure_count,
                        "confidence": p.confidence,
                        "metadata": p.metadata,
                    }
                    for p in patterns
                ]
                for key, patterns in self.patterns.items()
            }
        }


# Pre-defined pattern templates for memory-specific tasks
PATTERN_TEMPLATES = {
    "percentage_to_decimal": {
        "extraction_regex": r"(?i)(\d+(?:\.\d+)?)\s*%",
        "transformation_rule": "percentage_to_decimal",
        "pattern_type": "unit_percentage_to_decimal",
    },
    "truncate_downtown": {
        "extraction_regex": r"(?i)downtown\s+([a-z]+(?:\s+[a-z]+)?)",
        "transformation_rule": "truncate_downtown",
        "pattern_type": "alias_truncate_downtown",
    },
    "truncate_station": {
        "extraction_regex": r"(?i)(?:weather\s+for|in)\s+([a-z]+(?:\s+[a-z]+)?)\s+station",
        "transformation_rule": "truncate_station",
        "pattern_type": "alias_truncate_station",
    },
    "cheap_to_low": {
        "extraction_regex": r"(?i)(cheap|budget|affordable)",
        "transformation_rule": "enum_cheap_to_low",
        "pattern_type": "enum_cheap_to_low",
    },
    "celsius_default": {
        "transformation_rule": "celsius_default",
        "pattern_type": "pref_celsius_default",
    },
    "nyc_to_new_york": {
        "extraction_regex": r"(?i)\bnyc\b",
        "transformation_rule": "nyc_to_new_york",
        "pattern_type": "alias_nyc_to_new_york",
    },
    "flight_reverse": {
        "extraction_regex": r"(?i)to\s+([a-z]+(?:\s+[a-z]+)?)\s+from\s+([a-z]+(?:\s+[a-z]+)?)",
        "transformation_rule": "flight_reverse",
        "pattern_type": "cross_flight_reverse",
    },
}


def learn_pattern_from_call(
    function_name: str,
    param_name: str,
    prompt: str,
    expected_value: Any,
    actual_value: Any,
    success: bool,
) -> Optional[ParameterPattern]:
    """Learn a pattern from a call attempt.

    Week 4.4: Infer pattern from prompt + expected_value, not from failure.
    Can work with just successful calls (build phase with teacher forcing).
    """
    # Detect pattern type based on prompt + expected_value characteristics
    pattern_type = detect_pattern_type(expected_value, actual_value, prompt, param_name)

    if not pattern_type:
        return None

    # Get template if available
    template = PATTERN_TEMPLATES.get(pattern_type, {})

    pattern = ParameterPattern(
        function_name=function_name,
        param_name=param_name,
        pattern_type=pattern_type,
        extraction_regex=template.get("extraction_regex"),
        transformation_rule=template.get("transformation_rule"),
        source_fragment_example=find_source_fragment(prompt, param_name, expected_value),
        success_count=1 if success else 0,
        failure_count=0 if success else 1,
        confidence=1.0 if success else 0.0,
    )

    return pattern


def detect_pattern_type(expected: Any, actual: Any, prompt: str, param_name: str) -> Optional[str]:
    """Detect what pattern type applies based on expected value and prompt.

    Week 4.4: Infer from expected + prompt, not from comparison with actual.
    Works with successful build samples where expected == actual.
    """
    prompt_lower = prompt.lower()

    # Unit conversion: percentage to decimal
    # Detect: expected is small decimal (< 1), prompt contains percentage
    if param_name == "rate":
        if isinstance(expected, (int, float)) and expected < 1:
            # Check if prompt has percentage format
            import re
            if re.search(r"\d+(?:\.\d+)?\s*%", prompt):
                return "percentage_to_decimal"

    # Alias truncation: downtown
    if param_name in ["location", "city", "from_city", "to_city"]:
        if isinstance(expected, str):
            if "downtown" in prompt_lower and "downtown" not in expected.lower():
                return "truncate_downtown"
            if "station" in prompt_lower and "station" not in expected.lower():
                return "truncate_station"
            if "nyc" in prompt_lower and expected == "New York":
                return "nyc_to_new_york"

    # Enum mapping: cheap/budget/affordable → low
    if param_name in ["price_tier", "tier", "level"]:
        if expected in ["low", "medium", "high"]:
            for keyword in ["cheap", "budget", "affordable"]:
                if keyword in prompt_lower:
                    return "cheap_to_low"

    # User preference: default unit
    if param_name == "unit" and expected in ["celsius", "fahrenheit"]:
        if expected == "celsius" and ("celsius" not in prompt_lower and "fahrenheit" not in prompt_lower):
            return "celsius_default"

    # Flight reverse: "to X from Y" → from=Y, to=X
    if param_name in ["from_city", "to_city"]:
        if isinstance(expected, str):
            # Check if prompt has reverse order pattern
            import re
            reverse_match = re.search(r"to\s+(\w+(?:\s+\w+)?)\s+from\s+(\w+(?:\s+\w+)?)", prompt_lower)
            if reverse_match:
                if param_name == "from_city" and expected.lower() == reverse_match.group(2).lower():
                    return "flight_reverse"
                if param_name == "to_city" and expected.lower() == reverse_match.group(1).lower():
                    return "flight_reverse"

    return None


def find_source_fragment(prompt: str, param_name: str, value: Any) -> Optional[str]:
    """Find the text in prompt that corresponds to the value."""
    if isinstance(value, str):
        # Find value in prompt
        idx = prompt.lower().find(value.lower())
        if idx >= 0:
            # Return surrounding context
            start = max(0, idx - 10)
            end = min(len(prompt), idx + len(value) + 10)
            return prompt[start:end]

    if isinstance(value, (int, float)):
        # Find number in prompt
        import re
        match = re.search(rf"\b{value}\b", prompt)
        if match:
            return match.group(0)

    return None