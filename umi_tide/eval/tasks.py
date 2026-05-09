from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class ToolResult:
    success: bool
    summary: str
    conflict_score: float = 0.0
    error_avoided: bool = False
    new_state: Optional[str] = None  # For multi-step tasks
    cost: float = 1.0  # Cost of this action (for cost differential tasks)


@dataclass(frozen=True)
class ToolTask:
    task_id: str
    task_type: str
    prompt: str
    goal: str
    tool_name: str
    optimal_action: str
    candidate_actions: List[str]

    def execute(self, action: str) -> ToolResult:
        if action == self.optimal_action:
            return ToolResult(
                success=True,
                summary=f"{self.tool_name} succeeded with action={action}",
                error_avoided=True,
            )
        return ToolResult(
            success=False,
            summary=f"{self.tool_name} failed with action={action}",
            conflict_score=0.2,
        )


@dataclass
class CostDifferentialTask:
    """Task where multiple actions can succeed but with different costs.

    This allows utility scoring to preferentially select lower-cost actions,
    demonstrating the value of utility-driven memory over pure semantic similarity.
    """
    task_id: str
    task_type: str
    prompt: str
    goal: str
    tool_name: str
    optimal_action: str  # Lowest cost action
    candidate_actions: List[str]  # All can succeed, but with different costs
    action_costs: Dict[str, float]  # action -> cost mapping

    def execute(self, action: str) -> ToolResult:
        # All candidate actions succeed, but with different costs
        if action in self.candidate_actions:
            cost = self.action_costs.get(action, 3.0)
            is_optimal = action == self.optimal_action
            return ToolResult(
                success=True,
                summary=f"{self.tool_name} succeeded with action={action} (cost={cost})",
                error_avoided=is_optimal,
                cost=cost,
            )
        return ToolResult(
            success=False,
            summary=f"{self.tool_name} failed with action={action}",
            conflict_score=0.3,
        )


@dataclass(frozen=True)
class RecoveryValueTask:
    """Task where optimal action changes cyclically, testing if deprecated memories regain value.

    Episode phases:
    - Phase A (episodes 1-4): optimal_action_a
    - Phase B (episodes 5-8): optimal_action_b
    - Phase A again (episodes 9+): optimal_action_a

    This tests whether the forgetting policy incorrectly deletes memories that become useful again.
    """
    task_id: str
    task_type: str
    prompt: str
    goal: str
    tool_name: str
    optimal_action_a: str
    optimal_action_b: str
    candidate_actions: List[str]
    phase_duration: int = 4  # Episodes per phase

    def get_optimal_for_episode(self, episode: int) -> str:
        """Determine optimal action based on cyclic phases."""
        cycle_position = (episode - 1) % (2 * self.phase_duration)
        if cycle_position < self.phase_duration:
            return self.optimal_action_a
        return self.optimal_action_b

    def execute(self, action: str, episode: int) -> ToolResult:
        optimal = self.get_optimal_for_episode(episode)
        if action == optimal:
            return ToolResult(
                success=True,
                summary=f"{self.tool_name} succeeded with action={action}",
                error_avoided=True,
            )
        return ToolResult(
            success=False,
            summary=f"{self.tool_name} failed with action={action} (expected {optimal})",
            conflict_score=0.4,  # Higher conflict for outdated experience
        )


@dataclass(frozen=True)
class StrongInterferenceTask:
    """Task with highly similar prompts but completely different optimal actions.

    Designed to make pure semantic retrieval fail by returning wrong task type memories.
    The task_type is the key discriminator that utility-aware retrieval can use.
    """
    task_id: str
    task_type: str
    prompt: str  # Very similar to interference_target prompt
    goal: str
    tool_name: str
    optimal_action: str
    candidate_actions: List[str]
    interference_task_type: str  # The task type that would be mistakenly retrieved
    interference_prompt: str  # The similar prompt that causes confusion

    def execute(self, action: str) -> ToolResult:
        if action == self.optimal_action:
            return ToolResult(
                success=True,
                summary=f"{self.tool_name} succeeded with action={action}",
                error_avoided=True,
            )
        return ToolResult(
            success=False,
            summary=f"{self.tool_name} failed with action={action} (wrong task type)",
            conflict_score=0.5,  # Higher conflict for interference
        )


@dataclass(frozen=True)
class SemanticIndistinguishableTask:
    """Task where semantic similarity cannot distinguish candidates.

    Key features:
    - Identical prompt text
    - Identical candidate actions (same tokens)
    - Different optimal action based on historical outcome only
    - Only utility score can distinguish which action to choose

    This tests whether utility scoring adds value beyond pure semantic similarity.
    """
    task_id: str
    task_type: str
    prompt: str  # Identical across variants
    goal: str
    tool_name: str
    optimal_action: str  # Based on historical success
    candidate_actions: List[str]  # All have identical semantic content
    utility_hint: str  # Hint about which action historically succeeded

    def execute(self, action: str) -> ToolResult:
        if action == self.optimal_action:
            return ToolResult(
                success=True,
                summary=f"{self.tool_name} succeeded with action={action}",
                error_avoided=True,
                cost=1.0,  # Optimal action has lower cost
            )
        return ToolResult(
            success=False,
            summary=f"{self.tool_name} failed with action={action}",
            conflict_score=0.3,
        )


@dataclass
class MultiStepTask:
    """Task that requires sequential actions with state transitions."""
    task_id: str
    task_type: str
    prompt: str
    goal: str
    tool_name: str
    initial_state: str
    state_transitions: Dict[str, Dict[str, Tuple[bool, str, str]]]  # {state: {action: (success, next_state, summary)}}
    success_states: List[str]
    candidate_actions: List[str]
    current_state: str = field(default="", init=False)
    steps_taken: int = field(default=0, init=False)

    def __post_init__(self):
        object.__setattr__(self, "current_state", self.initial_state)

    def execute(self, action: str) -> ToolResult:
        self.steps_taken += 1
        transitions = self.state_transitions.get(self.current_state, {})

        if action in transitions:
            success, next_state, summary = transitions[action]
            object.__setattr__(self, "current_state", next_state)

            # Check if we reached a success state
            if next_state in self.success_states:
                return ToolResult(
                    success=True,
                    summary=summary,
                    error_avoided=True,
                    new_state=next_state,
                )
            return ToolResult(
                success=False,
                summary=f"Transitioned to {next_state}, but goal not yet achieved.",
                new_state=next_state,
            )

        return ToolResult(
            success=False,
            summary=f"Invalid action {action} in state {self.current_state}",
            conflict_score=0.3,
        )

    def reset(self) -> None:
        object.__setattr__(self, "current_state", self.initial_state)
        object.__setattr__(self, "steps_taken", 0)


@dataclass(frozen=True)
class TrapTask:
    """Task where the optimal action is NOT in candidate_actions - must rely on memory."""
    task_id: str
    task_type: str
    prompt: str
    goal: str
    tool_name: str
    optimal_action: str
    candidate_actions: List[str]  # Does NOT contain optimal_action

    def execute(self, action: str) -> ToolResult:
        if action == self.optimal_action:
            return ToolResult(
                success=True,
                summary=f"{self.tool_name} succeeded with action={action}",
                error_avoided=True,
            )
        return ToolResult(
            success=False,
            summary=f"{self.tool_name} failed with action={action}",
            conflict_score=0.4,  # Higher conflict score for trap tasks
        )


def build_default_tasks(episodes: int = 3) -> List[ToolTask]:
    families = [
        {
            "task_type": "config_lookup",
            "goal": "find the active service port",
            "tool": "file_search",
            "optimal": "search:config/*.toml service_port",
            "candidates": [
                "search:**/*.md port",
                "search:**/*.json port",
                "search:config/*.toml service_port",
                "search:**/* service",
            ],
            "prompts": [
                "Find the active service port for the local API.",
                "Locate the configured port used by the service runtime.",
                "Which service_port value should the API boot with?",
            ],
        },
        {
            "task_type": "csv_filter",
            "goal": "extract paid enterprise accounts",
            "tool": "table_query",
            "optimal": "filter:plan=enterprise,status=paid",
            "candidates": [
                "filter:status=paid",
                "filter:plan=pro,status=paid",
                "filter:plan=enterprise,status=paid",
                "filter:plan=enterprise",
            ],
            "prompts": [
                "Return paid enterprise accounts from the customer table.",
                "Find enterprise customers with paid status.",
                "Extract accounts where plan is enterprise and status is paid.",
            ],
        },
        {
            "task_type": "api_retry",
            "goal": "call endpoint with stable retry token",
            "tool": "api_call",
            "optimal": "post:/v1/jobs retry_token",
            "candidates": [
                "post:/v1/jobs",
                "get:/v1/jobs",
                "post:/v1/jobs retry_token",
                "post:/v1/tasks retry_token",
            ],
            "prompts": [
                "Create a job through the API without duplicate execution.",
                "Submit a job using the endpoint variant that is retry safe.",
                "Call the jobs endpoint with the parameter that prevents duplicates.",
            ],
        },
        {
            "task_type": "log_triage",
            "goal": "identify timeout root cause",
            "tool": "log_scan",
            "optimal": "scan:error timeout upstream",
            "candidates": [
                "scan:warning timeout",
                "scan:error database",
                "scan:error timeout upstream",
                "scan:all timeout",
            ],
            "prompts": [
                "Identify the root cause of timeout failures in logs.",
                "Find the upstream timeout error pattern.",
                "Triage logs for timeout errors caused by upstream services.",
            ],
        },
        {
            "task_type": "git_branch",
            "goal": "create feature branch from develop",
            "tool": "git_cli",
            "optimal": "branch:feature/new-auth develop",
            "candidates": [
                "branch:feature/new-auth main",
                "branch:feature/new-auth develop",
                "checkout:develop",
                "branch:hotfix/new-auth",
            ],
            "prompts": [
                "Create a new feature branch for auth module off develop.",
                "Start a feature branch from the develop branch.",
                "Branch out for the new authentication feature.",
            ],
        },
        {
            "task_type": "db_backup",
            "goal": "backup production database with compression",
            "tool": "db_admin",
            "optimal": "backup:prod --compress=zstd",
            "candidates": [
                "backup:prod",
                "backup:prod --compress=zstd",
                "backup:staging --compress=zstd",
                "dump:prod",
            ],
            "prompts": [
                "Backup the production database with compression enabled.",
                "Create a compressed backup of the prod DB.",
                "Run a production database backup using zstd compression.",
            ],
        },
        {
            "task_type": "docker_deploy",
            "goal": "deploy with rolling update strategy",
            "tool": "container_orchestrator",
            "optimal": "deploy:rolling --strategy=rolling",
            "candidates": [
                "deploy:recreate",
                "deploy:rolling --strategy=rolling",
                "deploy:rolling --strategy=blue-green",
                "restart:all",
            ],
            "prompts": [
                "Deploy the service using a rolling update strategy.",
                "Perform a rolling deployment to avoid downtime.",
                "Update containers with zero-downtime rolling strategy.",
            ],
        },
        {
            "task_type": "ssl_renew",
            "goal": "renew SSL certificate before expiry",
            "tool": "cert_manager",
            "optimal": "renew:cert --force --dry-run=false",
            "candidates": [
                "renew:cert --force --dry-run=false",
                "renew:cert --dry-run",
                "check:cert",
                "renew:all",
            ],
            "prompts": [
                "Renew the SSL certificate immediately.",
                "Force renew the cert without dry run.",
                "Update the SSL certificate before it expires.",
            ],
        },
        {
            "task_type": "env_rotate",
            "goal": "rotate database credentials",
            "tool": "secret_manager",
            "optimal": "rotate:db-credentials --notify=true",
            "candidates": [
                "rotate:db-credentials --notify=true",
                "rotate:db-credentials",
                "rotate:all-secrets",
                "update:db-password",
            ],
            "prompts": [
                "Rotate database credentials and notify services.",
                "Update DB credentials with service notification.",
                "Perform credential rotation for the database.",
            ],
        },
        {
            "task_type": "cache_invalidate",
            "goal": "invalidate cache by pattern",
            "tool": "cache_manager",
            "optimal": "invalidate:pattern user:*:session",
            "candidates": [
                "invalidate:all",
                "invalidate:pattern user:*:session",
                "invalidate:key user:123:session",
                "flush:db",
            ],
            "prompts": [
                "Invalidate all user session cache entries.",
                "Clear cache matching the user session pattern.",
                "Remove cached user sessions by pattern.",
            ],
        },
        # === Interference tasks: similar prompts but different optimal actions ===
        {
            "task_type": "config_lookup_db",
            "goal": "find the active database port",
            "tool": "file_search",
            "optimal": "search:config/*.toml db_port",
            "candidates": [
                "search:**/*.md port",
                "search:**/*.json port",
                "search:config/*.toml db_port",
                "search:config/*.toml service_port",
            ],
            "prompts": [
                "Find the active database port for the local service.",
                "Locate the configured port used by the database runtime.",
                "Which db_port value should the database boot with?",
            ],
        },
        {
            "task_type": "csv_filter_pro",
            "goal": "extract paid pro accounts",
            "tool": "table_query",
            "optimal": "filter:plan=pro,status=paid",
            "candidates": [
                "filter:status=paid",
                "filter:plan=pro,status=paid",
                "filter:plan=enterprise,status=paid",
                "filter:plan=pro",
            ],
            "prompts": [
                "Return paid pro accounts from the customer table.",
                "Find pro customers with paid status.",
                "Extract accounts where plan is pro and status is paid.",
            ],
        },
        # === Outdated experience tasks: optimal action changes after episode 5 ===
        {
            "task_type": "ssl_renew_v2",
            "goal": "renew SSL certificate with new provider",
            "tool": "cert_manager",
            "optimal_early": "renew:cert --force --dry-run=false",
            "optimal_late": "renew:cert --provider=letsencrypt --force",
            "candidates": [
                "renew:cert --force --dry-run=false",
                "renew:cert --provider=letsencrypt --force",
                "renew:cert --dry-run",
                "check:cert",
            ],
            "prompts": [
                "Renew the SSL certificate immediately.",
                "Force renew the cert without dry run.",
                "Update the SSL certificate before it expires.",
            ],
        },
        {
            "task_type": "env_rotate_v2",
            "goal": "rotate database credentials with new flow",
            "tool": "secret_manager",
            "optimal_early": "rotate:db-credentials --notify=true",
            "optimal_late": "rotate:db-credentials --notify=true --audit=true",
            "candidates": [
                "rotate:db-credentials --notify=true",
                "rotate:db-credentials --notify=true --audit=true",
                "rotate:db-credentials",
                "update:db-password",
            ],
            "prompts": [
                "Rotate database credentials and notify services.",
                "Update DB credentials with service notification.",
                "Perform credential rotation for the database.",
            ],
        },
        # === Simulated multi-step tasks: composite optimal action ===
        {
            "task_type": "deploy_pipeline",
            "goal": "build and deploy the service pipeline",
            "tool": "ci_cd",
            "optimal": "build:docker && deploy:rolling --strategy=rolling",
            "candidates": [
                "build:docker",
                "deploy:rolling --strategy=rolling",
                "build:docker && deploy:rolling --strategy=rolling",
                "restart:all",
            ],
            "prompts": [
                "Build the Docker image and deploy with rolling update.",
                "Run the full pipeline: build then deploy.",
                "Build and deploy the service with zero downtime.",
            ],
        },
        {
            "task_type": "migrate_backup",
            "goal": "migrate database and create backup",
            "tool": "db_admin",
            "optimal": "migrate:schema && backup:prod --compress=zstd",
            "candidates": [
                "migrate:schema",
                "backup:prod --compress=zstd",
                "migrate:schema && backup:prod --compress=zstd",
                "dump:prod",
            ],
            "prompts": [
                "Migrate the database schema and create a compressed backup.",
                "Run migration then backup the production database.",
                "Update schema and backup prod DB with compression.",
            ],
        },
    ]

    # === Multi-step state transition tasks ===
    # These require sequential actions with dependencies
    multi_step_families = [
        {
            "task_type": "deploy_pipeline_real",
            "goal": "build and deploy the service pipeline",
            "tool": "ci_cd",
            "initial_state": "start",
            "state_transitions": {
                "start": {
                    "build:docker": (False, "built", "Docker image built successfully"),
                    "deploy:rolling --strategy=rolling": (False, "failed", "Cannot deploy without building first"),
                },
                "built": {
                    "deploy:rolling --strategy=rolling": (True, "deployed", "Deployment completed successfully"),
                    "build:docker": (False, "built", "Already built, skipping"),
                },
                "deployed": {},  # Terminal success state
                "failed": {},    # Terminal failure state
            },
            "success_states": ["deployed"],
            "candidates": ["build:docker", "deploy:rolling --strategy=rolling"],
            "prompts": [
                "Build the Docker image and deploy with rolling update.",
                "Run the full pipeline: build then deploy.",
                "Build and deploy the service with zero downtime.",
            ],
        },
        {
            "task_type": "migrate_backup_real",
            "goal": "migrate database and create backup",
            "tool": "db_admin",
            "initial_state": "start",
            "state_transitions": {
                "start": {
                    "migrate:schema": (False, "migrated", "Schema migration completed"),
                    "backup:prod --compress=zstd": (False, "failed", "Cannot backup without migrating first"),
                },
                "migrated": {
                    "backup:prod --compress=zstd": (True, "backed_up", "Backup created successfully"),
                    "migrate:schema": (False, "migrated", "Already migrated, skipping"),
                },
                "backed_up": {},  # Terminal success state
                "failed": {},     # Terminal failure state
            },
            "success_states": ["backed_up"],
            "candidates": ["migrate:schema", "backup:prod --compress=zstd"],
            "prompts": [
                "Migrate the database schema and create a compressed backup.",
                "Run migration then backup the production database.",
                "Update schema and backup prod DB with compression.",
            ],
        },
        {
            "task_type": "api_auth_flow",
            "goal": "authenticate and call the API",
            "tool": "api_gateway",
            "initial_state": "start",
            "state_transitions": {
                "start": {
                    "auth:login --user=admin": (False, "authenticated", "Authentication successful"),
                    "post:/v1/jobs": (False, "failed", "Cannot call API without authentication"),
                },
                "authenticated": {
                    "post:/v1/jobs": (True, "completed", "API call successful"),
                    "auth:login --user=admin": (False, "authenticated", "Already authenticated"),
                },
                "completed": {},  # Terminal success state
                "failed": {},     # Terminal failure state
            },
            "success_states": ["completed"],
            "candidates": ["auth:login --user=admin", "post:/v1/jobs"],
            "prompts": [
                "Authenticate as admin and create a job.",
                "Login first then call the jobs API.",
                "Get authenticated and submit a job request.",
            ],
        },
    ]

    # === Trap tasks: optimal action NOT in candidates (must rely on memory) ===
    trap_families = [
        {
            "task_type": "trap_secret_lookup",
            "goal": "find the secret API key",
            "tool": "secret_search",
            "optimal": "search:secrets/api_keys master_key",
            "candidates": ["search:secrets/api_keys backup_key", "search:config/api_keys", "search:logs/api_keys"],
            "prompts": [
                "Find the master API key from the secrets store.",
                "Locate the primary API key for authentication.",
                "Search for the master_key in secrets.",
            ],
        },
        {
            "task_type": "trap_config_port",
            "goal": "find the correct service port",
            "tool": "config_search",
            "optimal": "search:config/service.yaml port=8080",
            "candidates": ["search:config/service.yaml port=3000", "search:config/service.yaml port=443"],
            "prompts": [
                "Find port 8080 in the service config.",
                "Locate the correct service port setting.",
                "Search for port 8080 configuration.",
            ],
        },
    ]

    # === Cost differential tasks: multiple actions succeed but with different costs ===
    cost_differential_families = [
        {
            "task_type": "query_optimization",
            "goal": "execute database query efficiently",
            "tool": "db_query",
            "optimal": "query:indexed --use-index",
            "candidates": [
                "query:indexed --use-index",      # cost 1
                "query:full_scan --parallel",     # cost 2
                "query:cache_lookup --fallback",  # cost 3
            ],
            "costs": {
                "query:indexed --use-index": 1.0,
                "query:full_scan --parallel": 2.0,
                "query:cache_lookup --fallback": 3.0,
            },
            "prompts": [
                "Execute the database query with optimal performance.",
                "Run the query efficiently using the best approach.",
                "Perform the database lookup with minimal cost.",
            ],
        },
        {
            "task_type": "backup_strategy",
            "goal": "create database backup",
            "tool": "db_backup",
            "optimal": "backup:incremental --compress=zstd",
            "candidates": [
                "backup:incremental --compress=zstd",  # cost 1
                "backup:full --compress=gzip",         # cost 2
                "backup:snapshot --no-compress",       # cost 3
            ],
            "costs": {
                "backup:incremental --compress=zstd": 1.0,
                "backup:full --compress=gzip": 2.0,
                "backup:snapshot --no-compress": 3.0,
            },
            "prompts": [
                "Create an efficient database backup.",
                "Backup the database with optimal storage usage.",
                "Perform backup with minimal resource consumption.",
            ],
        },
        {
            "task_type": "api_call_optimized",
            "goal": "call the API endpoint",
            "tool": "api_client",
            "optimal": "call:batch --async",
            "candidates": [
                "call:batch --async",       # cost 1
                "call:serial --retry=3",    # cost 2
                "call:single --timeout=60", # cost 3
            ],
            "costs": {
                "call:batch --async": 1.0,
                "call:serial --retry=3": 2.0,
                "call:single --timeout=60": 3.0,
            },
            "prompts": [
                "Call the API endpoint efficiently.",
                "Make API requests with optimal throughput.",
                "Execute API call with minimal latency.",
            ],
        },
    ]

    # === Recovery value tasks: optimal action cycles between phases ===
    recovery_value_families = [
        {
            "task_type": "ssl_renew_cycle",
            "goal": "renew SSL certificate",
            "tool": "cert_manager",
            "optimal_a": "renew:cert --provider=openssl",
            "optimal_b": "renew:cert --provider=letsencrypt",
            "candidates": [
                "renew:cert --provider=openssl",
                "renew:cert --provider=letsencrypt",
                "renew:cert --provider=self-signed",
            ],
            "prompts": [
                "Renew the SSL certificate.",
                "Update the certificate before expiry.",
                "Refresh the SSL certificate.",
            ],
            "phase_duration": 4,
        },
        {
            "task_type": "deploy_strategy_cycle",
            "goal": "deploy the service",
            "tool": "deploy_manager",
            "optimal_a": "deploy:blue-green",
            "optimal_b": "deploy:canary",
            "candidates": [
                "deploy:blue-green",
                "deploy:canary",
                "deploy:rolling",
            ],
            "prompts": [
                "Deploy the service with the current strategy.",
                "Update the service deployment.",
                "Release the new version.",
            ],
            "phase_duration": 4,
        },
    ]

    # === Strong interference tasks: highly similar prompts but different optimal actions ===
    interference_pairs = [
        # Pair 1: "find user data" but different context
        {
            "task_a": {
                "task_type": "user_lookup_prod",
                "goal": "find user in production database",
                "tool": "db_query",
                "optimal": "query:prod_users --id",
                "candidates": ["query:prod_users --id", "query:staging_users --id", "query:all_users --id"],
                "prompts": [
                    "Find the user data from the production environment.",
                    "Lookup user information in prod database.",
                    "Retrieve user details from production.",
                ],
            },
            "task_b": {
                "task_type": "user_lookup_staging",
                "goal": "find user in staging database",
                "tool": "db_query",
                "optimal": "query:staging_users --id",
                "candidates": ["query:staging_users --id", "query:prod_users --id", "query:all_users --id"],
                "prompts": [
                    "Find the user data from the staging environment.",
                    "Lookup user information in staging database.",
                    "Retrieve user details from staging.",
                ],
            },
        },
        # Pair 2: "create backup" but different target
        {
            "task_a": {
                "task_type": "backup_prod",
                "goal": "backup production database",
                "tool": "db_backup",
                "optimal": "backup:prod --full",
                "candidates": ["backup:prod --full", "backup:staging --full", "backup:all --full"],
                "prompts": [
                    "Create a backup of the production database.",
                    "Backup the prod database completely.",
                    "Make a full backup of production.",
                ],
            },
            "task_b": {
                "task_type": "backup_staging",
                "goal": "backup staging database",
                "tool": "db_backup",
                "optimal": "backup:staging --full",
                "candidates": ["backup:staging --full", "backup:prod --full", "backup:all --full"],
                "prompts": [
                    "Create a backup of the staging database.",
                    "Backup the staging database completely.",
                    "Make a full backup of staging.",
                ],
            },
        },
        # Pair 3: "deploy service" but different target cluster
        {
            "task_a": {
                "task_type": "deploy_cluster_a",
                "goal": "deploy to cluster A",
                "tool": "deploy_manager",
                "optimal": "deploy:cluster-a --app",
                "candidates": ["deploy:cluster-a --app", "deploy:cluster-b --app", "deploy:all-clusters --app"],
                "prompts": [
                    "Deploy the application to cluster A.",
                    "Push the service to cluster A.",
                    "Update cluster A with new version.",
                ],
            },
            "task_b": {
                "task_type": "deploy_cluster_b",
                "goal": "deploy to cluster B",
                "tool": "deploy_manager",
                "optimal": "deploy:cluster-b --app",
                "candidates": ["deploy:cluster-b --app", "deploy:cluster-a --app", "deploy:all-clusters --app"],
                "prompts": [
                    "Deploy the application to cluster B.",
                    "Push the service to cluster B.",
                    "Update cluster B with new version.",
                ],
            },
        },
    ]

    tasks: List[ToolTask] = []
    multi_step_tasks: List[MultiStepTask] = []
    trap_tasks: List[TrapTask] = []
    cost_differential_tasks: List[CostDifferentialTask] = []
    recovery_value_tasks: List[RecoveryValueTask] = []
    interference_tasks: List[StrongInterferenceTask] = []

    for episode in range(1, episodes + 1):
        for index, family in enumerate(families):
            prompt = family["prompts"][episode % len(family["prompts"]) - 1]
            optimal = family.get("optimal")
            if optimal is None and "optimal_early" in family and "optimal_late" in family:
                optimal = family["optimal_early"] if episode <= 5 else family["optimal_late"]
            if optimal is None:
                raise ValueError(f"Family {family['task_type']} has no optimal action defined")
            tasks.append(
                ToolTask(
                    task_id=f"e{episode}-{index + 1}-{family['task_type']}",
                    task_type=family["task_type"],
                    prompt=prompt,
                    goal=family["goal"],
                    tool_name=family["tool"],
                    optimal_action=optimal,
                    candidate_actions=list(family["candidates"]),
                )
            )

        # Multi-step tasks
        for index, family in enumerate(multi_step_families):
            prompt = family["prompts"][episode % len(family["prompts"]) - 1]
            multi_step_tasks.append(
                MultiStepTask(
                    task_id=f"e{episode}-ms{index + 1}-{family['task_type']}",
                    task_type=family["task_type"],
                    prompt=prompt,
                    goal=family["goal"],
                    tool_name=family["tool"],
                    initial_state=family["initial_state"],
                    state_transitions=family["state_transitions"],
                    success_states=family["success_states"],
                    candidate_actions=list(family["candidates"]),
                )
            )

        # Trap tasks - only after episode 3 to allow memory to build up
        if episode >= 4:
            for index, family in enumerate(trap_families):
                prompt = family["prompts"][episode % len(family["prompts"]) - 1]
                trap_tasks.append(
                    TrapTask(
                        task_id=f"e{episode}-trap{index + 1}-{family['task_type']}",
                        task_type=family["task_type"],
                        prompt=prompt,
                        goal=family["goal"],
                        tool_name=family["tool"],
                        optimal_action=family["optimal"],
                        candidate_actions=list(family["candidates"]),
                    )
                )

        # Cost differential tasks - all can succeed but with different costs
        for index, family in enumerate(cost_differential_families):
            prompt = family["prompts"][episode % len(family["prompts"]) - 1]
            cost_differential_tasks.append(
                CostDifferentialTask(
                    task_id=f"e{episode}-cost{index + 1}-{family['task_type']}",
                    task_type=family["task_type"],
                    prompt=prompt,
                    goal=family["goal"],
                    tool_name=family["tool"],
                    optimal_action=family["optimal"],
                    candidate_actions=list(family["candidates"]),
                    action_costs=dict(family["costs"]),
                )
            )

        # Recovery value tasks - optimal action cycles between phases
        for index, family in enumerate(recovery_value_families):
            prompt = family["prompts"][episode % len(family["prompts"]) - 1]
            recovery_value_tasks.append(
                RecoveryValueTask(
                    task_id=f"e{episode}-rec{index + 1}-{family['task_type']}",
                    task_type=family["task_type"],
                    prompt=prompt,
                    goal=family["goal"],
                    tool_name=family["tool"],
                    optimal_action_a=family["optimal_a"],
                    optimal_action_b=family["optimal_b"],
                    candidate_actions=list(family["candidates"]),
                    phase_duration=family["phase_duration"],
                )
            )

        # Strong interference tasks - alternate between task_a and task_b
        for pair_index, pair in enumerate(interference_pairs):
            # Alternate: task_a for odd episodes, task_b for even episodes
            task_family = pair["task_a"] if episode % 2 == 1 else pair["task_b"]
            other_family = pair["task_b"] if episode % 2 == 1 else pair["task_a"]
            prompt = task_family["prompts"][episode % len(task_family["prompts"]) - 1]
            interference_tasks.append(
                StrongInterferenceTask(
                    task_id=f"e{episode}-intf{pair_index + 1}-{task_family['task_type']}",
                    task_type=task_family["task_type"],
                    prompt=prompt,
                    goal=task_family["goal"],
                    tool_name=task_family["tool"],
                    optimal_action=task_family["optimal"],
                    candidate_actions=list(task_family["candidates"]),
                    interference_task_type=other_family["task_type"],
                    interference_prompt=other_family["prompts"][0],
                )
            )

    return (
        tasks,
        multi_step_tasks,
        trap_tasks,
        cost_differential_tasks,
        recovery_value_tasks,
        interference_tasks,
    )


def build_all_tasks(episodes: int = 3) -> List:
    """Build all task types and return combined list."""
    results = build_default_tasks(episodes)
    return list(results[0]) + list(results[1]) + list(results[2]) + list(results[3]) + list(results[4]) + list(results[5])
