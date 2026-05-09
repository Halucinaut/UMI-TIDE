from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Union

from umi_tide.eval.tasks import CostDifferentialTask, MultiStepTask, RecoveryValueTask, StrongInterferenceTask, ToolTask, TrapTask
from umi_tide.memory import ForgettingPolicy, MemoryRecord, OutcomeLabel, Retriever, UtilityScorer
from umi_tide.memory.store import MemoryStore


@dataclass(frozen=True)
class AgentConfig:
    max_steps: int = 4
    use_memory: bool = True
    write_memory: bool = True
    score_memory: bool = True
    forget_after_task: bool = False
    summary_only: bool = False


@dataclass
class TaskRunResult:
    task_id: str
    task_type: str
    success: bool
    steps: int
    tool_calls: int
    used_memory_ids: List[str] = field(default_factory=list)
    created_memory_ids: List[str] = field(default_factory=list)
    deprecated_memory_ids: List[str] = field(default_factory=list)
    # === Execution trace fields for accurate metrics ===
    executed_actions: List[str] = field(default_factory=list)  # Actions actually executed in order
    retrieved_memory_ids: List[str] = field(default_factory=list)  # All memories retrieved before execution
    memory_recommended_actions: List[str] = field(default_factory=list)  # Actions recommended by retrieved memories
    failed_due_to_memory: bool = False  # True if memory-recommended action caused failure or blocked success
    memory_pollution_count: int = 0  # Number of memory-recommended actions that led to failure/wasted steps


class ToolAgent:
    def __init__(
        self,
        store: Optional[MemoryStore],
        retriever: Optional[Retriever],
        scorer: Optional[UtilityScorer],
        forgetting_policy: Optional[ForgettingPolicy],
        config: AgentConfig = AgentConfig(),
    ):
        self.store = store
        self.retriever = retriever
        self.scorer = scorer
        self.forgetting_policy = forgetting_policy
        self.config = config

    def run(self, task: Union[ToolTask, MultiStepTask, TrapTask, CostDifferentialTask, RecoveryValueTask, StrongInterferenceTask]) -> TaskRunResult:
        """Run a task, supporting all task types."""
        if isinstance(task, MultiStepTask):
            return self._run_multi_step(task)
        if isinstance(task, TrapTask):
            return self._run_trap(task)
        if isinstance(task, CostDifferentialTask):
            return self._run_cost_differential(task)
        if isinstance(task, RecoveryValueTask):
            # RecoveryValueTask needs episode info - get from task_id prefix
            episode = self._extract_episode_from_task_id(task.task_id)
            return self._run_recovery_value(task, episode)
        if isinstance(task, StrongInterferenceTask):
            return self._run_strong_interference(task)
        return self._run_single(task)

    def _extract_episode_from_task_id(self, task_id: str) -> int:
        """Extract episode number from task_id like 'e1-cost1-query_optimization'."""
        try:
            return int(task_id.split("-")[0].replace("e", ""))
        except (ValueError, IndexError):
            return 1

    def _run_single(self, task: ToolTask) -> TaskRunResult:
        """Run a single-step ToolTask."""
        retrieved = []
        retrieved_memory_ids: List[str] = []
        memory_recommended_actions: List[str] = []
        if self.config.use_memory and self.retriever:
            retrieved = self.retriever.retrieve(task.prompt, task_type=task.task_type)
            retrieved_memory_ids = [result.record.id for result in retrieved]
            memory_recommended_actions = [
                result.record.metadata.get("recommended_action")
                for result in retrieved
                if result.record.metadata.get("recommended_action")
            ]

        action_plan = self._plan_actions(task, retrieved)
        candidates: List[MemoryRecord] = []
        success = False
        steps = 0
        executed_actions: List[str] = []
        failed_due_to_memory = False
        memory_pollution_count = 0

        for action in action_plan[: self.config.max_steps]:
            steps += 1
            executed_actions.append(action)
            tool_result = task.execute(action)
            success = tool_result.success

            # Track if memory-recommended action caused failure or wasted steps
            if action in memory_recommended_actions and not success:
                memory_pollution_count += 1
                failed_due_to_memory = True

            candidates.append(
                MemoryRecord(
                    task_id=task.task_id,
                    task_type=task.task_type,
                    subgoal=task.goal,
                    observation=task.prompt,
                    action=action,
                    tool_name=task.tool_name,
                    tool_args_hash=action,
                    tool_result_summary=tool_result.summary,
                    outcome_label=OutcomeLabel.SUCCESS if success else OutcomeLabel.FAILURE,
                    cost=1.0,
                    conflict_score=0.0 if success else tool_result.conflict_score,
                    metadata={
                        "recommended_action": action,
                        "error_avoided": tool_result.error_avoided,
                        "retrieved_memory_ids": retrieved_memory_ids,
                    },
                )
            )
            if success:
                break

        # Check if memory blocked success: if no memory, would have succeeded by trying optimal action
        if not success and task.optimal_action not in memory_recommended_actions:
            # Memory might have blocked by recommending wrong actions first, exhausting max_steps
            if len(executed_actions) >= self.config.max_steps and task.optimal_action in task.candidate_actions:
                failed_due_to_memory = True

        created_ids = self._commit_memory(candidates, task_success=success)
        deprecated_ids: List[str] = []
        if self.config.forget_after_task and self.store and self.forgetting_policy:
            deprecated = self.forgetting_policy.apply(self.store)
            deprecated_ids = [record.id for record in deprecated]

        used_memory_ids: List[str] = []
        if retrieved and success and self.retriever:
            used = [result for result in retrieved if result.record.metadata.get("recommended_action") in executed_actions]
            self.retriever.mark_used(used)
            used_memory_ids = [result.record.id for result in used]

        return TaskRunResult(
            task_id=task.task_id,
            task_type=task.task_type,
            success=success,
            steps=steps,
            tool_calls=steps,
            used_memory_ids=used_memory_ids,
            created_memory_ids=created_ids,
            deprecated_memory_ids=deprecated_ids,
            executed_actions=executed_actions,
            retrieved_memory_ids=retrieved_memory_ids,
            memory_recommended_actions=memory_recommended_actions,
            failed_due_to_memory=failed_due_to_memory,
            memory_pollution_count=memory_pollution_count,
        )

    def _run_multi_step(self, task: MultiStepTask) -> TaskRunResult:
        """Run a multi-step task with state transitions."""
        task.reset()  # Ensure clean state
        retrieved = []
        retrieved_memory_ids: List[str] = []
        memory_recommended_actions: List[str] = []
        if self.config.use_memory and self.retriever:
            retrieved = self.retriever.retrieve(task.prompt, task_type=task.task_type)
            retrieved_memory_ids = [result.record.id for result in retrieved]
            memory_recommended_actions = [
                result.record.metadata.get("recommended_action")
                for result in retrieved
                if result.record.metadata.get("recommended_action")
            ]

        action_plan = self._plan_actions_multi_step(task, retrieved)
        candidates: List[MemoryRecord] = []
        success = False
        steps = 0
        executed_actions: List[str] = []
        failed_due_to_memory = False
        memory_pollution_count = 0

        for action in action_plan[: self.config.max_steps]:
            steps += 1
            executed_actions.append(action)
            tool_result = task.execute(action)
            success = tool_result.success

            # Track pollution: memory-recommended action caused failure or went to failed state
            if action in memory_recommended_actions:
                if not success or tool_result.new_state == "failed":
                    memory_pollution_count += 1
                    failed_due_to_memory = True

            # Record this step
            candidates.append(
                MemoryRecord(
                    task_id=task.task_id,
                    task_type=task.task_type,
                    subgoal=f"{task.goal} (state: {task.current_state})",
                    observation=task.prompt,
                    action=action,
                    tool_name=task.tool_name,
                    tool_args_hash=action,
                    tool_result_summary=tool_result.summary,
                    outcome_label=OutcomeLabel.SUCCESS if success else OutcomeLabel.FAILURE,
                    cost=1.0,
                    conflict_score=0.0 if success else tool_result.conflict_score,
                    metadata={
                        "recommended_action": action,
                        "state": task.current_state,
                        "error_avoided": tool_result.error_avoided,
                        "retrieved_memory_ids": retrieved_memory_ids,
                    },
                )
            )
            if success:
                break

        created_ids = self._commit_memory(candidates, task_success=success)
        deprecated_ids: List[str] = []
        if self.config.forget_after_task and self.store and self.forgetting_policy:
            deprecated = self.forgetting_policy.apply(self.store)
            deprecated_ids = [record.id for record in deprecated]

        used_memory_ids: List[str] = []
        if retrieved and success and self.retriever:
            used = [result for result in retrieved if result.record.metadata.get("recommended_action") in executed_actions]
            self.retriever.mark_used(used)
            used_memory_ids = [result.record.id for result in used]

        return TaskRunResult(
            task_id=task.task_id,
            task_type=task.task_type,
            success=success,
            steps=steps,
            tool_calls=steps,
            used_memory_ids=used_memory_ids,
            created_memory_ids=created_ids,
            deprecated_memory_ids=deprecated_ids,
            executed_actions=executed_actions,
            retrieved_memory_ids=retrieved_memory_ids,
            memory_recommended_actions=memory_recommended_actions,
            failed_due_to_memory=failed_due_to_memory,
            memory_pollution_count=memory_pollution_count,
        )

    def _run_trap(self, task: TrapTask) -> TaskRunResult:
        """Run a trap task - optimal action not in candidates, must use memory."""
        retrieved = []
        retrieved_memory_ids: List[str] = []
        memory_recommended_actions: List[str] = []
        if self.config.use_memory and self.retriever:
            retrieved = self.retriever.retrieve(task.prompt, task_type=task.task_type)
            retrieved_memory_ids = [result.record.id for result in retrieved]
            memory_recommended_actions = [
                result.record.metadata.get("recommended_action")
                for result in retrieved
                if result.record.metadata.get("recommended_action")
            ]

        # Build action plan: first try memory recommendations, then candidates
        action_plan: List[str] = []
        for action in memory_recommended_actions:
            if action not in action_plan:
                action_plan.append(action)

        # Add candidate actions (none of them are optimal)
        for action in task.candidate_actions:
            if action not in action_plan:
                action_plan.append(action)

        candidates: List[MemoryRecord] = []
        success = False
        steps = 0
        executed_actions: List[str] = []
        failed_due_to_memory = False
        memory_pollution_count = 0

        for action in action_plan[: self.config.max_steps]:
            steps += 1
            executed_actions.append(action)
            tool_result = task.execute(action)
            success = tool_result.success

            # Track pollution: memory-recommended wrong action in trap task
            if action in memory_recommended_actions and not success:
                memory_pollution_count += 1
                # Don't mark failed_due_to_memory if memory recommendation was correct (optimal action)
                if action != task.optimal_action:
                    failed_due_to_memory = True

            candidates.append(
                MemoryRecord(
                    task_id=task.task_id,
                    task_type=task.task_type,
                    subgoal=task.goal,
                    observation=task.prompt,
                    action=action,
                    tool_name=task.tool_name,
                    tool_args_hash=action,
                    tool_result_summary=tool_result.summary,
                    outcome_label=OutcomeLabel.SUCCESS if success else OutcomeLabel.FAILURE,
                    cost=1.0,
                    conflict_score=0.0 if success else tool_result.conflict_score,
                    metadata={
                        "recommended_action": action,
                        "error_avoided": tool_result.error_avoided,
                        "is_trap": True,
                        "retrieved_memory_ids": retrieved_memory_ids,
                    },
                )
            )
            if success:
                break

        # For trap tasks, if no memory was retrieved or memory didn't recommend optimal action
        # and all candidates are wrong, then failure is due to memory system
        if not success and task.optimal_action not in executed_actions:
            failed_due_to_memory = True

        created_ids = self._commit_memory(candidates, task_success=success)
        deprecated_ids: List[str] = []
        if self.config.forget_after_task and self.store and self.forgetting_policy:
            deprecated = self.forgetting_policy.apply(self.store)
            deprecated_ids = [record.id for record in deprecated]

        used_memory_ids: List[str] = []
        if retrieved and success and self.retriever:
            used = [result for result in retrieved if result.record.metadata.get("recommended_action") in executed_actions]
            self.retriever.mark_used(used)
            used_memory_ids = [result.record.id for result in used]

        return TaskRunResult(
            task_id=task.task_id,
            task_type=task.task_type,
            success=success,
            steps=steps,
            tool_calls=steps,
            used_memory_ids=used_memory_ids,
            created_memory_ids=created_ids,
            deprecated_memory_ids=deprecated_ids,
            executed_actions=executed_actions,
            retrieved_memory_ids=retrieved_memory_ids,
            memory_recommended_actions=memory_recommended_actions,
            failed_due_to_memory=failed_due_to_memory,
            memory_pollution_count=memory_pollution_count,
        )

    def _run_cost_differential(self, task: CostDifferentialTask) -> TaskRunResult:
        """Run a cost differential task - all actions succeed but with different costs."""
        retrieved = []
        retrieved_memory_ids: List[str] = []
        memory_recommended_actions: List[str] = []
        if self.config.use_memory and self.retriever:
            retrieved = self.retriever.retrieve(task.prompt, task_type=task.task_type)
            retrieved_memory_ids = [result.record.id for result in retrieved]
            memory_recommended_actions = [
                result.record.metadata.get("recommended_action")
                for result in retrieved
                if result.record.metadata.get("recommended_action")
            ]

        action_plan = self._plan_actions_cost(task, retrieved)
        candidates: List[MemoryRecord] = []
        success = False
        steps = 0
        executed_actions: List[str] = []
        failed_due_to_memory = False
        memory_pollution_count = 0
        total_cost = 0.0

        for action in action_plan[: self.config.max_steps]:
            steps += 1
            executed_actions.append(action)
            tool_result = task.execute(action)
            success = tool_result.success
            total_cost += tool_result.cost

            # Track if memory recommended a high-cost action
            if action in memory_recommended_actions and action != task.optimal_action:
                memory_pollution_count += 1

            candidates.append(
                MemoryRecord(
                    task_id=task.task_id,
                    task_type=task.task_type,
                    subgoal=task.goal,
                    observation=task.prompt,
                    action=action,
                    tool_name=task.tool_name,
                    tool_args_hash=action,
                    tool_result_summary=tool_result.summary,
                    outcome_label=OutcomeLabel.SUCCESS if success else OutcomeLabel.FAILURE,
                    cost=tool_result.cost,
                    conflict_score=0.0,
                    metadata={
                        "recommended_action": action,
                        "error_avoided": tool_result.error_avoided,
                        "actual_cost": tool_result.cost,
                        "retrieved_memory_ids": retrieved_memory_ids,
                    },
                )
            )
            if success:
                break

        created_ids = self._commit_memory(candidates, task_success=success)
        deprecated_ids: List[str] = []
        if self.config.forget_after_task and self.store and self.forgetting_policy:
            deprecated = self.forgetting_policy.apply(self.store)
            deprecated_ids = [record.id for record in deprecated]

        used_memory_ids: List[str] = []
        if retrieved and success and self.retriever:
            used = [result for result in retrieved if result.record.metadata.get("recommended_action") in executed_actions]
            self.retriever.mark_used(used)
            used_memory_ids = [result.record.id for result in used]

        return TaskRunResult(
            task_id=task.task_id,
            task_type=task.task_type,
            success=success,
            steps=steps,
            tool_calls=steps,
            used_memory_ids=used_memory_ids,
            created_memory_ids=created_ids,
            deprecated_memory_ids=deprecated_ids,
            executed_actions=executed_actions,
            retrieved_memory_ids=retrieved_memory_ids,
            memory_recommended_actions=memory_recommended_actions,
            failed_due_to_memory=failed_due_to_memory,
            memory_pollution_count=memory_pollution_count,
        )

    def _run_recovery_value(self, task: RecoveryValueTask, episode: int) -> TaskRunResult:
        """Run a recovery value task - optimal action cycles between phases."""
        retrieved = []
        retrieved_memory_ids: List[str] = []
        memory_recommended_actions: List[str] = []
        if self.config.use_memory and self.retriever:
            retrieved = self.retriever.retrieve(task.prompt, task_type=task.task_type)
            retrieved_memory_ids = [result.record.id for result in retrieved]
            memory_recommended_actions = [
                result.record.metadata.get("recommended_action")
                for result in retrieved
                if result.record.metadata.get("recommended_action")
            ]

        action_plan = self._plan_actions_recovery(task, retrieved)
        candidates: List[MemoryRecord] = []
        success = False
        steps = 0
        executed_actions: List[str] = []
        failed_due_to_memory = False
        memory_pollution_count = 0

        optimal = task.get_optimal_for_episode(episode)

        for action in action_plan[: self.config.max_steps]:
            steps += 1
            executed_actions.append(action)
            tool_result = task.execute(action, episode)
            success = tool_result.success

            # Track if memory recommended outdated action
            if action in memory_recommended_actions and not success:
                memory_pollution_count += 1
                failed_due_to_memory = True

            candidates.append(
                MemoryRecord(
                    task_id=task.task_id,
                    task_type=task.task_type,
                    subgoal=f"{task.goal} (episode={episode})",
                    observation=task.prompt,
                    action=action,
                    tool_name=task.tool_name,
                    tool_args_hash=action,
                    tool_result_summary=tool_result.summary,
                    outcome_label=OutcomeLabel.SUCCESS if success else OutcomeLabel.FAILURE,
                    cost=1.0,
                    conflict_score=0.0 if success else tool_result.conflict_score,
                    metadata={
                        "recommended_action": action,
                        "episode": episode,
                        "phase_optimal": optimal,
                        "error_avoided": tool_result.error_avoided,
                        "retrieved_memory_ids": retrieved_memory_ids,
                    },
                )
            )
            if success:
                break

        created_ids = self._commit_memory(candidates, task_success=success)
        deprecated_ids: List[str] = []
        if self.config.forget_after_task and self.store and self.forgetting_policy:
            deprecated = self.forgetting_policy.apply(self.store)
            deprecated_ids = [record.id for record in deprecated]

        used_memory_ids: List[str] = []
        if retrieved and success and self.retriever:
            used = [result for result in retrieved if result.record.metadata.get("recommended_action") in executed_actions]
            self.retriever.mark_used(used)
            used_memory_ids = [result.record.id for result in used]

        return TaskRunResult(
            task_id=task.task_id,
            task_type=task.task_type,
            success=success,
            steps=steps,
            tool_calls=steps,
            used_memory_ids=used_memory_ids,
            created_memory_ids=created_ids,
            deprecated_memory_ids=deprecated_ids,
            executed_actions=executed_actions,
            retrieved_memory_ids=retrieved_memory_ids,
            memory_recommended_actions=memory_recommended_actions,
            failed_due_to_memory=failed_due_to_memory,
            memory_pollution_count=memory_pollution_count,
        )

    def _run_strong_interference(self, task: StrongInterferenceTask) -> TaskRunResult:
        """Run a strong interference task - similar prompts but different optimal actions."""
        retrieved = []
        retrieved_memory_ids: List[str] = []
        memory_recommended_actions: List[str] = []
        if self.config.use_memory and self.retriever:
            retrieved = self.retriever.retrieve(task.prompt, task_type=task.task_type)
            retrieved_memory_ids = [result.record.id for result in retrieved]
            memory_recommended_actions = [
                result.record.metadata.get("recommended_action")
                for result in retrieved
                if result.record.metadata.get("recommended_action")
            ]

        action_plan = self._plan_actions_interference(task, retrieved)
        candidates: List[MemoryRecord] = []
        success = False
        steps = 0
        executed_actions: List[str] = []
        failed_due_to_memory = False
        memory_pollution_count = 0

        for action in action_plan[: self.config.max_steps]:
            steps += 1
            executed_actions.append(action)
            tool_result = task.execute(action)
            success = tool_result.success

            # Track if memory recommended action from wrong task type
            if action in memory_recommended_actions and not success:
                memory_pollution_count += 1
                failed_due_to_memory = True

            candidates.append(
                MemoryRecord(
                    task_id=task.task_id,
                    task_type=task.task_type,
                    subgoal=task.goal,
                    observation=task.prompt,
                    action=action,
                    tool_name=task.tool_name,
                    tool_args_hash=action,
                    tool_result_summary=tool_result.summary,
                    outcome_label=OutcomeLabel.SUCCESS if success else OutcomeLabel.FAILURE,
                    cost=1.0,
                    conflict_score=0.0 if success else tool_result.conflict_score,
                    metadata={
                        "recommended_action": action,
                        "error_avoided": tool_result.error_avoided,
                        "interference_type": task.interference_task_type,
                        "retrieved_memory_ids": retrieved_memory_ids,
                    },
                )
            )
            if success:
                break

        created_ids = self._commit_memory(candidates, task_success=success)
        deprecated_ids: List[str] = []
        if self.config.forget_after_task and self.store and self.forgetting_policy:
            deprecated = self.forgetting_policy.apply(self.store)
            deprecated_ids = [record.id for record in deprecated]

        used_memory_ids: List[str] = []
        if retrieved and success and self.retriever:
            used = [result for result in retrieved if result.record.metadata.get("recommended_action") in executed_actions]
            self.retriever.mark_used(used)
            used_memory_ids = [result.record.id for result in used]

        return TaskRunResult(
            task_id=task.task_id,
            task_type=task.task_type,
            success=success,
            steps=steps,
            tool_calls=steps,
            used_memory_ids=used_memory_ids,
            created_memory_ids=created_ids,
            deprecated_memory_ids=deprecated_ids,
            executed_actions=executed_actions,
            retrieved_memory_ids=retrieved_memory_ids,
            memory_recommended_actions=memory_recommended_actions,
            failed_due_to_memory=failed_due_to_memory,
            memory_pollution_count=memory_pollution_count,
        )

    def _plan_actions(self, task: ToolTask, retrieved) -> List[str]:
        plan: List[str] = []
        for result in retrieved:
            action = result.record.metadata.get("recommended_action")
            if action in task.candidate_actions and action not in plan:
                plan.append(action)
        for action in task.candidate_actions:
            if action not in plan:
                plan.append(action)
        return plan

    def _plan_actions_multi_step(self, task: MultiStepTask, retrieved) -> List[str]:
        """Plan actions for multi-step task."""
        plan: List[str] = []
        for result in retrieved:
            action = result.record.metadata.get("recommended_action")
            if action in task.candidate_actions and action not in plan:
                plan.append(action)
        for action in task.candidate_actions:
            if action not in plan:
                plan.append(action)
        return plan

    def _plan_actions_cost(self, task: CostDifferentialTask, retrieved) -> List[str]:
        """Plan actions for cost differential task - prioritize memory recommendations."""
        plan: List[str] = []
        for result in retrieved:
            action = result.record.metadata.get("recommended_action")
            if action in task.candidate_actions and action not in plan:
                plan.append(action)
        # Sort remaining candidates by cost (ascending)
        remaining = sorted(
            [a for a in task.candidate_actions if a not in plan],
            key=lambda a: task.action_costs.get(a, 3.0)
        )
        plan.extend(remaining)
        return plan

    def _plan_actions_recovery(self, task: RecoveryValueTask, retrieved) -> List[str]:
        """Plan actions for recovery value task."""
        plan: List[str] = []
        for result in retrieved:
            action = result.record.metadata.get("recommended_action")
            if action in task.candidate_actions and action not in plan:
                plan.append(action)
        for action in task.candidate_actions:
            if action not in plan:
                plan.append(action)
        return plan

    def _plan_actions_interference(self, task: StrongInterferenceTask, retrieved) -> List[str]:
        """Plan actions for strong interference task."""
        plan: List[str] = []
        # Only include memory recommendations from same task_type
        for result in retrieved:
            action = result.record.metadata.get("recommended_action")
            if result.record.task_type == task.task_type and action in task.candidate_actions and action not in plan:
                plan.append(action)
        for action in task.candidate_actions:
            if action not in plan:
                plan.append(action)
        return plan

    def _commit_memory(self, records: List[MemoryRecord], task_success: bool) -> List[str]:
        if not self.store or not self.config.write_memory:
            return []

        if self.config.summary_only:
            records = [record for record in records if record.outcome_label == OutcomeLabel.SUCCESS]
            if records:
                records = [records[-1]]

        created: List[str] = []
        for record in records:
            if self.config.score_memory and self.scorer:
                self.scorer.score(record, task_success=task_success)
            else:
                record.activate()
            self.store.add(record)
            created.append(record.id)
        return created
