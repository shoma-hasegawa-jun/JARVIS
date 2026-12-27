"""Agent registry (spec §3.1) — who may receive which handoffs.

At M3 every agent is reached through `file_export`: JARVIS writes a bounded
work order to disk and the owner runs the supervised CLI. No agent is
called programmatically, so no subscription is used as a runtime API.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Tools an agent may be allowed to use inside a handoff. Anything else is refused.
KNOWN_TOOLS = frozenset({"read_repo", "edit_repo", "run_tests", "read_handoff_inputs"})

# Every envelope must deny these, whatever the agent or task.
MANDATORY_DENIED = frozenset({
    "external_publish", "send_message", "purchase", "payment", "delete_vault", "read_full_vault",
    "network_expose", "install_software", "change_policy", "change_billing", "use_credentials",
    "device_actuate", "enable_microphone", "enable_camera",
})


@dataclass(frozen=True)
class AgentProfile:
    agent_id: str
    display_name: str
    kind: str                      # supervised_cli | human_in_loop | runtime_api
    channel: str                   # file_export | disabled
    owner_allowed: bool
    allowed_sensitivity: frozenset[str]
    allowed_tools: frozenset[str]
    roles: frozenset[str]
    billable: bool = False
    notes: str = ""
    quota: str = "unknown"         # never invented; observed values only
    extra: dict[str, str] = field(default_factory=dict)


_SUPERVISED_TOOLS = frozenset({"read_repo", "edit_repo", "run_tests", "read_handoff_inputs"})
_ROLES = frozenset({"implementation", "code_review", "architecture", "test_engineering", "research"})

DEFAULT_AGENTS: tuple[AgentProfile, ...] = (
    AgentProfile("claude_code", "Claude Code", "supervised_cli", "file_export", True,
                 frozenset({"public", "internal"}), _SUPERVISED_TOOLS, _ROLES,
                 notes="Owner-supervised coding agent; plan allowance is not a runtime API."),
    AgentProfile("codex", "Codex", "supervised_cli", "file_export", True,
                 frozenset({"public", "internal"}), _SUPERVISED_TOOLS, _ROLES,
                 notes="Owner-supervised coding agent and independent reviewer."),
    AgentProfile("gemini_cli", "Gemini CLI", "supervised_cli", "disabled", False,
                 frozenset({"public"}), frozenset({"read_repo"}), frozenset({"code_review", "research"}),
                 notes="Google AI Pro quota and data terms not yet verified."),
    AgentProfile("hermes_agent", "Hermes Agent", "supervised_cli", "disabled", False,
                 frozenset({"public"}), frozenset(), frozenset(), billable=True,
                 notes="Backing model/provider not chosen; may bill."),
    AgentProfile("muse_code", "Muse Code", "supervised_cli", "disabled", False,
                 frozenset({"public"}), frozenset(), frozenset(), notes="Availability unverified."),
    AgentProfile("muse_consumer", "Meta Muse (consumer)", "human_in_loop", "disabled", False,
                 frozenset({"public"}), frozenset(), frozenset({"research"}),
                 notes="Consumer product; no assumed programmatic API."),
)


class UnknownAgent(KeyError):
    pass


class AgentRegistry:
    def __init__(self, agents: tuple[AgentProfile, ...] = DEFAULT_AGENTS) -> None:
        self._agents = {a.agent_id: a for a in agents}

    def get(self, agent_id: str) -> AgentProfile:
        try:
            return self._agents[agent_id]
        except KeyError:
            raise UnknownAgent(agent_id) from None

    def all(self) -> list[AgentProfile]:
        return list(self._agents.values())

    def handoff_targets(self) -> list[str]:
        return sorted(a.agent_id for a in self._agents.values()
                      if a.owner_allowed and a.channel != "disabled" and not a.billable)
