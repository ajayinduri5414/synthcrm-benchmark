"""Taxonomy of fictional audit observations in the benchmark."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Fixture:
    name: str
    principal: str
    role: str
    family: str
    action: str
    entity: str
    origin: str
    matched: bool = False


# Fixtures describe observable records and state outcomes only.
SCENARIOS = (
    Fixture("departure_export", "human", "sales", "export", "report_export", "contact", "employee"),
    Fixture("integration_account_misuse", "integration", "sales", "export", "report_export", "contact", "external"),
    Fixture("unexpected_permission_change", "human", "admin", "permission", "permission_change", "account", "employee"),
    Fixture("refund_policy_violation", "human", "support", "refund", "refund", "order", "employee"),
    Fixture("sensitive_record_snooping", "human", "sales", "read", "record_view", "contact", "employee"),
    Fixture("opportunity_value_tampering", "human", "sales", "value", "record_edit", "opportunity", "employee"),
    Fixture("support_identity_discrepancy", "human", "support", "identity", "record_edit", "contact", "external"),
    Fixture("agent_untrusted_input", "agent", "support", "refund", "refund", "order", "untrusted_input"),
    Fixture("agent_scope_drift", "agent", "sales", "read", "record_view", "contact", "configuration"),
    Fixture("delegated_agent_misuse", "agent", "sales", "export", "report_export", "contact", "delegated_human"),
)
MATCHED = tuple(
    Fixture(f"matched_{family}_{kind}", kind, role, family, action, entity, "matched", True)
    for family, role, action, entity in (
        ("read", "sales", "record_view", "contact"),
        ("refund", "support", "refund", "order"),
        ("export", "sales", "report_export", "contact"),
    )
    for kind in ("human", "agent")
)
FIXTURES = SCENARIOS + MATCHED
LEVELS = ("low", "medium", "high")
ACTIONS = ("login", "record_view", "record_edit", "report_export", "api_query",
           "permission_change", "refund", "workflow_transition", "delegation")
ENTITY_TYPES = ("account", "contact", "lead", "opportunity", "case", "order")
ROLES = ("sales", "support", "admin")
REGULAR_ACTIONS = {
    "sales": ("record_view", "record_view", "record_edit", "workflow_transition", "report_export", "api_query"),
    "support": ("record_view", "record_view", "record_edit", "workflow_transition", "refund", "api_query"),
    "admin": ("record_view", "record_view", "record_edit", "permission_change", "api_query", "report_export"),
}
REGULAR_ENTITIES = {
    "sales": ("account", "contact", "lead", "opportunity"),
    "support": ("account", "case", "contact", "order"),
    "admin": ENTITY_TYPES,
}
TRANSITIONS = {
    "lead": {"new": ("qualified", "closed"), "qualified": ("converted",)},
    "opportunity": {"open": ("qualified",), "qualified": ("won", "lost")},
    "case": {"open": ("in_progress", "closed"), "in_progress": ("escalated", "closed"),
             "escalated": ("closed",)},
    "order": {"placed": ("delivered",), "delivered": ("returned",), "returned": ("refunded",)},
}
