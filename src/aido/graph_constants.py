"""Shared graph constants (TASK-0 I-09)."""

# Nodes that accept the --skip CLI flag. Both cli.py and the nodes themselves
# reference this list so changes only need to happen in one place.
SKIPPABLE_NODES: list[str] = ["verify_and_remediate_node", "convergence_node"]
