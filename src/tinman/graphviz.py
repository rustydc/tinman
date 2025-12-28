"""Generate Graphviz DOT files from node graphs.

This module provides functions to visualize tinman node graphs as DOT files
that can be rendered with Graphviz.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, TextIO

from .runtime import NodeSpec

if TYPE_CHECKING:
    from .runtime import Graph


# Color scheme for subsystems
# User nodes get saturated colors, system nodes get desaturated versions
_COLORS = {
    # User (subsystem=None) - saturated blue/green
    None: {
        "cluster_fill": "#f8fbfe",
        "cluster_border": "#2874a6",
        "node_fill": "#d4e6f1",
        "node_border": "#2874a6",
        "channel_fill": "#d5f5e3",
        "channel_border": "#1e8449",
        "edge": "#34495e",
    },
    # System subsystems - desaturated blue/green
    "_default": {
        "cluster_fill": "#f5f7f9",
        "cluster_border": "#7a9cb8",
        "node_fill": "#e4eaf0",
        "node_border": "#7a9cb8",
        "channel_fill": "#e5f0e8",
        "channel_border": "#6a9a7a",
        "edge": "#8a9aa6",
    },
}


def _get_colors(subsystem: str | None) -> dict[str, str]:
    """Get color scheme for a subsystem."""
    if subsystem is None:
        return _COLORS[None]
    return _COLORS["_default"]


def generate_dot(
    specs: list[NodeSpec],
) -> str:
    """Generate a Graphviz DOT representation of a node graph.
    
    Args:
        specs: List of NodeSpec objects describing the graph.
    
    Returns:
        DOT format string that can be rendered with Graphviz.
    
    User nodes (subsystem=None) are shown in a saturated blue cluster,
    while each system subsystem gets its own cluster with desaturated colors.
    """
    # Group specs by subsystem
    specs_by_subsystem: dict[str | None, list[NodeSpec]] = {}
    for spec in specs:
        subsystem = spec.subsystem
        if subsystem not in specs_by_subsystem:
            specs_by_subsystem[subsystem] = []
        specs_by_subsystem[subsystem].append(spec)
    
    # User nodes are those without a subsystem
    user_node_names = {
        spec.name or spec.node_fn.__name__
        for spec in specs
        if spec.subsystem is None
    }
    
    lines = [
        "digraph tinman_graph {",
        "    // Graph settings",
        "    rankdir=LR;",
        "    splines=spline;",
        "    nodesep=0.6;",
        "    ranksep=1.0;",
        '    fontname="Helvetica";',
        "",
        '    node [fontname="Helvetica", fontsize=11];',
        '    edge [fontname="Helvetica", fontsize=9];',
        "",
    ]
    
    # Collect all channels and their producers/consumers
    channel_producers: dict[str, str] = {}  # channel_name -> node_name
    channel_consumers: dict[str, list[str]] = {}  # channel_name -> [node_names]
    all_channels_nodes: list[str] = []  # nodes that consume all channels
    node_to_subsystem: dict[str, str | None] = {}  # node_name -> subsystem
    
    for spec in specs:
        node_name = spec.name or spec.node_fn.__name__
        node_to_subsystem[node_name] = spec.subsystem
        
        # Track outputs (this node produces these channels)
        for _param, (channel_name, _codec) in spec.outputs.items():
            channel_producers[channel_name] = node_name
        
        # Track inputs (this node consumes these channels)
        for _param, (channel_name, _queue_size) in spec.inputs.items():
            if channel_name not in channel_consumers:
                channel_consumers[channel_name] = []
            channel_consumers[channel_name].append(node_name)
        
        # Track all_channels consumers
        if spec.all_channels_param is not None:
            all_channels_nodes.append(node_name)
    
    # Determine which channels belong to which subsystem
    # A channel belongs to a subsystem if its producer is in that subsystem
    all_channels = set(channel_producers.keys()) | set(channel_consumers.keys())
    channel_to_subsystem: dict[str, str | None] = {}
    for ch in all_channels:
        if ch in channel_producers:
            producer = channel_producers[ch]
            channel_to_subsystem[ch] = node_to_subsystem.get(producer)
        else:
            # No producer - assign to user cluster
            channel_to_subsystem[ch] = None
    
    # Generate cluster for each subsystem
    # Sort so user (None) comes first, then alphabetically
    subsystem_order = sorted(
        specs_by_subsystem.keys(),
        key=lambda s: ("" if s is None else f"z{s}")
    )
    
    for subsystem in subsystem_order:
        subsystem_specs = specs_by_subsystem[subsystem]
        colors = _get_colors(subsystem)
        
        # Cluster name and label
        if subsystem is None:
            cluster_name = "cluster_user"
            cluster_label = ""  # No label for user cluster
        else:
            cluster_name = f"cluster_{_dot_id(subsystem, '')}"
            cluster_label = subsystem
        
        lines.append(f"    // === {subsystem or 'USER'} CLUSTER ===")
        lines.append(f"    subgraph {cluster_name} {{")
        lines.append('        style=filled;')
        lines.append(f'        fillcolor="{colors["cluster_fill"]}";')
        lines.append(f'        color="{colors["cluster_border"]}";')
        lines.append("        penwidth=1.5;")
        if cluster_label:
            lines.append(f'        label="{cluster_label}";')
            lines.append('        labeljust=l;')
            lines.append('        fontsize=10;')
            lines.append(f'        fontcolor="{colors["cluster_border"]}";')
        lines.append("")
        
        # Nodes in this subsystem
        lines.append(f'        node [shape=box, style="filled,rounded", fillcolor="{colors["node_fill"]}", color="{colors["node_border"]}", penwidth=2];')
        for spec in subsystem_specs:
            node_name = spec.name or spec.node_fn.__name__
            label = node_name
            if spec.daemon:
                label += "\\n(daemon)"
            lines.append(f'        {_dot_id(node_name, "n")} [label="{label}"];')
        lines.append("")
        
        # Channels produced by this subsystem
        subsystem_channels = [ch for ch, sub in channel_to_subsystem.items() if sub == subsystem]
        if subsystem_channels:
            lines.append(f'        node [shape=ellipse, style=filled, fillcolor="{colors["channel_fill"]}", color="{colors["channel_border"]}", penwidth=1.5];')
            for channel in sorted(subsystem_channels):
                lines.append(f'        {_dot_id(channel, "c")} [label="{channel}"];')
            lines.append("")
        
        lines.append("    }")
        lines.append("")
    
    # === EDGES ===
    lines.append("    // === EDGES ===")
    
    # User node edges (solid)
    user_colors = _get_colors(None)
    lines.append(f'    edge [color="{user_colors["edge"]}", penwidth=1.5];')
    for spec in specs:
        node_name = spec.name or spec.node_fn.__name__
        if spec.subsystem is not None:
            continue
        
        # Outputs: node -> channel
        for _param, (channel_name, _codec) in spec.outputs.items():
            lines.append(f"    {_dot_id(node_name, 'n')} -> {_dot_id(channel_name, 'c')};")
        
        # Inputs: channel -> node
        for _param, (channel_name, _queue_size) in spec.inputs.items():
            lines.append(f"    {_dot_id(channel_name, 'c')} -> {_dot_id(node_name, 'n')};")
    lines.append("")
    
    # System node edges (dashed)
    system_specs = [s for s in specs if s.subsystem is not None]
    if system_specs or all_channels_nodes:
        lines.append("    // System node connections")
        system_colors = _get_colors("_system")
        lines.append(f'    edge [color="{system_colors["edge"]}", style=dashed, penwidth=1];')
        
        for spec in specs:
            node_name = spec.name or spec.node_fn.__name__
            
            # System node regular inputs/outputs
            if spec.subsystem is not None:
                for _param, (channel_name, _codec) in spec.outputs.items():
                    lines.append(f"    {_dot_id(node_name, 'n')} -> {_dot_id(channel_name, 'c')};")
                for _param, (channel_name, _queue_size) in spec.inputs.items():
                    lines.append(f"    {_dot_id(channel_name, 'c')} -> {_dot_id(node_name, 'n')};")
            
            # All-channels connections (any node can have this)
            if spec.all_channels_param is not None:
                for channel in sorted(all_channels):
                    lines.append(f"    {_dot_id(channel, 'c')} -> {_dot_id(node_name, 'n')};")
    
    lines.append("}")
    return "\n".join(lines)


def _dot_id(name: str, prefix: str = "") -> str:
    """Convert a name to a valid DOT identifier.
    
    Args:
        name: The name to convert.
        prefix: Optional prefix to distinguish nodes from channels.
    """
    # Replace problematic characters
    safe = name.replace("-", "_").replace(".", "_").replace(" ", "_")
    safe = safe.replace("[", "_").replace("]", "_").replace("(", "_").replace(")", "_")
    # If it starts with a digit, prefix with underscore
    if safe and safe[0].isdigit():
        safe = "_" + safe
    if prefix:
        safe = f"{prefix}_{safe}"
    return safe


def write_dot(
    specs: list[NodeSpec],
    output: Path | TextIO,
) -> None:
    """Write a DOT file for a node graph.
    
    Args:
        specs: List of NodeSpec objects describing the graph.
        output: Path to write to, or file-like object.
    """
    dot = generate_dot(specs)
    
    if isinstance(output, Path):
        output.write_text(dot)
    else:
        output.write(dot)


def graph_to_dot(graph: "Graph") -> str:
    """Generate Graphviz DOT representation of a Graph.
    
    Args:
        graph: The Graph to visualize.
        
    Returns:
        DOT format string that can be rendered with Graphviz.
    """
    return generate_dot(graph.specs)


def write_graph_dot(graph: "Graph", path: Path | str) -> None:
    """Write a Graph's DOT representation to a file.
    
    Args:
        graph: The Graph to visualize.
        path: Path to write the DOT file.
    """
    write_dot(graph.specs, Path(path))
