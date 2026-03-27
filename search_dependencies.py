#!/usr/bin/env python3
"""
module_dep_graph.py
-------------------
Builds a dependency graph from HPC environment module spider output, then
optionally visualises it and/or formulates a SAT / optimisation problem.

Node types
~~~~~~~~~~
  ABSTRACT    "GCC"                   – any version of a module
  CONCRETE    "GCC/12.3.0"            – one specific installable module
  VIRTUAL_OR  "OR[GCC,OpenMPI/4.1.4]" – pick exactly ONE of the children
  VIRTUAL_AND "AND[GCC/12.2.0+UCX/…]" – need ALL children (one correlated alt)

Edge types
~~~~~~~~~~
  FULFILLED_BY  abstract/virtual-OR → concrete/virtual-AND  (OR semantics)
  DEPENDS_ON    concrete/virtual-AND → abstract/virtual      (AND semantics)

Algorithm
~~~~~~~~~
  Classic BFS.  Every node is enqueued once; visited set prevents revisiting.
  Concrete nodes are expanded by querying module spider for their deps.
  Abstract nodes are expanded by querying module spider for available versions
  (filtered by any version constraint attached to that abstract node).
"""

from __future__ import annotations

import argparse
import re
import time
import subprocess
from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

# ── optional deps ────────────────────────────────────────────────────────────
try:
    import networkx as nx
    HAS_NX = True
except ImportError:
    HAS_NX = False

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

try:
    import z3
    HAS_Z3 = True
except ImportError:
    HAS_Z3 = False


# ─────────────────────────────────────────────────────────────────────────────
# Mutual-exclusion hints  (edit to reflect domain knowledge)
# Each tuple is a pair of module specs (base name OR Name/version).
# Any selected version on the left side conflicts with any selected version
# on the right side – the solver may pick at most one side entirely.
# ─────────────────────────────────────────────────────────────────────────────
MUTEX_PAIRS: list[tuple[str, str]] = [
    ("OpenMPI",  "impi"),             # MPI libraries are mutually exclusive
    # ("GCC",      "intel-compilers"),   # compiler toolchains conflict (if needed)
]


# ─────────────────────────────────────────────────────────────────────────────
# Version-match constraints  (edit to reflect domain knowledge)
# Each tuple is a pair of module base names that MUST have matching versions
# (e.g., if GCC/14.2.0 is selected, GCCcore/14.2.0 must also be selected).
# ─────────────────────────────────────────────────────────────────────────────
VERSION_MATCH_PAIRS: list[tuple[str, str]] = [
    ("GCC", "GCCcore"),  # GCC and GCCcore must use the same version
]


# ─────────────────────────────────────────────────────────────────────────────
# Implicit (name-embedded) dependency inference
#
# Many Lmod modules encode a dependency directly in their version string, e.g.
#   NVHPC/24.9-CUDA-12.6.3   → implicitly requires  CUDA/12.6.3
#   cuDNN/8.9.7.29-CUDA-12.3 → implicitly requires  CUDA/12.3
#   Clang/18.1.2-CUDA-12.3.0 → implicitly requires  CUDA/12.3.0
#
# The heuristic looks for  -BASENAME-VERSION  tokens in the version string
# where BASENAME starts with an uppercase letter and VERSION starts with a
# digit.  Set to False to disable entirely.
# ─────────────────────────────────────────────────────────────────────────────
INFER_EMBEDDED_DEPS: bool = True

# Optional allow-list: if non-empty, only these base names are considered when
# scanning for embedded dependencies.  Leave empty to accept any match.
EMBEDDED_DEP_ALLOWLIST: list[str] = [
    # "CUDA", "GCC", "OpenMPI",   # uncomment to restrict
]


# ─────────────────────────────────────────────────────────────────────────────
# Data model
# ─────────────────────────────────────────────────────────────────────────────

class NodeType(Enum):
    ABSTRACT    = auto()
    CONCRETE    = auto()
    VIRTUAL_OR  = auto()
    VIRTUAL_AND = auto()


class EdgeType(Enum):
    FULFILLED_BY = "fulfilled_by"
    DEPENDS_ON   = "depends_on"


@dataclass
class VersionConstraint:
    """
    Represents an inclusive version range.
    Versions are compared as tuples of ints (with trailing str fallback).
    """
    min_version: Optional[tuple] = None   # inclusive lower bound
    max_version: Optional[tuple] = None   # inclusive upper bound

    # ---- helpers -------------------------------------------------------
    @staticmethod
    def parse_version(s: str) -> tuple:
        parts = []
        for tok in re.split(r'[.\-]', s):
            try:
                parts.append(int(tok))
            except ValueError:
                parts.append(tok)
        return tuple(parts)

    def matches(self, version_str: str) -> bool:
        """Return True if version_str satisfies this constraint."""
        if self.min_version is None and self.max_version is None:
            return True
        try:
            v = self.parse_version(version_str)
            if self.min_version and v < self.min_version:
                return False
            if self.max_version and v > self.max_version:
                return False
            return True
        except Exception:
            return True   # if comparison fails, be permissive

    def __str__(self) -> str:
        """Human-readable constraint representation."""
        if self.min_version is None and self.max_version is None:
            return "any version"
        parts = []
        if self.min_version:
            min_str = ".".join(str(p) for p in self.min_version)
            parts.append(f">= {min_str}")
        if self.max_version:
            max_str = ".".join(str(p) for p in self.max_version)
            parts.append(f"<= {max_str}")
        return " and ".join(parts) if parts else "any version"


@dataclass
class ModuleRequirement:
    """
    Parsed from a user-supplied string like:
      "GCC"          → any version
      "GCC/12.3.0"   → exact version
      "GCC>=12,<13"  → version range (numeric major match)
    """
    name:       str
    version:    Optional[str]              = None  # set for exact-version specs
    constraint: Optional[VersionConstraint] = None  # set for range specs

    # ---- factory -------------------------------------------------------
    @classmethod
    def parse(cls, spec: str) -> ModuleRequirement:
        spec = spec.strip()

        # Exact version: "GCC/12.3.0"
        if '/' in spec:
            name, version = spec.split('/', 1)
            return cls(name=name, version=version)

        # Version range: "GCC>=12,<13"  or  "GCC>=12.3.0,<=12.9"
        range_match = re.match(
            r'^([A-Za-z][A-Za-z0-9_\-]*)((?:[><=!]+[\d][.\d]*,?)+)$', spec
        )
        if range_match:
            name = range_match.group(1)
            constraint = cls._parse_constraint(range_match.group(2))
            return cls(name=name, constraint=constraint)

        # Plain name
        return cls(name=spec)

    @staticmethod
    def _parse_constraint(s: str) -> VersionConstraint:
        vc = VersionConstraint()
        for part in s.split(','):
            m = re.match(r'([><=!]+)([\d][.\d]*)', part)
            if not m:
                continue
            op, ver = m.group(1), m.group(2)
            parsed = VersionConstraint.parse_version(ver)
            if op in ('>=',):
                vc.min_version = parsed
            elif op in ('>',):
                # strictly greater – bump the tuple by a tiny sentinel
                vc.min_version = parsed + (1,)
            elif op in ('<=',):
                vc.max_version = parsed
            elif op in ('<',):
                # strictly less – we treat it as max = parsed-1 (approximate)
                vc.max_version = parsed
            elif op in ('=', '=='):
                vc.min_version = vc.max_version = parsed
        return vc

    def __str__(self) -> str:
        if self.version:
            return f"{self.name}/{self.version}"
        if self.constraint:
            return f"{self.name}(constrained)"
        return self.name


# ─────────────────────────────────────────────────────────────────────────────
# Graph
# ─────────────────────────────────────────────────────────────────────────────

class DependencyGraph:
    """Directed graph of module dependency nodes and edges."""

    def __init__(self):
        self.nodes:     dict[str, NodeType]                = {}
        self._edges:    list[tuple[str, str, EdgeType]]    = []
        self._edge_set: set[tuple[str, str, EdgeType]]     = set()
        # Mutual-exclusion pairs stored as (spec_a, spec_b) – may be base names
        # or versioned names; resolved to concrete nodes at solve/draw time.
        self.mutex_pairs: list[tuple[str, str]]            = []
        # Version-match pairs: (base_a, base_b) must have matching versions.
        self.version_match_pairs: list[tuple[str, str]]    = []
        # Nodes added purely to satisfy implicit (name-embedded) deps that
        # violate a user version constraint.  They exist in the graph so the
        # solver can see the dependency chain, but they must NOT be selected.
        self.constrained_out: set[str]                     = set()
        # Blacklisted modules (base names or exact versions) that must never be selected.
        self.blacklist_specs: list[str]                    = []

    # ── mutation ──────────────────────────────────────────────────────────
    def add_node(self, name: str, ntype: NodeType) -> bool:
        """Add node if not already present.  Returns True if new."""
        if name not in self.nodes:
            self.nodes[name] = ntype
            return True
        return False

    def add_edge(self, src: str, dst: str, etype: EdgeType):
        key = (src, dst, etype)
        if key not in self._edge_set:
            self._edge_set.add(key)
            self._edges.append((src, dst, etype))

    # ── queries ───────────────────────────────────────────────────────────
    @property
    def edges(self) -> list[tuple[str, str, EdgeType]]:
        return self._edges

    def fulfilled_by(self, node: str) -> list[str]:
        return [t for s, t, e in self._edges
                if s == node and e == EdgeType.FULFILLED_BY]

    def depends_on(self, node: str) -> list[str]:
        return [t for s, t, e in self._edges
                if s == node and e == EdgeType.DEPENDS_ON]

    def concrete_nodes(self) -> list[str]:
        return [n for n, t in self.nodes.items() if t == NodeType.CONCRETE]

    def abstract_nodes(self) -> list[str]:
        return [n for n, t in self.nodes.items() if t == NodeType.ABSTRACT]

    def get_concrete_deps(self, module: str, selected: set[str]) -> list[str]:
        """
        Resolve the direct concrete dependencies of ``module`` that appear in
        ``selected``, following abstract/virtual intermediary nodes.
        """
        result: set[str] = set()

        def _resolve(node: str):
            ntype = self.nodes.get(node)
            if ntype == NodeType.CONCRETE:
                if node in selected and node != module:
                    result.add(node)
            elif ntype == NodeType.ABSTRACT:
                for v in self.fulfilled_by(node):
                    if v in selected:
                        result.add(v)
            elif ntype == NodeType.VIRTUAL_OR:
                for child in self.fulfilled_by(node):
                    ct = self.nodes.get(child)
                    if ct == NodeType.CONCRETE and child in selected:
                        result.add(child)
                    elif ct == NodeType.VIRTUAL_AND:
                        for and_dep in self.depends_on(child):
                            _resolve(and_dep)
            elif ntype == NodeType.VIRTUAL_AND:
                for child in self.depends_on(node):
                    _resolve(child)

        for dep in self.depends_on(module):
            _resolve(dep)

        return sorted(result)

    # ── summaries ─────────────────────────────────────────────────────────
    def print_summary(self):
        print(f"\n{'='*60}")
        print("Dependency Graph Summary")
        print(f"{'='*60}")
        print(f"Nodes : {len(self.nodes)}")
        for nt in NodeType:
            c = sum(1 for t in self.nodes.values() if t == nt)
            print(f"  {nt.name:<14} {c}")
        print(f"Edges : {len(self._edges)}")
        for et in EdgeType:
            c = sum(1 for _, _, e in self._edges if e == et)
            print(f"  {et.value:<20} {c}")

        print("\nConcrete modules:")
        for name in sorted(self.concrete_nodes()):
            deps = self.depends_on(name)
            if deps:
                print(f"  {name}")
                for d in deps:
                    print(f"    depends_on → {d}")
            else:
                print(f"  {name}  (no dependencies)")

    # ── networkx export ───────────────────────────────────────────────────
    def to_networkx(self):
        if not HAS_NX:
            raise ImportError("networkx is not installed")
        G = nx.DiGraph()
        for name, ntype in self.nodes.items():
            G.add_node(name, node_type=ntype)
        for s, t, e in self._edges:
            G.add_edge(s, t, edge_type=e)
        return G

    # ── layout helpers ────────────────────────────────────────────────────
    @staticmethod
    def _layered_layout(G) -> dict:
        """Longest-path BFS layering: roots at top, leaves deepest."""
        layers: dict[str, int] = {n: 0 for n in G.nodes()}
        for n in nx.topological_sort(G):
            for succ in G.successors(n):
                layers[succ] = max(layers[succ], layers[n] + 1)
        by_layer: dict[int, list] = {}
        for n, lv in layers.items():
            by_layer.setdefault(lv, []).append(n)
        pos: dict[str, tuple] = {}
        for lv, nodes in by_layer.items():
            nodes_s = sorted(nodes)
            count   = len(nodes_s)
            for i, n in enumerate(nodes_s):
                pos[n] = ((i - (count - 1) / 2.0) * 2.0, -lv)
        return pos

    def _compute_layout(self, G, layout: str) -> dict:
        """Return node positions for the requested layout name."""
        layout = layout.lower()
        if layout == "dot":
            try:
                return nx.nx_agraph.graphviz_layout(G, prog="dot")
            except Exception:
                print("[warn] graphviz/pygraphviz unavailable; falling back to 'layered'")
                layout = "layered"
        if layout == "layered":
            try:
                return self._layered_layout(G)
            except Exception:
                return nx.spring_layout(G, k=4, iterations=80, seed=42)
        if layout == "spring":
            return nx.spring_layout(G, k=4, iterations=80, seed=42)
        if layout == "kamada":
            return nx.kamada_kawai_layout(G)
        if layout == "spectral":
            return nx.spectral_layout(G)
        if layout == "shell":
            return nx.shell_layout(G)
        if layout == "circular":
            return nx.circular_layout(G)
        print(f"[warn] Unknown layout {layout!r}; using spring")
        return nx.spring_layout(G, k=4, iterations=80, seed=42)

    # ── mutex node resolution ─────────────────────────────────────────────
    def _resolve_mutex_nodes(self, spec: str) -> list[str]:
        """Return graph node names that match a mutex spec (base or versioned)."""
        if spec in self.nodes:
            return [spec]
        # Base name: prefer abstract node, else return all concrete with that base
        matches = [n for n in self.nodes
                   if (n == spec) or
                      ('/' in n and n.split('/')[0] == spec)]
        return matches

    def _is_blacklisted_in_graph(self, node: str) -> bool:
        """
        Check if a node is blacklisted based on stored blacklist_specs.
        Supports both base-name matching and exact version matching.
        """
        for blacklist_spec in self.blacklist_specs:
            if node == blacklist_spec:
                return True
            if '/' in node and '/' not in blacklist_spec:
                # node is versioned, blacklist_spec is base name
                base = node.split('/')[0]
                if base == blacklist_spec:
                    return True
            if '/' not in node and '/' in blacklist_spec:
                # node is base name, blacklist_spec is versioned
                base = blacklist_spec.split('/')[0]
                if node == base:
                    return True
        return False

    # ── visualisation ─────────────────────────────────────────────────────
    def visualize(self, title: str = "Module Dependency Graph",
                  output_file: Optional[str] = None,
                  layout: str = "dot"):
        if not HAS_NX or not HAS_MPL:
            print("[warn] networkx and matplotlib are required for visualisation; skipping.")
            return

        G = self.to_networkx()
        if len(G) == 0:
            print("[warn] Graph is empty – nothing to draw.")
            return

        pos = self._compute_layout(G, layout)

        fig, ax = plt.subplots(figsize=(max(14, len(G) * 1.2), 10))

        NODE_COLORS = {
            NodeType.ABSTRACT:    "#4A90D9",   # blue
            NodeType.CONCRETE:    "#5CB85C",   # green
            NodeType.VIRTUAL_OR:  "#F0AD4E",   # amber
            NodeType.VIRTUAL_AND: "#D9534F",   # red
        }
        node_color = [NODE_COLORS[self.nodes[n]] for n in G.nodes()]

        # Split edges by type for different colours
        fb_edges = [(s, t) for s, t, e in self._edges if e == EdgeType.FULFILLED_BY]
        do_edges = [(s, t) for s, t, e in self._edges if e == EdgeType.DEPENDS_ON]

        NODE_SIZE = 1800
        nx.draw_networkx_nodes(G, pos, node_color=node_color,
                               node_size=NODE_SIZE, alpha=0.92, ax=ax)
        nx.draw_networkx_labels(G, pos, font_size=6.5, font_weight="bold", ax=ax)
        nx.draw_networkx_edges(G, pos, edgelist=fb_edges, ax=ax,
                               edge_color="#2ECC71", arrows=True, arrowsize=28,
                               width=2.2, connectionstyle="arc3,rad=0.08",
                               min_source_margin=18, min_target_margin=22)
        nx.draw_networkx_edges(G, pos, edgelist=do_edges, ax=ax,
                               edge_color="#E74C3C", arrows=True, arrowsize=28,
                               width=2.2, connectionstyle="arc3,rad=0.08",
                               style="dashed",
                               min_source_margin=18, min_target_margin=22)

        # ── mutual-exclusion edges (bidirectional, purple, zigzag) ─────────
        import matplotlib.patches as mpp
        drawn_mutex: set[frozenset] = set()
        for spec_a, spec_b in self.mutex_pairs:
            nodes_a = self._resolve_mutex_nodes(spec_a)
            nodes_b = self._resolve_mutex_nodes(spec_b)
            for na in nodes_a:
                for nb in nodes_b:
                    key = frozenset({na, nb})
                    if key in drawn_mutex or na not in pos or nb not in pos:
                        continue
                    drawn_mutex.add(key)
                    xa, ya = pos[na]
                    xb, yb = pos[nb]
                    ax.annotate("",
                        xy=(xb, yb), xytext=(xa, ya),
                        arrowprops=dict(
                            arrowstyle="<|-|>",
                            color="#9B59B6",
                            lw=2.0,
                            connectionstyle="arc3,rad=0.25",
                        ),
                        xycoords="data", textcoords="data",
                    )

        legend = [
            mpatches.Patch(color="#4A90D9", label="Abstract  (any version)"),
            mpatches.Patch(color="#5CB85C", label="Concrete  (specific version)"),
            mpatches.Patch(color="#F0AD4E", label="Virtual OR  (pick one child)"),
            mpatches.Patch(color="#D9534F", label="Virtual AND (need all children)"),
            plt.Line2D([0], [0], color="#2ECC71", lw=2.2,
                       marker=">", markersize=8, label="fulfilled_by ▶"),
            plt.Line2D([0], [0], color="#E74C3C", lw=2.2, linestyle="dashed",
                       marker=">", markersize=8, label="depends_on ▶"),
            plt.Line2D([0], [0], color="#9B59B6", lw=2.0,
                       marker="|", markersize=8, label="mutually exclusive ◀▶"),
        ]
        ax.legend(handles=legend, loc="upper left", fontsize=8)
        ax.set_title(f"{title}  [layout: {layout}]", fontsize=12)
        ax.axis("off")
        plt.tight_layout()

        if output_file:
            plt.savefig(output_file, dpi=150, bbox_inches="tight")
            print(f"[info] Graph saved → {output_file}")
        else:
            plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# Module spider interface
# ─────────────────────────────────────────────────────────────────────────────

class ModuleSpider:
    """
    Wraps the `module spider` command (Lmod).

    get_versions(name)       → list of "Name/version" strings
    get_dependencies(full)   → list of alternatives, each being a list of
                               "Name/version" strings that must ALL be loaded.
                               Picking any ONE alternative satisfies the dep.
    """

    def __init__(self, module_cmd: str = "module"):
        self.module_cmd = module_cmd
        self._cache: dict[str, str] = {}

    # ── raw invocation ────────────────────────────────────────────────────
    def _run(self, arg: str) -> str:
        if arg in self._cache:
            return self._cache[arg]
        cmd = f"{self.module_cmd} spider {arg} 2>&1"
        try:
            # Use interactive shell to ensure module environment is loaded.
            # Fallback to sh if zsh/bash is not available.
            shell_cmd = f"zsh -i -c '{cmd}' 2>/dev/null || bash -i -c '{cmd}' 2>/dev/null || sh -c '{cmd}'"
            result = subprocess.run(
                shell_cmd, shell=True, text=True,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT
            )
            out = result.stdout
        except Exception as exc:
            out = f"ERROR: {exc}"
        self._cache[arg] = out
        return out

    # ── public API ────────────────────────────────────────────────────────
    def get_versions(self, module_name: str) -> list[str]:
        return self._parse_versions(module_name, self._run(module_name))

    def get_dependencies(self, full_name: str) -> list[list[str]]:
        return self._parse_dependencies(self._run(full_name))

    # ── parsers ───────────────────────────────────────────────────────────
    @staticmethod
    def _parse_versions(module_name: str, output: str) -> list[str]:
        versions = []
        # Strategy 1: lines inside "Versions:" block (English/German/etc)
        in_block = False
        for raw in output.splitlines():
            line = raw.strip()
            # Match "Versions:", "versions:", "Versionen:", "versionen:" and other variants
            if re.match(r'(versions?|versionen)\s*:', line, re.I):
                in_block = True
                continue
            if in_block:
                if not line or re.match(r'-{4,}', line) or re.match(r'\w+:', line):
                    if line:
                        in_block = False
                    continue
                # Could be "Name/ver" or indented "Name/ver1  Name/ver2"
                for tok in line.split():
                    if re.match(rf'^{re.escape(module_name)}/\S+$', tok, re.I):
                        versions.append(tok)
        # Strategy 2: fallback – any "Name/version" token anywhere
        if not versions:
            pattern = re.compile(rf'^{re.escape(module_name)}/\S+$', re.I)
            for raw in output.splitlines():
                for tok in raw.split():
                    if pattern.match(tok):
                        versions.append(tok)
        return list(dict.fromkeys(versions))  # deduplicate, preserve order

    @staticmethod
    def _parse_dependencies(output: str) -> list[list[str]]:
        """
        Parse the Lmod dependency block.  Supports English and German output.

        English trigger:
          You will need to load all module(s) on at least one of the following lines:
            ModA/v1  ModB/v2
            ModA/v3  ModB/v4

        German trigger:
          Sie müssen alle Module in einer der nachfolgenden Zeilen laden …
            ModA/v1  ModB/v2

        Returns [ ["ModA/v1","ModB/v2"], ["ModA/v3","ModB/v4"] ]
        """
        alternatives: list[list[str]] = []
        in_block = False
        for raw in output.splitlines():
            line = raw.strip()
            ll = line.lower()
            # Detect the trigger line (English / German / …)
            if not in_block:
                if (('you will need to load' in ll and 'following' in ll) or
                    ('nachfolgenden' in ll and 'laden' in ll)):
                    in_block = True
                    continue
            if in_block:
                if not line:
                    continue
                # Block ends on Help:, a dash row, or other section headers
                if (re.match(r'-{4,}', line) or
                    re.match(r'[A-Z][a-z].*:$', line) or
                    line.lower().startswith('help')):
                    in_block = False
                    continue
                mods = [tok for tok in line.split()
                        if re.match(r'[A-Za-z][A-Za-z0-9_\-+.]*(?:/\S+)?$', tok)]
                if mods:
                    alternatives.append(mods)
        return alternatives


# ─────────────────────────────────────────────────────────────────────────────
# Graph builder
# ─────────────────────────────────────────────────────────────────────────────

class GraphBuilder:
    """
    BFS-based graph builder.

    Queue entries are node names.  We track:
      _visited  – set of names already processed
      _queue    – deque of names to process
      _constraints – abstract-name → VersionConstraint (from initial reqs)
      _version_failures – dict mapping module/version → list of failure reasons
    """

    def __init__(self, spider: ModuleSpider,
                 requirements: list[ModuleRequirement],
                 verbose: bool = False,
                 blacklist_specs: list[str] = None):
        self.spider       = spider
        self.requirements = requirements
        self.verbose      = verbose
        self.graph        = DependencyGraph()
        self._visited:     set[str]               = set()
        self._queue:       deque[str]              = deque()
        self._constraints: dict[str, VersionConstraint] = {}
        self._version_failures: dict[str, list[str]] = {}  # module/version → reasons
        self.blacklist_specs = blacklist_specs or []

    def _log(self, msg: str):
        if self.verbose:
            print(f"  [dbg] {msg}")

    def _is_blacklisted(self, module_spec: str) -> bool:
        """
        Check if a module is blacklisted.
        Supports both base-name matching ("GCC") and exact version matching ("GCC/12.3.0").
        """
        for blacklist_spec in self.blacklist_specs:
            if module_spec == blacklist_spec:
                # Exact match
                return True
            if '/' in module_spec and '/' not in blacklist_spec:
                # module_spec is versioned, blacklist_spec is base name
                base = module_spec.split('/')[0]
                if base == blacklist_spec:
                    return True
            if '/' not in module_spec and '/' in blacklist_spec:
                # module_spec is base name, blacklist_spec is versioned
                base = blacklist_spec.split('/')[0]
                if module_spec == base:
                    return True
        return False

    # ── public ────────────────────────────────────────────────────────────
    def build(self) -> DependencyGraph:
        build_start_time = time.time()
        last_build_log_time = build_start_time
        self._seed_requirements()
        while self._queue:
            if time.time() - last_build_log_time > 1:
                elapsed = time.time() - build_start_time
                print(f"[info] Building graph... {len(self.graph.nodes)} nodes, "
                      f"{len(self.graph.edges)} edges (elapsed: {elapsed:.1f}s) [queue: {len(self._queue)}]")
                last_build_log_time = time.time()
            name = self._queue.popleft()
            if name in self._visited:
                continue
            self._visited.add(name)
            self._log(f"visiting {name}")
            ntype = self.graph.nodes.get(name)
            if ntype == NodeType.ABSTRACT:
                self._expand_abstract(name)
            elif ntype == NodeType.CONCRETE:
                self._expand_concrete(name)
            # VIRTUAL_OR / VIRTUAL_AND are fully built when created; no expansion.
        return self.graph

    # ── seeding ───────────────────────────────────────────────────────────
    def _seed_requirements(self):
        for req in self.requirements:
            if req.version:
                full = f"{req.name}/{req.version}"
                self.graph.add_node(full, NodeType.CONCRETE)
                self._enqueue(full)
            else:
                self.graph.add_node(req.name, NodeType.ABSTRACT)
                if req.constraint:
                    self._constraints[req.name] = req.constraint
                self._enqueue(req.name)

    # ── expansion helpers ─────────────────────────────────────────────────
    def _enqueue(self, name: str):
        if name not in self._visited:
            self._queue.append(name)

    def _expand_abstract(self, name: str):
        self._log(f"fetching versions of {name!r}")
        versions = self.spider.get_versions(name)
        if not versions:
            print(f"[warn] no versions found for abstract node {name!r}")
            return
        constraint = self._constraints.get(name)
        for full in versions:
            ver_part = full.split('/', 1)[1] if '/' in full else full
            if constraint and not constraint.matches(ver_part):
                reason = f"Version {ver_part} does not satisfy constraint {constraint}"
                self._record_version_failure(full, reason)
                self._log(f"skipping {full} (filtered by version constraint)")
                continue
            if self._is_blacklisted(full):
                reason = f"Version {ver_part} is blacklisted"
                self._record_version_failure(full, reason)
                self._log(f"skipping {full} (blacklisted)")
                self.graph.constrained_out.add(full)
                continue
            self.graph.add_node(full, NodeType.CONCRETE)
            self.graph.add_edge(name, full, EdgeType.FULFILLED_BY)
            self._enqueue(full)

    def _record_version_failure(self, full_name: str, reason: str):
        """Track a version failure with its reason."""
        if full_name not in self._version_failures:
            self._version_failures[full_name] = []
        self._version_failures[full_name].append(reason)

    # ── implicit name-embedded dep inference ─────────────────────────────
    def _extract_implicit_deps(self, full_name: str) -> list[str]:
        """
        Infer dependencies encoded in a module's version string.

        Examples
        --------
        'NVHPC/24.9-CUDA-12.6.3'      → ['CUDA/12.6.3']
        'cuDNN/8.9.7.29-CUDA-12.3.0'  → ['CUDA/12.3.0']
        'Clang/18.1.2-CUDA-12.3.0'    → ['CUDA/12.3.0']

        Pattern: ``-BASENAME-VERSION`` where BASENAME starts with an uppercase
        letter and VERSION starts with a digit.
        """
        if not INFER_EMBEDDED_DEPS or '/' not in full_name:
            return []
        _, ver_str = full_name.split('/', 1)
        deps: list[str] = []
        for m in re.finditer(
            r'-([A-Z][A-Za-z0-9+]*)-((\d[\d.]*))',
            ver_str,
        ):
            dep_base = m.group(1)
            dep_ver  = m.group(2)
            if EMBEDDED_DEP_ALLOWLIST and dep_base not in EMBEDDED_DEP_ALLOWLIST:
                continue
            deps.append(f"{dep_base}/{dep_ver}")
        return deps

    def _expand_concrete(self, name: str):
        self._log(f"fetching deps of {name!r}")
        alternatives = self.spider.get_dependencies(name)
        implicit     = self._extract_implicit_deps(name)

        if not alternatives and not implicit:
            self._log(f"no dependencies for {name!r}")
            return

        if not alternatives:
            # No spider-reported deps, but we have name-embedded ones.
            self._log(f"no spider deps for {name!r}; using {len(implicit)} implicit dep(s)")
            self._wire_implicit_deps(name, implicit)
            return

        self._log(f"{len(alternatives)} alternative(s) found for {name!r}")

        # Append any name-embedded deps that are NOT already listed by spider.
        # These are wired unconditionally – they are fixed by the module name
        # and cannot be swapped for a version that satisfies the user constraint.
        # The solver's at-most-one rule then makes the whole module unselectable
        # when its embedded dep conflicts with a user constraint.
        if implicit:
            already = {m for alt in alternatives for m in alt}
            extra = [d for d in implicit if d not in already]
            if extra:
                self._log(f"  adding {len(extra)} implicit dep(s) from name: {extra}")
                self._wire_implicit_deps(name, extra)

        if len(alternatives) == 1:
            # Single alternative → direct depends_on edges (AND semantics)
            self._wire_single_alternative(name, alternatives[0])
        else:
            # Multiple alternatives → introduce VIRTUAL_OR node,
            # then one VIRTUAL_AND node per alternative
            or_name = f"OR[{name}]"
            self.graph.add_node(or_name, NodeType.VIRTUAL_OR)
            self.graph.add_edge(name, or_name, EdgeType.DEPENDS_ON)

            for i, alt in enumerate(alternatives):
                # If ANY module in the alternative is excluded by a constraint,
                # the entire correlated alternative is invalid → drop it.
                excluded = [m for m in alt if self._is_excluded(m)]
                if excluded:
                    # Create a clear, concise reason for rejection
                    excluded_names = ", ".join(excluded)
                    reason = f"Dependency alternative {i+1} requires {excluded_names}, which violate constraints"
                    for mod in alt:
                        self._record_version_failure(mod, reason)
                    self._log(f"  alternative {i} dropped (excluded: {excluded})")
                    continue
                valid_alt = alt
                if len(valid_alt) == 1:
                    child = self._ensure_node(valid_alt[0])
                    self.graph.add_edge(or_name, child, EdgeType.FULFILLED_BY)
                    self._enqueue(child)
                else:
                    and_name = f"AND[{'|'.join(valid_alt)}]"
                    self.graph.add_node(and_name, NodeType.VIRTUAL_AND)
                    self.graph.add_edge(or_name, and_name, EdgeType.FULFILLED_BY)
                    for mod in valid_alt:
                        child = self._ensure_node(mod)
                        self.graph.add_edge(and_name, child, EdgeType.DEPENDS_ON)
                        self._enqueue(child)

    def _wire_single_alternative(self, parent: str, alt: list[str]):
        """Wire a single-alternative dependency list directly as DEPENDS_ON edges."""
        for mod in alt:
            child = self._ensure_node(mod)
            if child is None:
                continue
            self.graph.add_edge(parent, child, EdgeType.DEPENDS_ON)
            self._enqueue(child)

    def _wire_implicit_deps(self, parent: str, deps: list[str]):
        """
        Wire name-embedded (implicit) dependencies unconditionally.

        Unlike ``_wire_single_alternative``, this method does NOT filter by
        version constraints.  The dependency is baked into the module name
        and cannot be substituted.  Adding it lets the solver rule out the
        parent module when its embedded dep conflicts with user constraints.

        We intentionally do NOT add a FULFILLED_BY edge from the abstract node
        to the constrained-out concrete version: that would make it appear as a
        valid target for the user requirement.  The solver already groups every
        concrete node by base name for the at-most-one rule, so the mutual
        exclusion with the user-requested version is applied automatically.
        """
        for dep in deps:
            if '/' in dep:
                base, ver = dep.split('/', 1)
                self.graph.add_node(dep, NodeType.CONCRETE)
                # Ensure the abstract node exists (for by_base grouping in the
                # solver), but only link FULFILLED_BY when NOT constrained away.
                if base not in self.graph.nodes:
                    self.graph.add_node(base, NodeType.ABSTRACT)
                constraint = self._constraints.get(base)
                if constraint is None or constraint.matches(ver):
                    self.graph.add_edge(base, dep, EdgeType.FULFILLED_BY)
                else:
                    # Violates user constraint: keep the node for dep-chain
                    # wiring but mark it as forbidden for the solver.
                    self.graph.constrained_out.add(dep)
                    self._log(f"  implicit dep {dep!r} violates user constraint on {base!r}; marked as constrained_out")
                # Always wire the direct dep edge from parent → concrete version.
            else:
                self.graph.add_node(dep, NodeType.ABSTRACT)
            self.graph.add_edge(parent, dep, EdgeType.DEPENDS_ON)
            self._enqueue(dep)

    def _is_excluded(self, full_name: str) -> bool:
        """Check (without side-effects) whether full_name is barred by a constraint."""
        if '/' not in full_name:
            return False
        base, ver = full_name.split('/', 1)
        constraint = self._constraints.get(base)
        return constraint is not None and not constraint.matches(ver)

    def _ensure_node(self, full_name: str) -> Optional[str]:
        """
        Add a CONCRETE or ABSTRACT node for a dependency string.
        Returns the node name, or None if the node is excluded by a constraint or blacklist.
        """
        if '/' in full_name:
            base, ver = full_name.split('/', 1)
            constraint = self._constraints.get(base)
            if constraint and not constraint.matches(ver):
                reason = f"Version {ver} violates constraint {constraint}"
                self._record_version_failure(full_name, reason)
                self._log(f"globally excluding {full_name} (version constraint on {base!r})")
                return None
            if self._is_blacklisted(full_name):
                reason = f"Module is blacklisted"
                self._record_version_failure(full_name, reason)
                self._log(f"globally excluding {full_name} (blacklisted)")
                self.graph.constrained_out.add(full_name)
                return None
            self.graph.add_node(full_name, NodeType.CONCRETE)
        else:
            self.graph.add_node(full_name, NodeType.ABSTRACT)
        return full_name

    def generate_constraint_report(self) -> str:
        """
        Generate a report of which requested modules have unsatisfiable versions,
        showing all available versions and reasons they can't be used.
        """
        lines = []
        lines.append(f"\n{'='*70}")
        lines.append("Module Version Availability Report")
        lines.append(f"{'='*70}")

        # Group failures by base module name
        failures_by_base: dict[str, dict[str, set[str]]] = {}
        for full_name, reasons in self._version_failures.items():
            if '/' in full_name:
                base, version = full_name.split('/', 1)
                if base not in failures_by_base:
                    failures_by_base[base] = {}
                # Use set to deduplicate reasons
                if version not in failures_by_base[base]:
                    failures_by_base[base][version] = set()
                for reason in reasons:
                    failures_by_base[base][version].add(reason)

        # For each user requirement
        has_failed = False
        for req in self.requirements:
            base_name = req.name
            if base_name not in failures_by_base:
                # All versions available (or no restrictions)
                continue
            
            has_failed = True
            lines.append(f"\n⚠  {base_name}")
            lines.append("-" * 70)
            
            # Get all versions (both succeeded and failed)
            all_versions_str = self.spider.get_versions(base_name)
            constraint = self._constraints.get(base_name)
            
            if constraint:
                lines.append(f"  Constraint: {constraint}")
            
            lines.append(f"\n  Versions:")
            
            succeeded = []
            failed = {}
            
            for full_version in all_versions_str:
                _, ver = full_version.split('/', 1) if '/' in full_version else ('', full_version)
                if ver in failures_by_base[base_name]:
                    failed[ver] = sorted(failures_by_base[base_name][ver])
                else:
                    succeeded.append(ver)
            
            # Show succeeded versions (compatible versions)
            if succeeded:
                for ver in succeeded:
                    lines.append(f"    ✓  {ver:<20} compatible")
            
            # Show failed versions with reasons
            if failed:
                if succeeded:
                    lines.append("")  # blank line separator
                for ver in sorted(failed.keys()):
                    lines.append(f"    ✗  {ver:<20} incompatible")
                    # Show unique reasons for this version
                    reasons_for_ver = failed[ver]
                    
                    # Collect and deduplicate reasons
                    unique_reasons = []
                    for reason in sorted(reasons_for_ver):
                        # Check for dependency conflict reasons
                        if "Dependency alternative" in reason:
                            unique_reasons.append(reason)
                        # Only add generic constraint violation once per module
                        elif "violate" in reason.lower() and not any("violate" in r for r in unique_reasons):
                            if not constraint:
                                # Only show if we didn't already show constraint above
                                unique_reasons.append(reason)
                    
                    # Display reasons
                    if not unique_reasons and constraint:
                        lines.append(f"        • Fails version constraint: {constraint}")
                    else:
                        for reason in unique_reasons:
                            # Clean up the reason message
                            if "Dependency alternative" in reason:
                                lines.append(f"        • {reason}")
                            else:
                                lines.append(f"        • {reason}")
        
        if not has_failed:
            lines.append("\n  ✓ All requested modules have satisfiable versions available.")
        
        lines.append(f"\n{'='*70}")
        return "\n".join(lines)

    def generate_unsatisfied_report(self, requirements: list[ModuleRequirement],
                                   selected_set: set[str],
                                   spider: ModuleSpider) -> Optional[str]:
        """
        Generate a report of requirements that were not satisfied in the solution.
        Shows all available versions and reasons why each couldn't be used.
        """
        unsatisfied = []
        
        for req in requirements:
            base_name = req.name
            is_satisfied = False
            
            if req.version:
                # Exact version requirement
                if f"{base_name}/{req.version}" in selected_set:
                    is_satisfied = True
            else:
                # Any version of this module
                if any(m.split('/')[0] == base_name for m in selected_set if '/' in m):
                    is_satisfied = True
            
            if not is_satisfied:
                unsatisfied.append(req)
        
        if not unsatisfied:
            return None
        
        # Build a set of selected base names for conflict detection
        selected_bases = {}
        for m in selected_set:
            if '/' in m:
                base, ver = m.split('/', 1)
                selected_bases[base] = ver
        
        lines = []
        lines.append(f"\n{'='*70}")
        lines.append("Unsatisfied Requirements")
        lines.append(f"{'='*70}")
        
        for req in unsatisfied:
            base_name = req.name
            lines.append(f"\n  ✗  {base_name}")
            
            # Get all available versions
            all_versions = spider.get_versions(base_name)
            
            if not all_versions:
                lines.append(f"      (no versions available)")
                continue
            
            # Get failure reasons for each version
            lines.append(f"      ({len(all_versions)} version(s), none compatible)")
            
            for full_version in all_versions:
                _, ver = full_version.split('/', 1) if '/' in full_version else ('', full_version)
                
                reason = None
                
                # Check if this version has recorded failures during graph building
                if full_version in self._version_failures:
                    reasons = self._version_failures[full_version]
                    unique_reasons = sorted(set(reasons))
                    # Find the most informative message
                    for r in unique_reasons:
                        if "Dependency alternative" in r or "requires" in r:
                            reason = r
                            break
                    if not reason:
                        reason = unique_reasons[0] if unique_reasons else "version constraint violations"
                else:
                    # No recorded failures; check dependencies for conflicts
                    # First, try to extract embedded dependencies from version string
                    embedded_deps = self._extract_implicit_deps(full_version)
                    
                    if embedded_deps:
                        # Check if embedded deps conflict with selected versions
                        for dep in embedded_deps:
                            if '/' in dep:
                                dep_base, dep_ver = dep.split('/', 1)
                                if dep_base in selected_bases:
                                    if selected_bases[dep_base] != dep_ver:
                                        reason = f"incompatible with {dep_base}/{selected_bases[dep_base]}"
                                        break
                    
                    # If no embedded dep reason, check explicit dependencies
                    if not reason:
                        deps = spider.get_dependencies(full_version)
                        if deps:
                            # Find which dependencies conflict with what's selected
                            for alt in deps:
                                for dep in alt:
                                    if '/' in dep:
                                        dep_base, dep_ver = dep.split('/', 1)
                                        if dep_base in selected_bases and selected_bases[dep_base] != dep_ver:
                                            reason = f"incompatible with {dep_base}/{selected_bases[dep_base]}"
                                            break
                                if reason:
                                    break
                    
                    if not reason:
                        reason = "not selected by solver"
                
                # Format the output with the reason
                if reason and len(reason) > 55:
                    reason = reason[:52] + "..."
                reason_str = f" [{reason}]" if reason else ""
                lines.append(f"      ✗  {ver:20}{reason_str}")
        
        lines.append(f"\n{'='*70}")
        return "\n".join(lines)
        
        lines.append(f"\n{'='*70}")
        return "\n".join(lines)
        
        lines.append(f"\n{'='*70}")
        return "\n".join(lines)
        """
        Generate a report of which requested modules have unsatisfiable versions,
        showing all available versions and reasons they can't be used.
        """
        lines = []
        lines.append(f"\n{'='*70}")
        lines.append("Module Version Availability Report")
        lines.append(f"{'='*70}")

        # Group failures by base module name
        failures_by_base: dict[str, dict[str, set[str]]] = {}
        for full_name, reasons in self._version_failures.items():
            if '/' in full_name:
                base, version = full_name.split('/', 1)
                if base not in failures_by_base:
                    failures_by_base[base] = {}
                # Use set to deduplicate reasons
                if version not in failures_by_base[base]:
                    failures_by_base[base][version] = set()
                for reason in reasons:
                    failures_by_base[base][version].add(reason)

        # For each user requirement
        has_failed = False
        for req in self.requirements:
            base_name = req.name
            if base_name not in failures_by_base:
                # All versions available (or no restrictions)
                continue
            
            has_failed = True
            lines.append(f"\n⚠  {base_name}")
            lines.append("-" * 70)
            
            # Get all versions (both succeeded and failed)
            all_versions_str = self.spider.get_versions(base_name)
            constraint = self._constraints.get(base_name)
            
            if constraint:
                lines.append(f"  Constraint: {constraint}")
            
            lines.append(f"\n  Versions:")
            
            succeeded = []
            failed = {}
            
            for full_version in all_versions_str:
                _, ver = full_version.split('/', 1) if '/' in full_version else ('', full_version)
                if ver in failures_by_base[base_name]:
                    failed[ver] = sorted(failures_by_base[base_name][ver])
                else:
                    succeeded.append(ver)
            
            # Show succeeded versions (compatible versions)
            if succeeded:
                for ver in succeeded:
                    lines.append(f"    ✓  {ver:<20} compatible")
            
            # Show failed versions with reasons
            if failed:
                if succeeded:
                    lines.append("")  # blank line separator
                for ver in sorted(failed.keys()):
                    lines.append(f"    ✗  {ver:<20} incompatible")
                    # Show unique reasons for this version
                    reasons_for_ver = failed[ver]
                    
                    # Collect and deduplicate reasons
                    unique_reasons = []
                    for reason in sorted(reasons_for_ver):
                        # Check for dependency conflict reasons
                        if "Dependency alternative" in reason:
                            unique_reasons.append(reason)
                        # Only add generic constraint violation once per module
                        elif "violate" in reason.lower() and not any("violate" in r for r in unique_reasons):
                            if not constraint:
                                # Only show if we didn't already show constraint above
                                unique_reasons.append(reason)
                    
                    # Display reasons
                    if not unique_reasons and constraint:
                        lines.append(f"        • Fails version constraint: {constraint}")
                    else:
                        for reason in unique_reasons:
                            # Clean up the reason message
                            if "Dependency alternative" in reason:
                                lines.append(f"        • {reason}")
                            else:
                                lines.append(f"        • {reason}")
        
        if not has_failed:
            lines.append("\n  ✓ All requested modules have satisfiable versions available.")
        
        lines.append(f"\n{'='*70}")
        return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Topological load order
# ─────────────────────────────────────────────────────────────────────────────

def topological_load_order(graph: DependencyGraph,
                           selected: set[str]) -> list[str]:
    """
    Return the selected concrete modules in a valid load order
    (dependencies before dependents) via DFS post-order.
    """
    visited: set[str] = set()
    order:   list[str] = []

    def visit(node: str):
        if node in visited:
            return
        visited.add(node)
        for dep in graph.get_concrete_deps(node, selected):
            visit(dep)
        order.append(node)

    for m in sorted(selected):
        visit(m)

    return order


# ─────────────────────────────────────────────────────────────────────────────
# SAT / optimisation formulation
# ─────────────────────────────────────────────────────────────────────────────

def print_sat_formulation(graph: DependencyGraph):
    """Print a human-readable SAT/ILP formulation."""
    concrete = sorted(graph.concrete_nodes())
    abstract = sorted(graph.abstract_nodes())

    print(f"\n{'='*60}")
    print("SAT / Integer Linear Program Formulation")
    print(f"{'='*60}")
    print("Boolean variable x[m] = 1 iff module m is selected.\n")

    print(f"Variables ({len(concrete)}):")
    for n in concrete:
        print(f"  x[{n}]")

    print("\nConstraint group 1 – mutual exclusion (at most one version per name):")
    for abs_name in abstract:
        versions = graph.fulfilled_by(abs_name)
        concrete_v = [v for v in versions if graph.nodes.get(v) == NodeType.CONCRETE]
        if len(concrete_v) > 1:
            print(f"  sum({', '.join(f'x[{v}]' for v in concrete_v)}) <= 1   # {abs_name}")

    print("\nConstraint group 2 – dependency satisfaction:")
    for node in concrete:
        deps = graph.depends_on(node)
        for dep in deps:
            dtype = graph.nodes.get(dep)
            if dtype == NodeType.CONCRETE:
                print(f"  x[{node}] <= x[{dep}]   # direct dep")
            elif dtype == NodeType.ABSTRACT:
                options = graph.fulfilled_by(dep)
                if options:
                    print(f"  x[{node}] <= {' + '.join(f'x[{v}]' for v in options if v in graph.nodes)}   # {dep}")
            elif dtype == NodeType.VIRTUAL_OR:
                # OR node: at least one child must be chosen
                children = graph.fulfilled_by(dep)
                print(f"  x[{node}] <= {' + '.join(f'x[{c}]' for c in children if c in graph.nodes)}   # OR-dep")
            elif dtype == NodeType.VIRTUAL_AND:
                # AND node: all children must be chosen
                children = graph.depends_on(dep)
                for c in children:
                    print(f"  x[{node}] <= x[{c}]   # AND-dep")

    print("\nObjective (maximise target modules loaded simultaneously):")
    print("  maximise sum(x[m] for m in <target_modules>)")

def __find_cliques(graph: DependencyGraph) -> list[set[str]]:
    """Find maximal cliques of mutually exclusive modules (e.g. different versions of the same base module)."""
    cliques = []
    concrete = graph.concrete_nodes()
    working_set = concrete
    new_clique = set()
    for node in working_set:
        new_clique = set()
        new_clique.add(node)
        for other in working_set:
            if node == other:
                continue
            neighbors = 0
            for neighbor in new_clique:
                # Check if node and other are mutually exclusive (e.g. same base module)
                if '/' in neighbor and '/' in other:
                    base_neighbor = neighbor.split('/')[0]
                    base_other = other.split('/')[0]
                    if base_neighbor == base_other:
                        neighbors += 1
                        continue
                if (neighbor, other) in graph.mutex_pairs or (other, neighbor) in graph.mutex_pairs:
                    neighbors += 1
                    continue
            if neighbors == len(new_clique):
                new_clique.add(other)
        if new_clique and new_clique not in cliques and len(new_clique) > 1:
            cliques.append(new_clique)
    return cliques

def solve_with_z3(graph: DependencyGraph,
                  target_modules: list[str]) -> Optional[dict[str, bool]]:
    """
    Use z3 to find a maximum-satisfying assignment.
    Returns a dict module → bool, or None if unsatisfiable.
    score = +100 per selected target, -1 per extra transitive dep.
    """
    if not HAS_Z3:
        print("[warn] z3 not installed; cannot solve.  pip install z3-solver")
        return None

    concrete = graph.concrete_nodes()
    x = {n: z3.Bool(f"x_{n.replace('/','_').replace('.','_')}") for n in concrete}
    opt = z3.Optimize()

    # Mutual exclusion: at most one version per base module name.
    # Group *all* concrete nodes by the part before '/', covering both
    # explicitly-requested modules and transitive dependencies (e.g. GCCcore,
    # intel-compilers, impi) that were added as bare concrete nodes without an
    # abstract parent.
    by_base: dict[str, list[str]] = {}
    for n in concrete:
        base = n.split('/')[0] if '/' in n else n
        by_base.setdefault(base, []).append(n)
    for base, versions in by_base.items():
        if len(versions) > 1:
            opt.add(z3.AtMost(*[x[v] for v in versions], 1))

    # Nodes that are in the graph purely for dependency-chain wiring but
    # violate a user version constraint or are blacklisted must never be selected.
    for n in graph.constrained_out:
        if n in x:
            opt.add(x[n] == False)  # noqa: E712  (z3 needs ==, not `is`)

    # Enforce blacklist constraints: no blacklisted module may be selected
    for n in concrete:
        if graph._is_blacklisted_in_graph(n):
            if n in x:
                opt.add(x[n] == False)  # noqa: E712

    # Version-match pair constraints: both sides must select the same version.
    # E.g., "GCC" and "GCCcore" means if GCC/14.2.0 is selected, GCCcore/14.2.0
    # must also be selected (and vice-versa).
    def _expand_base_spec(spec: str) -> dict[str, str]:
        """Returns {version_str: full_module_name} for all matching concrete nodes."""
        result = {}
        for n in x:
            if n == spec:
                result[n] = n
            elif '/' in n:
                base = n.split('/')[0]
                if base == spec:
                    version = n.split('/', 1)[1]
                    result[version] = n
        return result

    for base_a, base_b in graph.version_match_pairs:
        versions_a = _expand_base_spec(base_a)
        versions_b = _expand_base_spec(base_b)
        if not versions_a or not versions_b:
            continue
        # For each version that exists in both A and B, couple them:
        # "if A/v is selected, B/v must also be selected"
        for ver, mod_a in versions_a.items():
            mod_b = versions_b.get(ver)
            if mod_b:
                # Bidirectional coupling: select A iff select B
                # (Use == for boolean equivalence instead of Iff)
                opt.add(x[mod_a] == x[mod_b])

    # Mutual-exclusion pair constraints: no version from group A and group B
    # may be selected simultaneously.
    def _expand_mutex_spec(spec: str) -> list[str]:
        if spec in x:
            return [spec]
        return [n for n in x if '/' in n and n.split('/')[0] == spec]

    for spec_a, spec_b in graph.mutex_pairs:
        group_a = _expand_mutex_spec(spec_a)
        group_b = _expand_mutex_spec(spec_b)
        if group_a and group_b:
            # At most 0 from A when any of B is selected, and vice-versa.
            # Equivalent: sum(A) + sum(B) <= 1  is too strong (we want
            # "none of A or none of B", not "at most one total").
            # Correct encoding: for each a in A, for each b in B: NOT(a AND b)
            for a in group_a:
                for b in group_b:
                    opt.add(z3.Not(z3.And(x[a], x[b])))

    # Dependency constraints
    def _add_dep_constraints(node: str):
        if node not in x:
            return
        for dep in graph.depends_on(node):
            dtype = graph.nodes.get(dep)
            if dtype == NodeType.CONCRETE and dep in x:
                opt.add(z3.Implies(x[node], x[dep]))
            elif dtype == NodeType.ABSTRACT:
                options = [v for v in graph.fulfilled_by(dep)
                           if graph.nodes.get(v) == NodeType.CONCRETE and v in x]
                if options:
                    opt.add(z3.Implies(x[node], z3.Or(*[x[o] for o in options])))
            elif dtype == NodeType.VIRTUAL_OR:
                children = graph.fulfilled_by(dep)
                # At least one child must be selected if node is selected
                leaf_options = []
                for c in children:
                    ct = graph.nodes.get(c)
                    if ct == NodeType.CONCRETE and c in x:
                        leaf_options.append(x[c])
                    elif ct == NodeType.VIRTUAL_AND:
                        # All of the AND-children must be present
                        and_children = [ch for ch in graph.depends_on(c) if ch in x]
                        if and_children:
                            leaf_options.append(z3.And(*[x[ac] for ac in and_children]))
                if leaf_options:
                    opt.add(z3.Implies(x[node], z3.Or(*leaf_options)))
            elif dtype == NodeType.VIRTUAL_AND:
                for c in graph.depends_on(dep):
                    if c in x:
                        opt.add(z3.Implies(x[node], x[c]))

    for n in concrete:
        _add_dep_constraints(n)

    # Objective: +100 per matched user-requested module, -1 per extra dep pulled in
    valid_targets = [m for m in target_modules if m in x]
    if not valid_targets:
        print("[warn] None of the target modules appear as concrete nodes.")
        return None

    target_set = set(valid_targets)
    score_terms = []
    for n, bv in x.items():
        if n in target_set:
            score_terms.append(z3.If(bv, 100, 0))
        else:
            score_terms.append(z3.If(bv, -1, 0))
    opt.maximize(z3.Sum(score_terms))

    if opt.check() == z3.sat:
        model = opt.model()
        return {n: bool(model.evaluate(x[n])) for n in concrete}
    else:
        print("[info] z3: UNSAT – no valid configuration found.")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Mock spider (for offline testing)
# ─────────────────────────────────────────────────────────────────────────────

class MockModuleSpider(ModuleSpider):
    """
    Simulates module spider output without a live HPC environment.
    Correlated alternatives are intentionally included to exercise the
    VIRTUAL_AND logic (e.g. OpenMPI needs paired GCC + UCX versions).
    """

    _VERSIONS: dict[str, list[str]] = {
        "GCC":     ["GCC/11.3.0", "GCC/12.2.0", "GCC/12.3.0", "GCC/13.1.0"],
        "GCCcore": ["GCCcore/11.3.0", "GCCcore/12.2.0", "GCCcore/12.3.0", "GCCcore/13.1.0"],
        "UCX":     ["UCX/1.12.1-GCC-11.3.0", "UCX/1.13.1-GCC-12.2.0", "UCX/1.14.0-GCC-12.3.0"],
        "OpenMPI": ["OpenMPI/4.1.4", "OpenMPI/4.1.5", "OpenMPI/5.0.1"],
        "FFTW":    ["FFTW/3.3.10-gompi-2022a", "FFTW/3.3.10-gompi-2022b"],
        "FFmpeg":  ["FFmpeg/5.1.2", "FFmpeg/6.0"],
        "x264":    ["x264/20230226"],
        "CUDA":    ["CUDA/11.8.0", "CUDA/12.1.1", "CUDA/12.3.0", "CUDA/12.4.0", "CUDA/12.6.3"],
        "cuDNN":   ["cuDNN/8.1.1.33-CUDA-11.2.1", "cuDNN/8.6.0.163-CUDA-11.8.0", 
                    "cuDNN/8.9.7.29-CUDA-12.3.0", "cuDNN/8.9.7.29-CUDA-12.4.0",
                    "cuDNN/9.7.0.66-CUDA-12.6.3", "cuDNN/9.8.0.87-CUDA-12.6.3", "cuDNN/9.8.0.87-CUDA-12.8.0"],
    }

    _DEPS: dict[str, list[list[str]]] = {
        # GCC depends on matching GCCcore (single alternative, direct)
        "GCC/11.3.0":  [["GCCcore/11.3.0"]],
        "GCC/12.2.0":  [["GCCcore/12.2.0"]],
        "GCC/12.3.0":  [["GCCcore/12.3.0"]],
        "GCC/13.1.0":  [["GCCcore/13.1.0"]],

        # UCX depends on GCCcore
        "UCX/1.12.1-GCC-11.3.0": [["GCCcore/11.3.0"]],
        "UCX/1.13.1-GCC-12.2.0": [["GCCcore/12.2.0"]],
        "UCX/1.14.0-GCC-12.3.0": [["GCCcore/12.3.0"]],

        # OpenMPI has correlated alternatives (GCC + UCX must match)
        "OpenMPI/4.1.4": [
            ["GCC/11.3.0", "UCX/1.12.1-GCC-11.3.0"],
            ["GCC/12.2.0", "UCX/1.13.1-GCC-12.2.0"],
        ],
        "OpenMPI/4.1.5": [
            ["GCC/12.2.0", "UCX/1.13.1-GCC-12.2.0"],
            ["GCC/12.3.0", "UCX/1.14.0-GCC-12.3.0"],
        ],
        "OpenMPI/5.0.1": [
            ["GCC/12.3.0", "UCX/1.14.0-GCC-12.3.0"],
        ],

        # FFTW (built with a GCC+OpenMPI toolchain)
        "FFTW/3.3.10-gompi-2022a": [
            ["GCC/11.3.0", "OpenMPI/4.1.4"],
        ],
        "FFTW/3.3.10-gompi-2022b": [
            ["GCC/12.2.0", "OpenMPI/4.1.5"],
        ],

        # FFmpeg needs GCCcore + x264
        "FFmpeg/5.1.2": [["GCCcore/12.2.0", "x264/20230226"]],
        "FFmpeg/6.0":   [["GCCcore/12.3.0", "x264/20230226"]],

        "x264/20230226": [
            ["GCCcore/12.2.0"],
            ["GCCcore/12.3.0"],
        ],

        # GCCcore has no deps
        "GCCcore/11.3.0": [],
        "GCCcore/12.2.0": [],
        "GCCcore/12.3.0": [],
        "GCCcore/13.1.0": [],

        # CUDA has no deps in this mock
        "CUDA/11.8.0": [],
        "CUDA/12.1.1": [],
        "CUDA/12.3.0": [],
        "CUDA/12.4.0": [],
        "CUDA/12.6.3": [],
        
        # cuDNN versions have CUDA deps embedded in version string
        # These have no explicit deps here, deps are inferred from version string
        "cuDNN/8.1.1.33-CUDA-11.2.1": [],
        "cuDNN/8.6.0.163-CUDA-11.8.0": [],
        "cuDNN/8.9.7.29-CUDA-12.3.0": [],
        "cuDNN/8.9.7.29-CUDA-12.4.0": [],
        "cuDNN/9.7.0.66-CUDA-12.6.3": [],
        "cuDNN/9.8.0.87-CUDA-12.6.3": [],
        "cuDNN/9.8.0.87-CUDA-12.8.0": [],
    }

    def __init__(self):
        super().__init__()   # don't call subprocess

    def get_versions(self, module_name: str) -> list[str]:
        return self._VERSIONS.get(module_name, [])

    def get_dependencies(self, full_name: str) -> list[list[str]]:
        return self._DEPS.get(full_name, [])


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        prog="module_dep_graph",
        description="Build and analyse HPC module dependency graphs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
--------
  # Real environment – analyse OpenMPI and FFTW (any version of GCC, but ≥ 12)
  %(prog)s "GCC>=12" OpenMPI FFTW

  # Exact version requirement
  %(prog)s GCC/12.3.0 OpenMPI/4.1.5

  # Offline test with built-in mock data
  %(prog)s --mock OpenMPI FFTW --verbose

  # Save graph image and show SAT formulation
  %(prog)s --mock OpenMPI FFTW --output graph.png --sat

  # Solve with z3 (maximise OpenMPI + FFTW simultaneously)
  %(prog)s --mock OpenMPI FFTW --solve OpenMPI/4.1.5 FFTW/3.3.10-gompi-2022b

  # Exclude specific modules or versions
  %(prog)s --mock OpenMPI FFTW --exclude impi --exclude "CUDA/11.8.0"
        """,
    )
    ap.add_argument("modules", nargs="+",
                    help="Module requirements.  E.g.: GCC  GCC/12.3.0  'GCC>=12,<13'  OpenMPI")
    ap.add_argument("--mock", action="store_true",
                    help="Use built-in mock data instead of real `module spider`")
    ap.add_argument("--module-cmd", default="module",
                    help="Shell command that provides `module spider` (default: module)")
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="Print BFS trace")
    ap.add_argument("--output", "-o", metavar="FILE",
                    help="Save graph image to FILE (e.g. graph.png)")
    ap.add_argument("--no-graph", action="store_true",
                    help="Skip graph visualisation entirely")
    ap.add_argument("--sat", action="store_true",
                    help="Print SAT/ILP formulation")
    ap.add_argument("--solve", nargs="*", metavar="MODULE",
                    help="Use z3 to maximise these target modules.  Requires `pip install z3-solver`.")
    ap.add_argument("--layout", default="dot",
                    choices=["dot","layered","spring","kamada","spectral","shell","circular"],
                    help="Graph layout algorithm (default: dot).")
    ap.add_argument("--mutex", nargs=2, action="append", metavar=("A", "B"),
                    default=[],
                    help="Additional mutual-exclusion pair (base name or Name/version). "
                         "May be specified multiple times.")
    ap.add_argument("--version-match", nargs=2, action="append", metavar=("A", "B"),
                    default=[],
                    help="Pair of module base names that must use matching versions. "
                         "May be specified multiple times.")
    ap.add_argument("--exclude", action="append", metavar="MODULE",
                    default=[],
                    help="Blacklist a module or version (base name or Name/version). "
                         "Blacklisted modules will never be selected and dependencies on them "
                         "will be treated as unsatisfiable. May be specified multiple times.")

    args = ap.parse_args()

    # ── parse requirements ────────────────────────────────────────────────
    requirements = []
    for spec in args.modules:
        try:
            req = ModuleRequirement.parse(spec)
            requirements.append(req)
        except Exception as e:
            print(f"[warn] Could not parse requirement {spec!r}: {e}")

    print("Requirements:")
    for req in requirements:
        print(f"  {req}")

    # ── set up spider ─────────────────────────────────────────────────────
    spider: ModuleSpider = (MockModuleSpider() if args.mock
                            else ModuleSpider(module_cmd=args.module_cmd))

    # ── build graph ───────────────────────────────────────────────────────
    print("\nBuilding dependency graph (BFS)…")
    builder = GraphBuilder(spider, requirements, verbose=args.verbose,
                          blacklist_specs=args.exclude)
    graph = builder.build()
    graph.blacklist_specs = args.exclude

    # Populate mutex pairs: hardcoded defaults + CLI overrides
    for pair in MUTEX_PAIRS:
        graph.mutex_pairs.append(pair)
    for a, b in args.mutex:
        graph.mutex_pairs.append((a, b))

    # Populate version-match pairs: hardcoded defaults + CLI overrides
    for pair in VERSION_MATCH_PAIRS:
        graph.version_match_pairs.append(pair)
    for a, b in args.version_match:
        graph.version_match_pairs.append((a, b))

    # Report excluded modules
    if args.exclude:
        print("\nBlacklisted modules:")
        for spec in args.exclude:
            print(f"  ✗ {spec}")
    
    print("\nCliques of mutually exclusive modules:")    
    cliques = __find_cliques(graph)  # (currently unused, but could be used to auto-generate mutex pairs for all versions of the same base module)
    for clique in cliques:
        print(f"  {sorted(clique)}")

    graph.print_summary()
    
    # Print constraint violation report
    print(builder.generate_constraint_report())

    # ── SAT formulation ───────────────────────────────────────────────────
    if args.sat:
        print_sat_formulation(graph)

    # ── z3 solver ─────────────────────────────────────────────────────────
    if args.solve is not None:
        targets = args.solve if args.solve else graph.concrete_nodes()
        print(f"\nSolving for targets: {targets}")
        result = solve_with_z3(graph, targets)
        if result:
            selected_set = {m for m, v in result.items() if v}
            selected     = sorted(selected_set)
            # Count how many of the user's original requirements are satisfied
            req_matched = 0
            for req in requirements:
                if req.version:
                    if f"{req.name}/{req.version}" in selected_set:
                        req_matched += 1
                else:
                    if any(m.split('/')[0] == req.name for m in selected_set if '/' in m):
                        req_matched += 1
            print(f"\nOptimal selection ({req_matched}/{len(requirements)} modules matched):")
            for m in selected:
                deps = graph.get_concrete_deps(m, selected_set)
                needed_by = sorted(
                    s for s in selected_set
                    if m in graph.get_concrete_deps(s, selected_set)
                )
                dep_str      = f" (needs: {', '.join(deps)})" if deps else ""
                needed_str   = f" [needed by: {', '.join(needed_by)}]" if needed_by else ""
                print(f"  ✓  {m}{dep_str}{needed_str}")
            unselected = sorted(m for m, v in result.items() if not v)
            if unselected and args.verbose:
                print("\nNot selected:")
                for m in unselected:
                    print(f"  ✗  {m}")
            # Score breakdown: which selected modules satisfy user requirements
            # vs which are transitive dependencies?
            requirement_match_set: set[str] = set()
            for req in requirements:
                if req.version:
                    # Exact version: only this module satisfies the requirement
                    requirement_match_set.add(f"{req.name}/{req.version}")
                else:
                    # Any version of this base name satisfies the requirement
                    for m in selected_set:
                        if '/' in m and m.split('/')[0] == req.name:
                            requirement_match_set.add(m)
            targets_sel    = [m for m in selected_set if m in requirement_match_set]
            extras_sel     = [m for m in selected_set if m not in requirement_match_set]
            bonus          = len(targets_sel) * 100
            malus          = len(extras_sel)  * 1
            total_score    = bonus - malus
            print(f"\nScore summary:")
            print(f"  User requirements fulfilled : {req_matched:>4}  ×  +100  =  +{bonus}")
            print(f"  Extra transitive deps       : {len(extras_sel):>4}  ×    -1  =  -{malus}")
            print(f"  ─────────────────────────────────────────────────")
            print(f"  Total score                 :                  {total_score:>+5}")
            
            # Show unsatisfied requirements with all available versions
            unsatisfied_report = builder.generate_unsatisfied_report(requirements, selected_set, spider)
            if unsatisfied_report:
                print(unsatisfied_report)
            
            # Topological loading order
            load_order = topological_load_order(graph, selected_set)
            print(f"\nLoading order ({len(load_order)} modules):")
            print("  " + "  ".join(load_order))

    # ── visualisation ─────────────────────────────────────────────────────
    if not args.no_graph:
        graph.visualize(output_file=args.output, layout=args.layout)


if __name__ == "__main__":
    main()