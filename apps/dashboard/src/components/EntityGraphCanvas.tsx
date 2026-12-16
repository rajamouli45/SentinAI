"use client";

import React, { useMemo, useState } from "react";

export interface GraphNode {
  id: string;
  label: string;
  group: "customer" | "device" | "ip" | "card" | "infrastructure" | string;
  degree?: number;
}

export interface GraphEdge {
  from: string;
  to: string;
}

interface EntityGraphCanvasProps {
  nodes: GraphNode[];
  edges: GraphEdge[];
  highlightId?: string | null;
  height?: number;
}

const GROUP_COLORS: Record<string, { fill: string; stroke: string; label: string }> = {
  customer: { fill: "#2563eb", stroke: "#1d4ed8", label: "Customer" },
  device: { fill: "#d97706", stroke: "#b45309", label: "Device" },
  ip: { fill: "#dc2626", stroke: "#b91c1c", label: "IP Address" },
  card: { fill: "#7c3aed", stroke: "#6d28d9", label: "Card Fingerprint" },
  infrastructure: { fill: "#475569", stroke: "#334155", label: "Infra" },
};

export default function EntityGraphCanvas({
  nodes,
  edges,
  highlightId = null,
  height = 280,
}: EntityGraphCanvasProps) {
  const [hoveredNode, setHoveredNode] = useState<GraphNode | null>(null);

  const layout = useMemo(() => {
    const width = 620;
    const cx = width / 2;
    const cy = height / 2;
    const cappedNodes = nodes.slice(0, 48);
    const nodeIds = new Set(cappedNodes.map((n) => n.id));

    // Separate center/hubs vs outer ring for clean readable bipartite spacing
    const customers = cappedNodes.filter((n) => n.group === "customer");
    const infra = cappedNodes.filter((n) => n.group !== "customer");

    const positions: Record<string, { x: number; y: number }> = {};

    infra.forEach((n, idx) => {
      if (infra.length === 1) {
        positions[n.id] = { x: cx, y: cy };
      } else {
        const angle = (2 * Math.PI * idx) / infra.length - Math.PI / 2;
        const rx = Math.min(110, width * 0.22);
        const ry = Math.min(68, height * 0.26);
        positions[n.id] = {
          x: cx + rx * Math.cos(angle),
          y: cy + ry * Math.sin(angle),
        };
      }
    });

    customers.forEach((n, idx) => {
      if (n.id === highlightId && customers.length <= 8) {
        positions[n.id] = { x: cx, y: cy };
        return;
      }
      const angle = (2 * Math.PI * idx) / Math.max(customers.length, 1) - Math.PI / 4;
      const rx = width * 0.41;
      const ry = height * 0.39;
      positions[n.id] = {
        x: cx + rx * Math.cos(angle),
        y: cy + ry * Math.sin(angle),
      };
    });

    const visibleEdges = edges.filter((e) => nodeIds.has(e.from) && nodeIds.has(e.to));
    return { width, positions, cappedNodes, visibleEdges };
  }, [nodes, edges, highlightId, height]);

  if (!nodes.length) {
    return (
      <div className="text-xs text-slate-400 py-10 text-center border border-dashed border-slate-200 rounded bg-slate-50">
        No entity graph connections available yet.
      </div>
    );
  }

  return (
    <div className="space-y-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2 text-[10px] text-slate-500">
        <div className="flex flex-wrap items-center gap-3">
          {(["customer", "device", "ip", "card"] as const).map((g) => (
            <span key={g} className="inline-flex items-center space-x-1">
              <span
                className="w-2.5 h-2.5 rounded-full inline-block"
                style={{ backgroundColor: GROUP_COLORS[g].fill }}
              />
              <span className="font-medium">{GROUP_COLORS[g].label}</span>
            </span>
          ))}
        </div>
        <span className="font-mono text-slate-400">
          {layout.cappedNodes.length} nodes · {layout.visibleEdges.length} links
        </span>
      </div>

      <div className="relative bg-slate-50 border border-slate-200 rounded overflow-hidden">
        <svg
          className="w-full block"
          viewBox={`0 0 ${layout.width} ${height}`}
          style={{ height }}
        >
          {layout.visibleEdges.map((edge, idx) => {
            const p1 = layout.positions[edge.from];
            const p2 = layout.positions[edge.to];
            if (!p1 || !p2) return null;
            const isHighlighted =
              hoveredNode && (edge.from === hoveredNode.id || edge.to === hoveredNode.id);
            return (
              <line
                key={`${edge.from}-${edge.to}-${idx}`}
                x1={p1.x}
                y1={p1.y}
                x2={p2.x}
                y2={p2.y}
                stroke={isHighlighted ? "#2563eb" : "#cbd5e1"}
                strokeWidth={isHighlighted ? 2 : 1.1}
                strokeOpacity={isHighlighted ? 0.95 : 0.7}
              />
            );
          })}

          {layout.cappedNodes.map((node) => {
            const pos = layout.positions[node.id];
            if (!pos) return null;
            const style = GROUP_COLORS[node.group] || GROUP_COLORS.infrastructure;
            const isMain = node.id === highlightId;
            const isHovered = hoveredNode?.id === node.id;
            const radius = isMain ? 9 : Math.min(8, 4.5 + (node.degree || 1) * 0.45);

            return (
              <g
                key={node.id}
                transform={`translate(${pos.x}, ${pos.y})`}
                onMouseEnter={() => setHoveredNode(node)}
                onMouseLeave={() => setHoveredNode(null)}
                className="cursor-pointer"
              >
                {isMain && (
                  <circle r={radius + 4} fill="none" stroke="#2563eb" strokeWidth={1.5} strokeDasharray="3 2" />
                )}
                <circle
                  r={isHovered ? radius + 2 : radius}
                  fill={style.fill}
                  stroke={isHovered ? "#0f172a" : "#ffffff"}
                  strokeWidth={1.5}
                />
                {(isMain || isHovered || layout.cappedNodes.length <= 16) && (
                  <text
                    y={radius + 11}
                    textAnchor="middle"
                    className="fill-slate-700 font-mono text-[9px] font-semibold pointer-events-none"
                  >
                    {node.label.length > 14 ? `${node.label.slice(0, 12)}..` : node.label}
                  </text>
                )}
              </g>
            );
          })}
        </svg>

        {hoveredNode && (
          <div className="absolute bottom-2 left-2 bg-white/95 border border-slate-200 rounded px-2.5 py-1.5 text-[10px] shadow-xs pointer-events-none">
            <span className="font-mono font-bold text-slate-900">{hoveredNode.id}</span>
            <span className="text-slate-500 ml-2 uppercase">{hoveredNode.group}</span>
            {typeof hoveredNode.degree === "number" && (
              <span className="text-slate-400 ml-2">deg: {hoveredNode.degree}</span>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
