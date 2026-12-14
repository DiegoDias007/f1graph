import { useEffect, useState } from "react";
import {
  ReactFlow,
  Background,
  Controls,
  MarkerType,
  Position,
  type Node,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import type { Step, Row } from "./api";
import { CodeBlock } from "./CodeBlock";

type Entity = { id: string; label: string; properties: Row };
type Link = Entity & { source: string; target: string };
type Graph = {
  nodes: Entity[];
  edges: Link[];
  truncated: boolean;
  query: string;
  params: Row;
};

function title({ label, properties: p }: Entity) {
  if (label === "Resultado" || label === "ResultadoSprint")
    return [
      p.posicao ? "P" + p.posicao : p.status,
      p.pontos != null ? p.pontos + " pts" : null,
    ]
      .filter(Boolean)
      .join(" · ");
  if (label === "Passagem")
    return [
      p.etapa_inicio != null && p.etapa_fim != null
        ? `Etapas ${p.etapa_inicio}-${p.etapa_fim}`
        : null,
      p.corridas != null ? `${p.corridas} corridas` : null,
    ]
      .filter(Boolean)
      .join(" · ");
  return [p.ano, p.nome].filter(Boolean).join(" ");
}

function Diagram({
  graph,
  driverRanking,
}: {
  graph: Graph;
  driverRanking: boolean;
}) {
  const [showTeams, setShowTeams] = useState(!driverRanking);
  const hasTeams = graph.edges.some((e) => e.label === "PELA_EQUIPE");
  const links = showTeams
    ? graph.edges
    : graph.edges.filter((e) => e.label !== "PELA_EQUIPE");

  const [active, setActive] = useState<Entity>();
  const [relation, setRelation] = useState("");
  const groups = new Map<string, Entity[]>();
  for (const node of graph.nodes) {
    if (!showTeams && node.label === "Equipe") continue;
    const peers = groups.get(node.label) ?? [];
    peers.push(node);
    groups.set(node.label, peers);
  }
  const columns = [
    ["Piloto"],
    ["Resultado", "ResultadoSprint", "Passagem"],
    ["Corrida", "Equipe", "Motor"],
    ["Circuito", "GrandePremio", "Temporada"],
  ]
    .map((labels) => labels.flatMap((label) => groups.get(label) ?? []))
    .filter((items) => items.length);
  if (columns.length === 1 && groups.has("Piloto") && graph.edges.length) {
    const pivot = groups.get("Piloto")![0];
    columns.splice(0, 1, [pivot], columns[0].slice(1));
  }
  const nodes: Node[] = columns.flatMap((items, col) =>
    items.map((entity, i) => ({
      id: entity.id,
      position: { x: col * 310, y: (i - (items.length - 1) / 2) * 108 },
      sourcePosition: Position.Right,
      targetPosition: Position.Left,
      className: "entity " + entity.label,
      data: {
        label: (
          <>
            <small>{entity.label}</small>
            <div>{title(entity)}</div>
          </>
        ),
      },
    })),
  );
  const edges = links.map((e) => ({
    id: e.id,
    source: e.source,
    target: e.target,
    label: e.label,
    markerEnd: { type: MarkerType.ArrowClosed },
    style: { opacity: relation && relation !== e.label ? 0.12 : 1 },
    labelStyle: { opacity: relation && relation !== e.label ? 0 : 1 },
  }));
  if (!nodes.length) return <p>Sem entidades para esta linha.</p>;
  return (
    <>
      <div className="graph-summary">
        {nodes.length} nós · {edges.length} relações{" "}
        {graph.truncated && " · Amostra de 10 correspondências"}
        {driverRanking && hasTeams && (
          <label className="flex items-center gap-2">
            <input
              type="checkbox"
              checked={showTeams}
              onChange={(e) => {
                setShowTeams(e.target.checked);
                setActive(undefined);
                setRelation("");
              }}
            />
            Mostrar equipes
          </label>
        )}
        <select
          aria-label="Destacar relação"
          value={relation}
          onChange={(e) => setRelation(e.target.value)}
        >
          <option value="">Todas as relações</option>
          {[...new Set(links.map((e) => e.label))].map((label) => (
            <option key={label}>{label}</option>
          ))}
        </select>
      </div>
      <div className="graph">
        <ReactFlow
          key={String(showTeams)}
          nodes={nodes}
          edges={edges}
          nodesConnectable={false}
          nodesDraggable={false}
          fitView
          fitViewOptions={{ padding: "24px", maxZoom: 1.2 }}
          minZoom={0.1}
          maxZoom={2}
          onNodeClick={(_, node) =>
            setActive(graph.nodes.find((n) => n.id === node.id))
          }
          onEdgeClick={(_, edge) =>
            setActive(graph.edges.find((e) => e.id === edge.id))
          }
        >
          <Background />
          <Controls showInteractive={false} />
        </ReactFlow>
      </div>
      {active ? (
        <>
          <h3 className="inspector-label">{active.label} · Propriedades</h3>
          <CodeBlock
            language="json"
            code={JSON.stringify(active.properties, null, 2)}
          />
        </>
      ) : (
        <p className="row-hint">
          Clique em um nó ou relação para ver as propriedades.
        </p>
      )}
      <h3 className="inspector-label">Cypher da exploração complementar</h3>
      <CodeBlock language="cypher" code={graph.query} />
      <CodeBlock language="json" code={JSON.stringify(graph.params, null, 2)} />
    </>
  );
}

export default function QueryGraph({
  step,
  index,
  row,
}: {
  step: Step;
  index: number;
  row: Row;
}) {
  const [result, setResult] = useState<Graph | string>();
  useEffect(() => {
    const abort = new AbortController();
    async function load() {
      try {
        const r = await fetch("/api/explore", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            tool: step.tool,
            arguments: step.arguments,
            query_index: index,
            row,
          }),
          signal: abort.signal,
        });
        const body = await r.json();
        if (!r.ok)
          throw Error(
            typeof body.detail === "string"
              ? body.detail
              : "Não foi possível explorar esta linha.",
          );
        setResult(body);
      } catch (error) {
        if (!abort.signal.aborted)
          setResult(
            error instanceof Error ? error.message : "Erro ao acessar o grafo.",
          );
      }
    }
    void load();
    return () => abort.abort();
  }, [step, index, row]);
  if (!result) return <p role="status">Buscando relações no Memgraph…</p>;
  if (typeof result === "string") return <p role="alert">{result}</p>;
  return (
    <Diagram
      graph={result}
      driverRanking={
        step.tool === "ranking" && step.arguments.alvo === "pilotos"
      }
    />
  );
}
