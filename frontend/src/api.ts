export type Row = Record<string, unknown>;
export type Query = {
  query: string;
  params: Row;
  row_count: number;
  rows: Row[];
};
export type Chunk = {
  title: string;
  section: string;
  content: string;
  source: string;
  score: number;
  doc_id: string;
};
export type Step = {
  tool: string;
  arguments: Row;
  ok?: boolean;
  summary?: string;
  search?: { query: string; embedding_model: string; top_k: number } | null;
  data?: unknown;
  queries?: Query[];
  chunks?: Chunk[];
};
export type Turn = {
  question: string;
  steps: Step[];
  answer?: string;
  model?: string;
  latency?: number;
  error?: string;
};
export type Chat = { id: string; turns: Turn[] };

type AgentEvent =
  | { type: "start"; model: string }
  | { type: "tool"; tool: string; arguments: Row }
  | { type: "result"; call: Step; queries: Query[]; chunks: Chunk[] }
  | { type: "done"; response: { answer: string; latency_ms: number } }
  | { type: "error" };

function apply(turn: Turn, event: AgentEvent): Turn {
  switch (event.type) {
    case "start":
      return { ...turn, model: event.model };
    case "tool":
      return { ...turn, steps: [...turn.steps, event] };
    case "result":
      return {
        ...turn,
        steps: [
          ...turn.steps.slice(0, -1),
          { ...event.call, queries: event.queries, chunks: event.chunks },
        ],
      };
    case "done":
      return {
        ...turn,
        answer: event.response.answer,
        latency: event.response.latency_ms,
      };
    case "error":
      throw Error("Falha no agente");
  }
}

export async function ask(
  question: string,
  previous: Turn[],
  signal: AbortSignal,
  update: (turn: Turn) => void,
) {
  const history = previous
    .filter((t) => t.answer)
    .slice(-4)
    .map((t) => ({ question: t.question, answer: t.answer!.slice(0, 4000) }));
  const response = await fetch("/api/ask/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, history }),
    signal,
  });
  if (!response.ok || !response.body) throw Error("API indisponível");
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "",
    turn: Turn = { question, steps: [] };
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    const frames = (buffer + value).split("\n\n");
    buffer = frames.pop()!;
    for (const frame of frames) {
      if (!frame.startsWith("data: ")) continue;
      turn = apply(turn, JSON.parse(frame.slice(6)));
      update(turn);
    }
  }
  if (!turn.answer) throw Error("Fluxo interrompido");
}
export function status(turn: Turn) {
  const last = turn.steps.at(-1);
  if (!last)
    return turn.model ? "Analisando a pergunta" : "Enviando a pergunta";
  if (last.ok !== undefined) return "Analisando os resultados";
  return last.tool === "buscar_regras_f1"
    ? "Buscando regulamentos"
    : "Consultando o grafo";
}
