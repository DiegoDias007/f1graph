import { useState } from "react";

import {
  ArrowLeft,
  PanelLeft,
  BookOpen,
  Network,
  MessageSquareText,
  CircleAlert,
  Clock3,
  Cpu,
  LoaderCircle,
} from "lucide-react";
import type { Step, Turn } from "./api";
import QueryExplorer from "./QueryExplorer";
import { CodeBlock } from "./CodeBlock";
import Answer from "./Answer";
import "./trace.css";

function VectorResults({ step }: { step: Step }) {
  const chunks = step.chunks ?? [];
  const search = step.search;
  const query = search?.query ?? step.arguments.pergunta;
  return (
    <>
      <div className="search-info">
        <div className="code-heading">Busca híbrida (FAISS + BM25)</div>
        <dl className="search-meta">
          <div>
            <dt>Consulta semântica</dt>
            <dd>{String(query ?? "Indisponível")}</dd>
          </div>
          {search && (
            <>
              <div>
                <dt>Modelo de embeddings</dt>
                <dd>{search.embedding_model}</dd>
              </div>
              <div>
                <dt>Top K</dt>
                <dd>{search.top_k}</dd>
              </div>
            </>
          )}
        </dl>
      </div>
      <h3 className="inspector-label">
        Trechos recuperados <small>{chunks.length}</small>
      </h3>
      {chunks.length ? (
        chunks.map((chunk, i) => {
          const url = chunk.source.match(/https?:\/\/[^\s)]+/)?.[0];
          return (
            <div className="vector-chunk" key={i}>
              <div>
                <strong>
                  {i + 1}. {chunk.section}
                </strong>
                <span>
                  Similaridade{" "}
                  {chunk.score.toLocaleString("pt-BR", {
                    maximumFractionDigits: 4,
                  })}
                </span>
              </div>
              <small>
                {chunk.title} · {chunk.doc_id}
              </small>
              <p>{chunk.content}</p>
              {url ? (
                <a href={url} rel="noreferrer" target="_blank">
                  {chunk.source} ↗
                </a>
              ) : (
                <small>{chunk.source}</small>
              )}
            </div>
          );
        })
      ) : (
        <p>Nenhum trecho recuperado.</p>
      )}
    </>
  );
}

function Result({ step, interrupted }: { step: Step; interrupted: boolean }) {
  const payload = step.ok
    ? { ok: true, data: step.data }
    : { ok: false, error: step.summary };
  const hasQueries = !!step.queries?.length;
  const vector = step.ok && step.tool === "buscar_regras_f1";
  return (
    <>
      <div className="operation-pair">
        <CodeBlock
          title="Chamada do modelo"
          language="json"
          code={JSON.stringify(
            { name: step.tool, arguments: step.arguments },
            null,
            2,
          )}
        />
        {step.ok === undefined ? (
          <div>
            <div className="code-heading">Retorno da ferramenta</div>
            <p className="waiting" role="status">
              {interrupted ? "Chamada interrompida" : "Executando ferramenta…"}
            </p>
          </div>
        ) : (
          <CodeBlock
            title="Retorno da ferramenta"
            language="json"
            code={JSON.stringify(payload, null, 2)}
          />
        )}
      </div>
      {(hasQueries || vector) && (
        <h3 className="inspector-label">
          Como a ferramenta obteve o resultado
        </h3>
      )}
      {hasQueries && <QueryExplorer step={step} />}
      {vector && <VectorResults step={step} />}
    </>
  );
}

export function Trace({
  turn,
  close,
  openMenu,
}: {
  turn: Turn;
  close: () => void;
  openMenu?: () => void;
}) {
  const [selected, select] = useState<number | "final">(0);
  const step = selected === "final" ? undefined : turn.steps[selected];
  const finalTitle = turn.error ? "Execução interrompida" : "Resposta final";
  const latency =
    turn.latency === undefined
      ? null
      : (turn.latency / 1000).toLocaleString("pt-BR", {
          maximumFractionDigits: 2,
        }) + " s";
  return (
    <main className="inspector" aria-label="Inspetor de execução">
      <div className="inspector-bar">
        {openMenu && (
          <button aria-label="Abrir menu" onClick={openMenu}>
            <PanelLeft />
          </button>
        )}
        <button autoFocus onClick={close}>
          <ArrowLeft />
          Voltar ao chat
        </button>
        <span className="model-info">
          {turn.model && (
            <>
              <Cpu />
              {turn.model}
            </>
          )}
        </span>
        {latency && (
          <span>
            <Clock3 />
            {latency}
          </span>
        )}
      </div>
      <div className="execution-top">
        <h2>{turn.question}</h2>
        <div className="step-list" role="group" aria-label="Etapas da execução">
          {turn.steps.map((item, i) => {
            const Icon = item.tool === "buscar_regras_f1" ? BookOpen : Network;
            const failed =
              item.ok === false || (item.ok === undefined && turn.error);
            return (
              <button
                key={i}
                aria-pressed={selected === i}
                aria-label={item.tool}
                onClick={() => select(i)}
              >
                <Icon />
                {item.tool}
                {turn.steps.filter((s) => s.tool === item.tool).length > 1 && (
                  <small>#{i + 1}</small>
                )}
                {failed ? (
                  <CircleAlert className="red" aria-label="Falhou" />
                ) : item.ok === undefined ? (
                  <LoaderCircle className="spin" aria-label="Em andamento" />
                ) : null}
              </button>
            );
          })}
          {(turn.answer || turn.error) && (
            <button
              aria-label={finalTitle}
              aria-pressed={!step}
              onClick={() => select("final")}
            >
              {turn.error ? (
                <CircleAlert className="red" />
              ) : (
                <MessageSquareText />
              )}
              {finalTitle}
            </button>
          )}
        </div>
      </div>
      <div key={selected} className="inspector-scroll">
        <div className="inspector-content">
          {step ? (
            <Result step={step} interrupted={!!turn.error} />
          ) : turn.error ? (
            <p role="alert">{turn.error}</p>
          ) : turn.answer ? (
            <div className="final-answer">
              <p className="answer-summary">
                {turn.steps.length === 0
                  ? "Sem chamadas de ferramentas"
                  : turn.steps.length === 1
                    ? "1 chamada"
                    : turn.steps.length + " chamadas"}{" "}
                · {turn.model} · {latency}
              </p>
              <Answer text={turn.answer} />
            </div>
          ) : (
            <p role="status">Aguardando o modelo…</p>
          )}
        </div>
      </div>
    </main>
  );
}
