import { lazy, Suspense, useState, useRef, useEffect } from "react";
import type { Query, Step } from "./api";
import { CodeBlock } from "./CodeBlock";
import "./explorer.css";

const QueryGraph = lazy(() => import("./QueryGraph"));
const tabs = ["Tabela", "Grafo", "JSON"] as const;

function display(value: unknown) {
  if (value == null) return "null";
  return typeof value === "object" ? JSON.stringify(value) : String(value);
}

function Results({
  step,
  query,
  index,
}: {
  step: Step;
  query: Query;
  index: number;
}) {
  const [tab, setTab] = useState<(typeof tabs)[number]>("Tabela");
  const [selected, select] = useState(0);
  const heading = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (tab === "Grafo") heading.current?.scrollIntoView({ block: "start" });
  }, [tab]);
  const rows = query.rows;
  const columns = Object.keys(rows[0] ?? {});
  return (
    <>
      <div className="result-head" ref={heading}>
        <h3 className="inspector-label">
          Resultado{" "}
          <small>
            {query.row_count} {query.row_count === 1 ? "linha" : "linhas"}
          </small>
        </h3>
        <div className="inspector-tabs">
          {tabs.map((label) => (
            <button
              key={label}
              aria-pressed={tab === label}
              onClick={() => setTab(label)}
              disabled={!rows.length && label === "Grafo"}
            >
              {label}
            </button>
          ))}
        </div>
      </div>
      {tab === "JSON" ? (
        <CodeBlock language="json" code={JSON.stringify(rows, null, 2)} />
      ) : !rows.length ? (
        <p>Sem resultados.</p>
      ) : tab === "Tabela" ? (
        <>
          <div className="scroll records">
            <table>
              <thead>
                <tr>
                  <th>#</th>
                  {columns.map((key) => (
                    <th key={key}>{key}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((row, i) => (
                  <tr
                    title="Explorar relações no Memgraph"
                    key={i}
                    onClick={() => {
                      select(i);
                      setTab("Grafo");
                    }}
                  >
                    <td>{i + 1}</td>
                    {columns.map((key, j) => (
                      <td key={key}>
                        {j === 0 ? (
                          <button>{display(row[key])}</button>
                        ) : (
                          display(row[key])
                        )}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      ) : (
        <>
          <div className="graph-choice">
            <label>
              Linha{" "}
              <select
                value={selected}
                onChange={(e) => select(Number(e.target.value))}
              >
                {rows.map((row, i) => (
                  <option key={i} value={i}>
                    {i + 1} ·{" "}
                    {Object.values(row).slice(0, 3).map(display).join(" · ")}
                  </option>
                ))}
              </select>
            </label>
            <span>Consulta complementar · Não enviada ao modelo</span>
          </div>
          <div className="graph-space">
            <Suspense fallback="Carregando grafo…">
              <QueryGraph
                key={selected}
                step={step}
                index={index}
                row={rows[selected]}
              />
            </Suspense>
          </div>
        </>
      )}
    </>
  );
}

export default function QueryExplorer({ step }: { step: Step }) {
  const [index, setIndex] = useState(0);
  const queries = step.queries ?? [];
  const query = queries[index];
  if (!query) return null;
  return (
    <>
      {queries.length > 1 && (
        <select
          aria-label="Consulta"
          value={index}
          onChange={(e) => setIndex(Number(e.target.value))}
        >
          {queries.map((q, i) => (
            <option key={i} value={i}>
              Consulta {i + 1} ·{" "}
              {Object.keys(q.rows[0] ?? {})
                .slice(0, 3)
                .join(", ") || "Sem resultados"}
            </option>
          ))}
        </select>
      )}
      <div className="query-pair">
        <CodeBlock
          title="Cypher executado pela ferramenta"
          language="cypher"
          code={query.query}
        />
        <CodeBlock
          title="Parâmetros"
          language="json"
          code={JSON.stringify(query.params)}
        />
      </div>
      <Results key={index} step={step} query={query} index={index} />
    </>
  );
}
