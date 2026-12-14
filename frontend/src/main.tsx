import { useState, useEffect, useRef, lazy, Suspense } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  ArrowUp,
  ArrowUpRight,
  BookOpen,
  Check,
  Copy,
  Cpu,
  Database,
  GitMerge,
  LoaderCircle,
  MessageSquare,
  Network,
  PanelLeft,
  Plus,
  Square,
  Trash2,
} from "lucide-react";
import { motion, MotionConfig } from "motion/react";
import * as Dialog from "@radix-ui/react-dialog";
import { ask, status, type Chat, type Turn } from "./api";
import "@fontsource-variable/inter/index.css";
import "@fontsource-variable/space-grotesk/index.css";
import "./style.css";

const Answer = lazy(() => import("./Answer"));
const Trace = lazy(() =>
  import("./Trace").then((module) => ({ default: module.Trace })),
);
const examples = [
  {
    icon: Network,
    label: "Grafo",
    color: "blue",
    question: "Quem fez a pole e venceu o GP de Mônaco em 2024?",
  },
  {
    icon: BookOpen,
    label: "RAG vetorial",
    color: "purple",
    question: "Como funciona a regra dos 107% na classificação?",
  },
  {
    icon: GitMerge,
    label: "Híbrido",
    color: "red",
    question: "Como funciona o DRS e quem mais venceu em Monza?",
  },
];
const storageKey = "f1graph.v1";
function load(): Chat[] {
  try {
    return JSON.parse(localStorage.getItem(storageKey) ?? "[]");
  } catch {
    return [];
  }
}
function blank(): Chat {
  return { id: crypto.randomUUID(), turns: [] };
}

function Assistant({
  turn,
  open,
  retry,
  busy,
}: {
  turn: Turn;
  open: (trigger: HTMLButtonElement) => void;
  retry: () => void;
  busy: boolean;
}) {
  const [copied, setCopied] = useState(false);
  return (
    <article>
      <div className="bubble">{turn.question}</div>
      <h3>
        <img src="/mark.svg" width="30" />
        F1Graph
      </h3>
      {turn.error ? (
        <p role="alert">
          {turn.error}{" "}
          <button onClick={retry} disabled={busy}>
            Tentar novamente
          </button>
        </p>
      ) : turn.answer ? (
        <Suspense fallback={turn.answer}>
          <Answer text={turn.answer} />
        </Suspense>
      ) : (
        <p className="flex items-center gap-2">
          <LoaderCircle className="spin" />
          {status(turn)}…
        </p>
      )}
      <div className="actions">
        <button onClick={(e) => open(e.currentTarget)}>
          <Activity />
          Ver execução
        </button>
        {turn.answer && (
          <button
            aria-label="Copiar resposta"
            onClick={async () => {
              await navigator.clipboard.writeText(turn.answer!);
              setCopied(true);
              setTimeout(() => setCopied(false), 1600);
            }}
          >
            {copied ? <Check /> : <Copy />}
          </button>
        )}
        {turn.latency !== undefined && (
          <span>
            {(turn.latency / 1000).toLocaleString("pt-BR", {
              maximumFractionDigits: 1,
              minimumFractionDigits: 1,
            })}{" "}
            s
          </span>
        )}
      </div>
    </article>
  );
}

function App() {
  const [history, setHistory] = useState(load);
  const [chat, setChat] = useState(blank);
  const [sidebar, setSidebar] = useState(innerWidth >= 960);
  const [selected, select] = useState<number>();
  const [model, setModel] = useState("Modelo local");
  const [range, setRange] = useState("");
  const [draft, setDraft] = useState("");
  const [warning, setWarning] = useState(false);
  const [controller, setController] = useState<AbortController>();
  const input = useRef<HTMLTextAreaElement>(null);
  const executionTrigger = useRef<HTMLButtonElement | null>(null);
  const feed = useRef<HTMLDivElement>(null);
  const turns = chat.turns;
  const empty = !turns.length;
  const active = selected === undefined ? undefined : turns[selected];

  useEffect(() => {
    fetch("/api/health")
      .then((r) => r.json())
      .then((data) => {
        if (data.llm_model) setModel(data.llm_model);
      })
      .catch(() => {});
    fetch("/api/schema")
      .then((r) => r.json())
      .then((data) => setRange(data.seasons_range?.join(" - ")))
      .catch(() => {});
    const desktop = matchMedia("(min-width:960px)");
    function resize() {
      setSidebar(desktop.matches);
    }
    desktop.addEventListener("change", resize);
    return () => {
      desktop.removeEventListener("change", resize);
    };
  }, []);
  useEffect(() => {
    const last = feed.current?.lastElementChild;
    last?.scrollIntoView({ block: "start" });
  }, [chat.id, turns.length, turns.at(-1)?.answer]);
  useEffect(() => {
    if (selected === undefined && executionTrigger.current) {
      executionTrigger.current.focus({ preventScroll: true });
      executionTrigger.current = null;
    }
  }, [selected]);
  function save(items: Chat[]) {
    setHistory(items);
    try {
      localStorage.setItem(storageKey, JSON.stringify(items));
      setWarning(false);
    } catch {
      setWarning(true);
    }
  }
  function navigate(next: Chat) {
    setChat(next);
    select(undefined);
    setDraft("");
    if (innerWidth < 960) setSidebar(false);
    input.current?.focus();
  }
  async function send(text: string, retry = false) {
    const question = text.trim();
    if (controller || question.length < 3) return;
    const previous = retry ? turns.slice(0, -1) : turns;
    const abort = new AbortController();
    setController(abort);
    setDraft("");
    select(undefined);
    let current: Turn = { question, steps: [] };
    function update(turn: Turn) {
      current = turn;
      setChat({ ...chat, turns: [...previous, turn] });
    }
    update(current);
    try {
      await ask(question, previous, abort.signal, update);
    } catch {
      update({
        ...current,
        error: abort.signal.aborted
          ? "Consulta interrompida."
          : "Falha na consulta. Verifique a API e o modelo local.",
      });
    }
    save([
      { ...chat, turns: [...previous, current] },
      ...history.filter((c) => c.id !== chat.id),
    ]);
    setController(undefined);
    if (innerWidth >= 960) input.current?.focus();
  }
  useEffect(() => {
    function escape(e: KeyboardEvent) {
      if (
        e.key === "Escape" &&
        !e.defaultPrevented &&
        !document.querySelector('[role="dialog"]')
      ) {
        if (innerWidth < 960 && sidebar) setSidebar(false);
        else select(undefined);
      }
    }
    window.addEventListener("keydown", escape);
    return () => window.removeEventListener("keydown", escape);
  }, [sidebar]);
  const composer = (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        void send(draft);
      }}
    >
      <textarea
        ref={input}
        rows={1}
        aria-label="Pergunta"
        maxLength={1000}
        value={draft}
        onChange={(e) => setDraft(e.target.value)}
        placeholder="Pergunte sobre Fórmula 1..."
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
            e.preventDefault();
            void send(draft);
          }
        }}
      />
      {controller ? (
        <button
          key="stop"
          type="button"
          aria-label="Parar"
          onClick={() => controller.abort()}
        >
          <Square fill="currentColor" />
        </button>
      ) : (
        <button
          key="send"
          disabled={draft.trim().length < 3}
          aria-label="Enviar"
        >
          <ArrowUp />
        </button>
      )}
    </form>
  );
  return (
    <div className="app">
      {sidebar && (
        <>
          <button
            className="backdrop"
            aria-label="Fechar histórico"
            onClick={() => setSidebar(false)}
          />
          <nav>
            <div className="brand">
              <img src="/mark.svg" width="36" />
              F1Graph
              <button
                aria-label="Recolher menu"
                className="ml-auto"
                onClick={() => setSidebar(false)}
              >
                <PanelLeft />
              </button>
            </div>
            <button
              className="new"
              disabled={!!controller}
              onClick={() => navigate(blank())}
            >
              <Plus /> Nova conversa
            </button>
            <h4>Histórico</h4>
            <div className="history">
              {!history.length && <p>Suas conversas aparecerão aqui.</p>}
              {history.map((c) => (
                <div key={c.id} className={chat.id === c.id ? "chosen" : ""}>
                  <button disabled={!!controller} onClick={() => navigate(c)}>
                    <MessageSquare />
                    <span className="truncate">{c.turns[0].question}</span>
                  </button>
                  <Dialog.Root>
                    <Dialog.Trigger
                      aria-label="Excluir conversa"
                      disabled={!!controller}
                    >
                      <Trash2 />
                    </Dialog.Trigger>
                    <Dialog.Portal>
                      <Dialog.Overlay className="shade" />
                      <Dialog.Content className="modal">
                        <Dialog.Title>Excluir conversa?</Dialog.Title>
                        <Dialog.Description>
                          Esta ação remove a conversa do histórico deste
                          navegador.
                        </Dialog.Description>
                        <Dialog.Close>Cancelar</Dialog.Close>
                        <Dialog.Close
                          className="red"
                          onClick={() => {
                            save(history.filter((h) => h.id !== c.id));
                            if (c.id === chat.id) navigate(blank());
                          }}
                        >
                          Excluir
                        </Dialog.Close>
                      </Dialog.Content>
                    </Dialog.Portal>
                  </Dialog.Root>
                </div>
              ))}
            </div>
            <div className="base">
              <Database />
              <div>
                Base de conhecimento
                <small className="block">
                  {range ? "Temporadas " + range : "F1DB e regulamentos"}
                </small>
              </div>
            </div>
          </nav>
        </>
      )}
      <main hidden={!!active}>
        <header>
          {!sidebar && (
            <button aria-label="Abrir menu" onClick={() => setSidebar(true)}>
              <PanelLeft />
            </button>
          )}
          <Cpu />
          {model}
        </header>
        {warning && (
          <p role="alert">O navegador não conseguiu salvar o histórico.</p>
        )}
        {empty ? (
          <div className="welcome">
            <motion.div
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              className="start"
            >
              <img src="/racer.svg" className="car" alt="" />
              <h1>
                O que você quer saber sobre <em>F1?</em>
              </h1>
              {composer}
              <div className="examples">
                {examples.map(({ icon: Icon, label, color, question }) => (
                  <button key={label} onClick={() => send(question)}>
                    <strong className={color}>
                      <Icon />
                      {label}
                      <ArrowUpRight className="ml-auto" />
                    </strong>
                    {question}
                  </button>
                ))}
              </div>
            </motion.div>
          </div>
        ) : (
          <>
            <div ref={feed} className="feed">
              {turns.map((turn, i) => (
                <Assistant
                  key={chat.id + i}
                  turn={turn}
                  open={(button) => {
                    executionTrigger.current = button;
                    select(i);
                  }}
                  retry={() => send(turn.question, i === turns.length - 1)}
                  busy={!!controller}
                />
              ))}
            </div>
            <div className="dock">{composer}</div>
          </>
        )}
        <footer>
          O F1Graph pode cometer erros. Confira as fontes nas respostas.
        </footer>
      </main>
      {active && (
        <Suspense
          fallback={
            <p className="m-auto" role="status">
              Abrindo execução…
            </p>
          }
        >
          <Trace
            key={chat.id + selected}
            turn={active}
            openMenu={sidebar ? undefined : () => setSidebar(true)}
            close={() => select(undefined)}
          />
        </Suspense>
      )}
    </div>
  );
}
createRoot(document.getElementById("root")!).render(
  <MotionConfig reducedMotion="user">
    <App />
  </MotionConfig>,
);
