import { useState } from "react";
import { Check, Copy } from "lucide-react";

const jsonTokens =
  /("(?:[^"\\]|\\.)*"|\b(?:true|false|null)\b|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)/g;
const cypherTokens =
  /(\$\w+|:\w+|\b(?:MATCH|RETURN|WHERE|ORDER BY|OPTIONAL|WITH|AND|OR|AS|LIMIT|IS|NOT|NULL|ASC|DESC|CASE|WHEN|THEN|END|ELSE|DISTINCT|true|false|count|sum|min|max|coalesce)\b)/gi;

function tokenStyle(token: string, next: string, language: "json" | "cypher") {
  if (language === "json") {
    if (!token.startsWith('"')) return "number";
    return next.trimStart().startsWith(":") ? "key" : "string";
  }
  if (token.startsWith("$")) return "number";
  return token.startsWith(":") ? "key" : "keyword";
}

export function CodeBlock({
  title,
  code,
  language,
}: {
  title?: string;
  code: string;
  language: "json" | "cypher";
}) {
  const [feedback, setFeedback] = useState("Copiar");
  async function copy() {
    try {
      await navigator.clipboard.writeText(code);
      setFeedback("Copiado");
    } catch {
      setFeedback("Falha ao copiar");
    }
    setTimeout(() => setFeedback("Copiar"), 1800);
  }
  const tokens = code.split(language === "json" ? jsonTokens : cypherTokens);
  return (
    <div className="inspector-code">
      <div className="code-heading">
        <span>{title ?? language.toUpperCase()}</span>
        <button
          title={feedback + " " + (title ?? language.toUpperCase())}
          onClick={copy}
          aria-label={feedback + " " + language.toUpperCase()}
        >
          {feedback === "Copiado" ? <Check /> : <Copy />}
          {feedback !== "Copiar" && feedback}
        </button>
      </div>
      <pre>
        <code>
          {tokens.map((token, i) => {
            if (i % 2 === 0) return token;
            const kind = tokenStyle(token, tokens[i + 1], language);
            return (
              <span key={i} className={"syntax-" + kind}>
                {token}
              </span>
            );
          })}
        </code>
      </pre>
    </div>
  );
}
