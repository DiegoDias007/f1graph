import { test, expect } from "@playwright/test";

test.beforeEach(async ({ page }) => {
  await page.route("**/api/health", (r) =>
    r.fulfill({ json: { status: "ok", llm_model: "test" } }),
  );
  await page.route("**/api/schema", (r) =>
    r.fulfill({ json: { seasons_range: [1950, 2026] } }),
  );
});
test("explora evidências, recupera o histórico e envia contexto", async ({
  page,
}) => {
  const calls = [] as { history: unknown[] }[];
  const ranking = { alvo: "pilotos", metrica: "vitorias", circuito: "Monza" };
  const events = [
    { type: "start", model: "test" },
    { type: "tool", tool: "ranking", arguments: ranking },
    {
      type: "result",
      call: {
        tool: "ranking",
        arguments: ranking,
        ok: true,
        data: { alvo: "pilotos" },
      },
      queries: [
        {
          query:
            "MATCH (p:Piloto)-[:OBTEVE]->(r:Resultado) RETURN p.nome AS nome",
          params: {},
          row_count: 2,
          rows: [
            { nome: "Lewis Hamilton", total: 5 },
            { nome: "Michael Schumacher", total: 5 },
          ],
        },
      ],
      chunks: [],
    },
    { type: "tool", tool: "buscar_regras_f1", arguments: {} },
    {
      type: "result",
      call: {
        tool: "buscar_regras_f1",
        arguments: { pergunta: "DRS" },
        search: { query: "DRS", embedding_model: "embed-test", top_k: 3 },
        ok: true,
        data: [],
      },
      queries: [],
      chunks: [
        {
          section: "Uso do DRS",
          title: "DRS",
          content: "Reduz o arrasto.",
          score: 0.94,
          source: "FIA",
        },
      ],
    },
    {
      type: "done",
      response: { answer: "Resposta **com fontes**", latency_ms: 1500 },
    },
  ];
  await page.route("**/api/ask/stream", (r) => {
    calls.push(r.request().postDataJSON());
    return r.fulfill({
      contentType: "text/event-stream",
      body: events
        .map((event) => "data: " + JSON.stringify(event) + "\n\n")
        .join(""),
    });
  });
  await page.goto("/");
  await page.getByText("Híbrido").click();
  await expect(page.locator("article strong")).toHaveText("com fontes");
  await expect(page.locator("header")).toHaveText("test");
  await expect(page.locator("article .actions")).toHaveText(
    "Ver execução1,5 s",
  );
  const trace = page.getByRole("main", { name: "Inspetor de execução" });
  await expect(trace).not.toBeVisible();
  await page.getByRole("textbox").fill("Meu rascunho");
  await page.getByText("Ver execução").click();
  const sidebar = page.getByRole("navigation");
  await expect(sidebar).toBeVisible();
  await expect(sidebar.getByText("Nova conversa")).toBeInViewport();
  const menuBox = await sidebar.boundingBox();
  expect((await trace.boundingBox())!.x).toBeGreaterThanOrEqual(
    menuBox!.x + menuBox!.width,
  );
  await expect(trace.locator("pre").first()).toContainText(
    '"circuito": "Monza"',
  );
  await expect(trace.locator("pre").nth(1)).toContainText('"alvo": "pilotos"');
  await expect(trace.locator("pre").nth(2)).toContainText("MATCH");
  await expect(
    trace.getByText("Cypher executado pela ferramenta"),
  ).toBeVisible();
  await expect(
    trace.getByRole("cell", { name: "Lewis Hamilton" }),
  ).toBeVisible();
  await page.route("**/api/explore", async (r) => {
    const { row, query_index } = r.request().postDataJSON();
    expect(query_index).toBe(0);
    expect(row.nome).toBe("Michael Schumacher");
    await r.fulfill({
      json: {
        query: "MATCH (p:Piloto) RETURN p",
        params: {},
        nodes: [
          {
            id: "42",
            label: "Piloto",
            properties: { nome: "Michael Schumacher", codigo: "MSC" },
          },
        ],
        edges: [],
      },
    });
  });
  await trace.getByRole("button", { name: "Michael Schumacher" }).click();
  await expect(trace.getByText(/Consulta complementar/)).toBeVisible();
  await trace.locator(".react-flow__node").click();
  await expect(trace.locator("pre").filter({ hasText: "MSC" })).toBeVisible();
  await trace.getByRole("button", { name: "buscar_regras_f1" }).click();
  await expect(trace.getByText("embed-test")).toBeVisible();
  await expect(trace.getByText("Reduz o arrasto.")).toBeVisible();
  await expect(trace.getByText("Retorno da ferramenta")).toBeVisible();
  await expect(trace.locator("pre").last()).toContainText('"ok": true');
  await trace.getByRole("button", { name: "Resposta final" }).click();
  await expect(trace.getByText("com fontes")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(trace).not.toBeVisible();
  await expect(page.getByRole("textbox")).toHaveValue("Meu rascunho");
  await expect(page.getByText("Ver execução")).toBeFocused();
  await page.getByText("Ver execução").click();
  await sidebar.getByText("Nova conversa").click();
  await expect(trace).not.toBeVisible();
  await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
  await page.reload();
  await page.locator(".history button").first().click();
  const input = page.getByRole("textbox");
  await input.fill("E em Interlagos?");
  await input.press("Enter");
  await expect(page.locator("article strong")).toHaveCount(2);
  expect(calls[1].history).toEqual([
    {
      question: expect.stringContaining("DRS"),
      answer: "Resposta **com fontes**",
    },
  ]);
  await page.getByLabel("Excluir conversa").click();
  await page.getByRole("button", { name: "Excluir", exact: true }).click();
  await expect(page.locator("h1")).toBeVisible();
});
test("celular permite tentar novamente depois de uma falha", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.route("**/api/ask/stream", (r) =>
    r.fulfill({ body: 'data: {"type":"error"}\n\n' }),
  );
  await page.goto("/");
  await page.getByText("RAG vetorial").click();
  await expect(page.getByRole("alert")).toBeVisible();
  await page.getByText("Ver execução").click();
  await expect(
    page.getByRole("button", { name: "Execução interrompida" }),
  ).toBeVisible();
  await page.getByText("Voltar ao chat").click();
  await page.getByText("Tentar novamente").click();
  await expect(page.locator("article")).toHaveCount(1);
});

test("mantém as tentativas que falharam e sinaliza execução interrompida", async ({
  page,
}) => {
  const args = { nome: "Sennna" };
  const events = [
    { type: "start", model: "test" },
    { type: "tool", tool: "perfil_entidade", arguments: args },
    {
      type: "result",
      call: {
        tool: "perfil_entidade",
        arguments: args,
        ok: false,
        summary: "Piloto desconhecido.",
      },
      queries: [],
      chunks: [],
    },
    { type: "tool", tool: "perfil_entidade", arguments: { nome: "Senna" } },
    { type: "error" },
  ];
  await page.route("**/api/ask/stream", (r) =>
    r.fulfill({
      body: events
        .map((event) => "data: " + JSON.stringify(event) + "\n\n")
        .join(""),
    }),
  );
  await page.goto("/");
  await page.getByRole("textbox").fill("Quem foi Sennna?");
  await page.getByRole("button", { name: "Enviar" }).click();
  await page.getByText("Ver execução").click();
  const trace = page.getByRole("main", { name: "Inspetor de execução" });
  await expect(trace.getByText(/Piloto desconhecido/).first()).toBeVisible();
  await expect(trace.getByText("Execução interrompida")).toBeVisible();
  await expect(trace.getByText("Resposta gerada")).not.toBeVisible();
  await expect(trace.locator(".spin")).toHaveCount(0);
});

test("no celular, alterna consultas e volta à execução sem perder o painel", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const args = { ano: 2024, gp_ou_circuito: "Mônaco" };
  const events = [
    { type: "start", model: "test" },
    { type: "tool", tool: "resultado_corrida", arguments: args },
    {
      type: "result",
      call: { tool: "resultado_corrida", arguments: args, ok: true },
      queries: [
        {
          query: "MATCH (race:Corrida) RETURN race.nome AS nome",
          params: {},
          row_count: 1,
          rows: [{ nome: "Mônaco" }],
        },
        {
          query: "MATCH (p:Piloto) RETURN p.nome AS piloto",
          params: {},
          row_count: 1,
          rows: [{ piloto: "Charles Leclerc" }],
        },
      ],
      chunks: [],
    },
    { type: "done", response: { answer: "Charles Leclerc.", latency_ms: 100 } },
  ];
  await page.route("**/api/ask/stream", (r) =>
    r.fulfill({
      body: events
        .map((event) => "data: " + JSON.stringify(event) + "\n\n")
        .join(""),
    }),
  );
  await page.goto("/");
  await page.getByText("Grafo", { exact: true }).click();
  await page.getByText("Ver execução").click();

  const inspector = page.getByRole("main", { name: "Inspetor de execução" });
  await expect(inspector.getByRole("cell", { name: "Mônaco" })).toBeVisible();
  await inspector.getByRole("combobox").selectOption("1");
  await expect(
    inspector.getByRole("cell", { name: "Charles Leclerc" }),
  ).toBeVisible();
  await inspector.getByLabel("Abrir menu").click();
  await expect(page.getByRole("navigation")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(inspector).toBeVisible();
  await inspector.getByText("Voltar ao chat").click();
  await expect(page.getByText("Ver execução")).toBeVisible();
});
