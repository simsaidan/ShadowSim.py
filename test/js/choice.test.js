const assert = require("node:assert/strict");
const { test } = require("node:test");
const { active, click, fillCircuit, mount, optionValue, prepare, resetPage } = require("./board");

function press(node, key) {
  const view = node.ownerDocument.defaultView;
  node.dispatchEvent(new view.KeyboardEvent("keydown", { key, bubbles: true }));
}

function point(node) {
  node.dispatchEvent(new node.ownerDocument.defaultView.Event("pointerdown", { bubbles: true }));
}

function factories() {
  return [
    {
      id: "ising",
      title: "Ising",
      qubits: true,
      setup: "model = ising(n_qubits={qubits})",
      params: [
        {
          name: "boundary",
          label: "boundary",
          kind: "choice",
          default: "open",
          choices: ["open", "periodic"],
        },
        {
          name: "field",
          label: "field",
          kind: "choice",
          default: "transverse",
          choices: ["classical", "transverse"],
          disables: ["boundary"],
        },
      ],
    },
    {
      id: "jaynes_cummings",
      title: "Jaynes-Cummings",
      qubits: false,
      setup: "model = jaynes_cummings()",
      params: [],
    },
  ];
}

function boardWithModel() {
  const loaded = prepare();
  const { page } = loaded;
  resetPage(page);
  page.state.blocks.model = [
    { id: "preexisting", title: "Preexisting model", detail: "Choose a built-in model" },
  ];
  page.state.modelFactories = factories();
  const board = mount(loaded.window);
  page.draw(board);
  page.place("model", "preexisting");
  return { ...loaded, board };
}

function choice(board, label) {
  const select = board.querySelector(`select[aria-label="${label}"]`);
  const root = select.closest(".choice");
  return {
    select,
    root,
    trigger: root.querySelector(".choice-trigger"),
    menu: root.querySelector(".choice-menu"),
    options: [...root.querySelectorAll('[role="option"]')],
  };
}

test("placing a preexisting model focuses the model menu", () => {
  const { window, board } = boardWithModel();
  const model = choice(board, "Model");
  assert.equal(active(board), model.trigger);
  assert.equal(model.trigger.querySelector(".choice-value").textContent, "Ising");
  assert.equal(model.trigger.getAttribute("aria-label"), "Model: Ising");
  assert.equal(optionValue(model.select), "ising");
  assert.equal(model.menu.hidden, true);
  window.close();
});

test("the model menu selects a factory and closes", () => {
  const { window, page, board } = boardWithModel();
  const model = choice(board, "Model");
  click(model.trigger);
  assert.equal(model.trigger.getAttribute("aria-expanded"), "true");
  assert.equal(model.menu.hidden, false);
  assert.deepEqual(
    model.options.map((option) => option.textContent),
    ["Ising", "Jaynes-Cummings"],
  );
  assert.equal(model.options[0].getAttribute("aria-selected"), "true");

  click(model.options[1]);
  const next = choice(board, "Model");
  assert.equal(page.state.preexistingId, "jaynes_cummings");
  assert.equal(next.trigger.querySelector(".choice-value").textContent, "Jaynes-Cummings");
  assert.equal(next.trigger.getAttribute("aria-label"), "Model: Jaynes-Cummings");
  assert.equal(next.menu.hidden, true);
  assert.equal(active(board), next.trigger);
  window.close();
});

test("choice keys move, type, and dismiss", () => {
  const { window, page, board } = boardWithModel();
  const boundary = choice(board, "boundary");
  press(boundary.trigger, "ArrowDown");
  assert.equal(boundary.menu.hidden, false);
  assert.equal(active(board), boundary.options[0]);

  press(boundary.options[0], "ArrowDown");
  assert.equal(active(board), boundary.options[1]);
  press(boundary.options[1], "p");
  assert.equal(active(board), boundary.options[1]);
  press(boundary.options[1], "Enter");

  assert.equal(page.state.factoryText.boundary, "periodic");
  assert.equal(boundary.menu.hidden, true);
  assert.equal(boundary.trigger.querySelector(".choice-value").textContent, "periodic");
  assert.equal(optionValue(boundary.select), "periodic");
  assert.equal(active(board), boundary.trigger);

  press(boundary.trigger, "ArrowUp");
  press(boundary.menu.querySelector('[aria-selected="true"]'), "Escape");
  assert.equal(boundary.menu.hidden, true);
  assert.equal(active(board), boundary.trigger);

  press(boundary.trigger, "ArrowDown");
  point(board);
  assert.equal(boundary.menu.hidden, true);
  window.close();
});

test("opening one menu closes another", () => {
  const { window, board } = boardWithModel();
  const field = choice(board, "field");
  const boundary = choice(board, "boundary");
  click(field.trigger);
  click(boundary.trigger);
  assert.equal(field.menu.hidden, true);
  assert.equal(boundary.menu.hidden, false);
  press(boundary.menu.querySelector('[role="option"]'), "Tab");
  assert.equal(boundary.menu.hidden, true);
  window.close();
});

test("a locked choice stays closed", () => {
  const { window, board } = boardWithModel();
  const field = choice(board, "field");
  click(field.trigger);
  const classical = field.options.find(
    (option) => option.getAttribute("data-value") === "classical",
  );
  click(classical);
  const boundary = choice(board, "boundary");
  assert.equal(boundary.trigger.disabled, true);
  assert.equal(boundary.select.disabled, true);
  click(boundary.trigger);
  press(boundary.trigger, "ArrowDown");
  assert.equal(boundary.menu.hidden, true);
  window.close();
});

test("a model error is shown on the menu button", () => {
  const { window, page, board } = boardWithModel();
  page.state.checkError = "The model could not be built.";
  page.update(null, { lanes: ["model"], chrome: false });
  const model = choice(board, "Model");
  assert.equal(model.trigger.getAttribute("aria-invalid"), "true");
  assert.equal(model.select.getAttribute("aria-invalid"), "true");
  const error = board.querySelector("#factory-error-model");
  assert.equal(error.hidden, false);
  assert.equal(error.textContent, "The model could not be built.");
  window.close();
});

test("a method choice keeps the selected order", () => {
  const { window, page } = prepare();
  resetPage(page);
  fillCircuit(page);
  page.state.placedSims[0].open = true;
  const board = mount(window);
  page.draw(board);
  const order = choice(board, "Order");
  assert.equal(order.trigger.querySelector(".choice-value").textContent, "1");
  click(order.trigger);
  click(order.options[1]);
  assert.equal(page.state.placedSims[0].params.order, "2");
  assert.equal(order.trigger.querySelector(".choice-value").textContent, "2");
  assert.equal(order.menu.hidden, true);
  window.close();
});
