const { records, pooled, high_conf_wrong: sureButWrong } = window.BENCHMARK_RESULTS;
const MODELS = { phi3: 'Phi-3', mistral: 'Mistral', 'gemma2:9b': 'Gemma 2' };
// "schema" is JSON whose exact shape is enforced while the model writes.
const FORMATS = { text: 'Text', json: 'JSON', schema: 'Strict' };
const LONG = { text: 'Plain text', json: 'JSON', schema: 'Strict JSON, exact shape enforced' };

const $ = (id) => document.getElementById(id);
const el = (tag, className, ...children) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  node.append(...children);
  return node;
};
const byKey = new Map(records.map((r) => [`${r.model}|${r.question_id}|${r.output_mode}`, r]));
const ids = [...new Set(records.map((r) => r.question_id))].sort();
const state = { model: 'phi3', id: 'q07', format: 'json' };
const grade = (r) => (r.correct_strict ? 'ok' : r.correct ? 'form' : 'bad');
const WORDS = { ok: 'right', form: 'right answer, broken format', bad: 'wrong' };
const tidy = (text) => (text || 'No answer').trim();

function drawSlip() {
  const r = byKey.get(`${state.model}|${state.id}|${state.format}`);
  const rows = {
    'Right answer': r.expected_answer,
    [`${MODELS[r.model]} wrote`]: tidy(r.predicted_answer),
    'How sure': r.confidence === null ? 'It gave no usable score' : `${Math.round(r.confidence * 100)}%`,
    Marked: WORDS[grade(r)],
  };
  $('slip').replaceChildren(el('h3', '', r.question), el('dl', '', ...Object.entries(rows).flatMap(([k, v]) => [el('dt', '', k), el('dd', '', v)])));
  document.querySelectorAll('button.bub').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.id === state.id && b.dataset.format === state.format)));
}

function draw() {
  [...$('models').children].forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.model === state.model)));
  const cols = [0, 1, 2, 3].map((c) => el('div', 'col',
    el('div', 'row head', el('span'), ...Object.values(FORMATS).map((f) => el('span', '', f))),
    ...ids.slice(c * 15, c * 15 + 15).map((id) => el('div', 'row', el('span', '', String(Number(id.slice(1)))), ...Object.keys(FORMATS).map((format) => {
      const g = grade(byKey.get(`${state.model}|${id}|${format}`));
      const b = el('button', `bub ${g}`);
      b.type = 'button';
      Object.assign(b.dataset, { id, format });
      b.setAttribute('aria-label', `Question ${Number(id.slice(1))}, ${LONG[format]}: ${WORDS[g]}`);
      b.addEventListener('click', () => { Object.assign(state, { id, format }); drawSlip(); });
      return b;
    })))));
  $('grid').replaceChildren(...cols);
  drawSlip();
}

for (const [model, name] of Object.entries(MODELS)) {
  const b = el('button', '', name);
  b.type = 'button';
  b.dataset.model = model;
  b.addEventListener('click', () => { state.model = model; draw(); });
  $('models').append(b);
}

for (const row of pooled) {
  const head = el('th', '', LONG[row.mode]);
  head.scope = 'row';
  $('formats').append(el('tr', '', head, ...[row.accuracy, row.strict_accuracy].map((v) => el('td', '', `${Math.round(v * row.n)} of ${row.n}`))));
}

const groups = new Map();
for (const w of sureButWrong) {
  const group = groups.get(w.question_id) ?? { ...w, answers: new Map() };
  const said = tidy(w.predicted_answer).split('\n')[0].replace(/\.$/, '');
  group.answers.set(`${w.model}|${said}`, [w.model, said, (group.answers.get(`${w.model}|${said}`)?.[2] ?? 0) + 1]);
  groups.set(w.question_id, group);
}
for (const g of groups.values()) {
  const said = [...g.answers.values()].map(([m, text, n]) => `${MODELS[m]} said “${text}”${n > 1 ? [' twice', ' three times'][n - 2] : ''}.`).join(' ');
  $('wrongs').append(el('li', '', el('b', '', g.question), el('span', '', `${said} Right answer: ${g.expected_answer}.`)));
}
draw();
