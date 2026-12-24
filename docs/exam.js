import exam from './data/exam.js';
import { grade } from './grade.js';

const $ = (id) => document.getElementById(id);
const el = (tag, className, ...children) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  node.append(...children);
  return node;
};
const NAMES = { phi3: 'Phi-3', mistral: 'Mistral', 'gemma2:9b': 'Gemma 2' };
const NOT_THERE = 'Not found in the document.';
const { records } = window.BENCHMARK_RESULTS;
const theirs = (model, id) => records.find((r) => r.model === model && r.question_id === id && r.output_mode === 'json');
const total = exam.questions.length;
const words = ['none', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten'];
let answers = [];
let marking = false;

const bubble = (ok) => el('span', `bub ${ok === undefined ? '' : ok ? 'ok' : 'bad'}`);
function button(text, className, act, type = 'button') {
  const node = el('button', className, text);
  node.type = type;
  if (act) node.addEventListener('click', act);
  return node;
}

/* Everyone's marks so far, as a row of bubbles each. */
function tally() {
  const row = (name, marks) => el('div', 'marks', el('span', '', name), el('span', 'line', ...exam.questions.map((_, i) => bubble(marks[i]))),
    el('b', '', `${marks.filter(Boolean).length}`));
  const seen = exam.questions.slice(0, answers.length);
  const rows = [row('You', answers.map((a) => a.right)), ...Object.entries(NAMES).map(([model, name]) => row(name, seen.map((q) => theirs(model, q.id).correct)))];
  $('tally').replaceChildren(...rows);
}

function submit(text) {
  if (!text.trim()) return;
  const question = exam.questions[answers.length];
  answers.push({ text: text.trim(), right: grade(question, text) });
  marking = true;
  draw();
}

function drawQuestion() {
  const question = exam.questions[answers.length];
  const box = Object.assign(el('input'), { id: 'mine', autocomplete: 'off', maxLength: 300, required: true });
  const label = el('label', '', question.question);
  label.htmlFor = 'mine';
  const form = el('form', '', label, box, el('div', 'choices', button('Hand it in', 'act', null, 'submit'), button('It isn’t in the handbook', 'other', () => submit(NOT_THERE))));
  form.addEventListener('submit', (event) => { event.preventDefault(); submit(box.value); });
  $('desk').replaceChildren(el('p', 'count', `Question ${answers.length + 1} of ${total}`), form);
  if (answers.length) box.focus({ preventScroll: true });
}

function drawMark() {
  const question = exam.questions[answers.length - 1];
  const mine = answers.at(-1);
  const line = (name, text, ok) => el('div', '', el('dt', '', bubble(ok), name), el('dd', '', text));
  const last = answers.length === total;
  const next = button(last ? 'See the results' : 'Next question', 'act', () => { marking = false; draw(); });
  $('desk').replaceChildren(el('p', 'count', `Question ${answers.length} of ${total}`), el('h3', '', question.question),
    el('dl', 'said', line('You', mine.text, mine.right), ...Object.entries(NAMES).map(([model, name]) => {
      const r = theirs(model, question.id);
      return line(name, r.predicted_answer.trim() || 'No answer', r.correct);
    })),
    el('p', '', el('b', '', 'Right answer: '), question.answer.replace(/\.?$/, '.')), next);
  next.focus({ preventScroll: true });
}

function drawResult() {
  const mine = answers.filter((a) => a.right).length;
  const scores = Object.entries(NAMES).map(([model, name]) => [name, exam.questions.filter((q) => theirs(model, q.id).correct).length]);
  const beaten = scores.filter(([, s]) => mine > s).map(([name]) => name);
  const list = new Intl.ListFormat('en').format(beaten);
  const title = Object.assign(el('h3', 'big', `You got ${words[mine]} of ${words[total]} right`), { tabIndex: -1 });
  const again = button('Take it again', 'act', () => { answers = []; draw(); });
  $('desk').replaceChildren(title, el('p', '', beaten.length ? `That beats ${list}.` : 'All three models did at least as well.'),
    el('p', '', `I put the questions the models found hardest into these ten, so their scores here are lower than on the full exam. On all 60 they got between ${Math.min(...all())} and ${Math.max(...all())} right.`),
    el('p', '', 'The marking is a simple program that looks for the key words, the same one the models faced. It can be too strict with an unusual wording. You had the whole handbook. They saw the four passages a search picked for each question.'), again);
  title.focus({ preventScroll: true });
}
const all = () => Object.keys(NAMES).map((model) => records.filter((r) => r.model === model && r.output_mode === 'json' && r.correct).length);

function draw() {
  tally();
  if (marking) drawMark();
  else if (answers.length === total) drawResult();
  else drawQuestion();
}

$('handbook').append(...exam.pages.flatMap((page) => page.split(/\n\s*\n/).map((part) => {
  const heading = /^Section \d+: (.*)$/.exec(part);
  if (heading) return el('h4', '', heading[1]);
  return el('p', '', part.replace(/\n/g, ' '));
})));
draw();
