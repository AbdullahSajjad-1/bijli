// The page: controls on the left, answers from /api (our Python solver) on the right.
import { h, houseChart, lineChart, segmentChart, table, signed, hideTip } from '/charts.js';

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const presolve = params.get('solve') === '1';
const state = { seed: 2026, G: 8, loss: 0.1, act: 0, street: null, handed: null };      // handed: a theft passed on from another act

/** Text with **bold** and k_i parts, as safe nodes. */
const rich = (text) => text.split('**').flatMap((t, i) => (i % 2 ? h('b', {}, t) : lower(t)));
const lower = (text) => text.split(/(?<=\b[kqm])_(new|[ij])/).map((t, i) => (i % 2 ? h('sub', {}, t) : t));
const para = (text, props) => h('p', props, rich(text));
/** Fixed markup written in this file (equations). Never used for anything that came from the server as text. */
const markup = (html) => { const t = document.createElement('template'); t.innerHTML = html; return t.content; };

async function ask(get, args = {}) {
  let r;
  try {
    r = await fetch('/api?' + new URLSearchParams({ get, ...args }), { signal: AbortSignal.timeout(40000) });
  } catch {
    throw new Error('Could not reach the server. Check the internet connection and try again.');
  }
  const answer = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(answer.error ? `The server refused this: ${answer.error}.` : 'The server had a problem. Try again in a moment.');
  return answer;
}

// ---- controls
let ids = 0;
function select(label, options, value, onchange) {
  const id = `c${ids++}`;
  const el = h('select', { id, onchange: () => onchange(+el.value) }, options.map(([v, text]) => h('option', { value: v }, text)));
  el.value = value;
  return h('div', {}, h('label', { htmlFor: id }, label), el);
}
const houses = (label, value, onchange, skip) => select(label, state.street.names.map((n, i) => [i, n]).filter(([i]) => i !== skip), value, onchange);
function slider(label, [min, max, step], value, show, onchange) {
  const id = `c${ids++}`, out = h('output', { htmlFor: id }, show(value));
  const el = h('input', { id, type: 'range', min, max, step, oninput: () => { out.textContent = show(+el.value); el.setAttribute('aria-valuetext', show(+el.value)); }, onchange: () => onchange(+el.value) });
  el.value = value;
  el.setAttribute('aria-valuetext', show(value));
  return h('div', {}, h('div', { className: 'range-top' }, h('label', { htmlFor: id }, label), out), el);
}
function radios(label, options, value, onchange) {
  const name = `c${ids++}`;
  return h('fieldset', {}, h('legend', {}, label), options.map(([v, text]) =>
    h('label', { className: 'pick' }, h('input', { type: 'radio', name, checked: v === value, onchange: () => onchange(v) }), text)));
}

// ---- answers
const ICON = { good: '<circle cx="12" cy="12" r="9"/><path d="m8 12.4 2.8 2.8L16.2 9.6"/>', bad: '<path d="M12 3.5 21.5 20h-19z"/><path d="M12 10v4.6M12 17.2v.3"/>',
  unseen: '<path d="M3 12s3.4-6 9-6 9 6 9 6-3.4 6-9 6-9-6-9-6zM4.5 19.5l15-15"/>' };
const icon = (kind) => markup(`<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICON[kind]}</svg>`);
/** The answer; when the thief got away it also says why, and what would catch it (worded by the server, in explain.py). */
const verdict = ({ kind, title, text, why, fix }, action) => h('div', { className: `verdict ${kind}`, role: 'status' }, icon(kind), h('div', {},
  title && h('p', { className: 'result' }, title), text && para(text), why && para(`**Why:** ${why}`), fix && para(`**What would catch it:** ${fix}`), action));
/** Brings the answer into view if any of it is off the screen, so nobody has to go looking for it. */
const reveal = (el) => el?.scrollIntoView({ block: 'nearest', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
const waiting = (text) => h('div', { className: 'waiting' }, para(text));
const facts = (rows) => h('dl', { className: 'facts' }, rows.map(([name, value, note]) => h('div', {}, h('dt', {}, name), h('dd', {}, value, note && h('small', {}, note)))));
const theory = (...items) => h('details', { className: 'theory' }, h('summary', {}, 'The linear algebra in this act'), items.length > 1 ? h('ul', {}, items.map((t) => h('li', {}, rich(t)))) : para(items[0]));
function problem(e, retry) {
  return h('div', { className: 'verdict bad', role: 'alert' }, icon('bad'), h('div', {}, h('p', {}, e.message), h('button', { className: 'quiet', style: 'margin-top:10px', onclick: retry }, 'Try again')));
}
/** Keeps only the newest answer: a slow old one never overwrites a newer choice. */
function slot(box) {
  let turn = 0;
  const run = async (work, draw) => {
    const mine = ++turn;
    box.classList.add('stale');
    try {
      const a = await work();
      if (mine === turn) box.replaceChildren(...draw(a).filter(Boolean));
    } catch (e) {
      if (mine === turn) box.replaceChildren(problem(e, () => run(work, draw)));
    }
    if (mine === turn) box.classList.remove('stale');
  };
  run.clear = (...nodes) => { turn++; box.classList.remove('stale'); box.replaceChildren(...nodes); };
  return run;
}

/** A section with controls on the left. The answer takes the place of `idle`, at the top beside the button; `below` stays under it. */
function act({ title, controls, button = 'Solve', idle, below, solve, notes }) {
  const left = h('div', { className: 'controls' }), answer = h('div', { className: 'answer' }), under = h('div', { className: 'answer' });
  const run = slot(answer), runUnder = slot(under), handed = state.handed;
  state.handed = null;
  const go = h('button', { className: 'solve', onclick: async (e) => {
    if (go.getAttribute('aria-disabled')) return;
    go.setAttribute('aria-disabled', 'true'); go.textContent = 'Solving...';
    await run(solve.ask, solve.draw);
    go.removeAttribute('aria-disabled'); go.textContent = button;
    if (e.isTrusted || handed) reveal(answer.querySelector('.verdict'));
  } }, button);
  const refresh = () => {
    left.replaceChildren(h('h2', {}, title), ...controls(changed).filter(Boolean), go);
    if (below) runUnder(below.ask, below.draw);
    run.clear(waiting(idle()));
  };
  function changed() {
    const at = [...left.querySelectorAll('input,select')].indexOf(document.activeElement);
    refresh();
    if (at >= 0) left.querySelectorAll('input,select')[at]?.focus();      // the controls were rebuilt: keep the keyboard's place
  }
  refresh();
  if (presolve || handed) go.click();
  return [h('div', { className: 'act' }, left, h('div', {}, answer, under)), notes];
}

const SCORE = 'Score above the street median (%)';
const scores = (chart, who, title = SCORE) => houseChart({ names: state.street.names, chart, title, ...who });
const near = () => state.street.segments[state.G];
const street = () => ({ seed: state.seed, G: state.G });
const kw = (x) => x.toFixed(2);

// ---------------------------------------------------------------------------------------------
// The sections
// ---------------------------------------------------------------------------------------------
const row = (...cells) => `<mtr>${cells.map((c, i) => `<mtd style="text-align:${i === cells.length - 1 ? 'left' : 'right'};padding:.18em .12em">${c}</mtd>`).join('')}</mtr>`;
const n = (x) => `<mn>${x}</mn>`, v = (c, x) => `<mrow>${c === 1 ? '<mphantom><mn>1</mn></mphantom>' : n(c)}<mi>${x}</mi></mrow>`, plus = '<mo>+</mo>', eq = (x) => `<mrow><mo>=</mo>${n(x)}</mrow>`;
const sub = (a, b) => `<msub><mi>${a}</mi>${b}</msub>`;
const block = (body) => markup(`<math display="block">${body}</math>`);

function idea() {
  const box = h('div', { className: 'answer' }), S = state.street;
  slot(box)(() => (state.start?.street.seed === state.seed ? state.start.idea : ask('idea', { seed: state.seed })), (a) => {
    const term = (i) => `${sub('k', n(i))}${sub('m', n(i))}`, { R, c, k } = a.example, f = (x) => x.toFixed(2);
    return [h('div', { className: 'idea' },
      h('section', {},
        h('h2', {}, 'The transformer sees more than the meters report'),
        para(`One week on this street, with ${a.thief}'s meter slowed to show 60% of its use. The gap between the lines is line loss plus theft. Subtraction says how much is missing, but not who took it.`),
        lineChart({ start: a.start, halfhours: a.halfhours, title: 'Street load (kW)', height: 250, digits: 1, series: [
          { name: 'Transformer reading', values: a.transformer, colour: 'var(--honest)' }, { name: 'Sum of the house meters', values: a.meters, colour: 'var(--neighbour)' }] }),
        para(a.text, { style: 'margin-top:20px' }),
        lineChart({ start: a.start, halfhours: a.halfhours, title: 'Missing (kW)', height: 160, digits: 2, series: [{ name: 'Missing', values: a.gap, colour: 'var(--honest)' }] }),
        h('h3', {}, 'Give every house an unknown multiplier'),
        h('p', {}, 'Each half-hour becomes one equation:'),
        block(`<mrow><msub><mi>t</mi><mtext>half-hour</mtext></msub><mo>=</mo>${term(1)}${plus}${term(2)}${plus}<mo>⋯</mo>${plus}${term(S.homes)}${plus}<mi>c</mi></mrow>`),
        para(`A month gives **${S.equations.toLocaleString('en')} equations** in **${S.homes + 1} unknowns**: M k = t, solved by least squares. An honest house scores about 1 (a little more, because of line loss). A house that hides half its use scores about 2.`)),
      h('section', {},
        h('h2', {}, 'The 3-house example, solved by our QR'),
        table(['Half-hour', 'Meter A', 'Meter B', 'Meter C', 'Transformer'], [['1', '2', '1', '1', '5'], ['2', '1', '3', '2', '8'], ['3', '1', '1', '3', '8']]),
        h('p', { style: 'margin-top:16px' }, 'The meters add up to 4, 6 and 5, but the transformer saw 5, 8 and 8. Unknown multipliers a, b, c:'),
        block(`<mtable>${row(v(2, 'a'), plus, v(1, 'b'), plus, v(1, 'c'), eq(5))}${row(v(1, 'a'), plus, v(3, 'b'), plus, v(2, 'c'), eq(8))}${row(v(1, 'a'), plus, v(1, 'b'), plus, v(3, 'c'), eq(8))}</mtable>`),
        h('p', {}, 'Householder reflections turn it into a triangular system (R k = Qᵀt):'),
        block(`<mtable>${row(v(f(R[0][0]), 'a'), plus, v(f(R[0][1]), 'b'), plus, v(f(R[0][2]), 'c'), eq(f(c[0])))}${row('', '', v(f(R[1][1]), 'b'), plus, v(f(R[1][2]), 'c'), eq(f(c[1])))}${row('', '', '', '', v(f(R[2][2]), 'c'), eq(f(c[2])))}</mtable>`),
        para(`Back substitution: **c = ${k[2].toFixed(0)}, b = ${k[1].toFixed(0)}, a = ${k[0].toFixed(0)}**. House C uses twice what it reports.`)))];
  });
  return [box];
}

function naive() {
  const c = { thief: state.street.thief, shown: 60, twins: false };
  return act({
    title: 'Act 1: a naive thief',
    controls: (changed) => [
      houses('Who steals?', c.thief, (x) => { c.thief = x; changed(); }),
      slider('Their meter shows', [30, 95, 5], c.shown, (x) => `${x}% of real use`, (x) => { c.shown = x; changed(); }),
      h('div', {}, h('label', { className: 'pick' }, h('input', { type: 'checkbox', checked: c.twins, onchange: (e) => { c.twins = e.target.checked; changed(); } }), 'Add twin houses'),
        h('p', { className: 'note' }, 'Makes two other houses use electricity almost identically, so their scores cannot be told apart.'))],
    idle: () => `The meter readings and the transformer readings for ${state.street.equations.toLocaleString('en')} half-hours are in. Press **Solve** to find the honesty scores.`,
    solve: { ask: () => ask('act1', { ...street(), thief: c.thief, shown: c.shown, twins: +c.twins }),
      draw: (a) => [verdict(a.verdict), a.twins && verdict({ kind: 'unseen', text: a.twins }), facts(a.facts), scores(a.chart, { thief: c.thief })] },
    notes: theory('**Least squares.** No k fits all equations exactly, so we pick the k that makes ‖Mk − t‖ smallest: the residual is then perpendicular to every column, Mᵀr = 0.',
      '**Householder QR.** M = QR with Q orthogonal, so ‖Mk − t‖ = ‖Rk − Qᵀt‖ plus a part no k can change. Solve Rk = Qᵀt by back substitution.',
      '**Confidence.** Scores have covariance σ²(RᵀR)⁻¹; the thin lines on the bars are ± 2 standard errors.',
      '**The flag rule.** A house is flagged if its score is above 1.15 × the median, and more than 3 standard errors above it.',
      '**SVD.** A tiny smallest singular value means some houses\' columns almost cancel: their scores cannot be separated.'),
  });
}

function smart() {
  const c = { kind: 'steady', thief: state.street.thief, size: 1, share: 0.5 };
  c.neighbour = near().elsewhere[c.thief];
  const who = () => ({ thief: c.thief, neighbour: c.kind === 'copy' ? c.neighbour : null });
  const sameSegment = () => c.kind === 'copy' && near().of[c.thief] === near().of[c.neighbour];
  const tryAct3 = () => h('button', { type: 'button', className: 'quiet', onclick: () => {
    state.handed = { kind: c.kind === 'copy' ? 'elsewhere' : 'steady', thief: c.thief };
    show(3);
    $('main').focus({ preventScroll: true });
  } }, `Try ${state.street.names[c.thief]} in Act 3`);
  const args = (solved) => ({ ...street(), kind: c.kind, thief: c.thief, solved, ...(c.kind === 'copy' ? { neighbour: c.neighbour, strength: c.share } : { strength: c.size }) });
  return act({
    title: 'Act 2: a smart thief',
    controls: (changed) => [
      radios('What does the thief do?', [['steady', 'Hangs a steady kunda load'], ['copy', 'Hides a load shaped like a neighbour\'s']], c.kind, (x) => { c.kind = x; changed(); }),
      houses('Who steals?', c.thief, (x) => { c.thief = x; c.neighbour = near().elsewhere[x]; changed(); }),
      ...(c.kind === 'steady'
        ? [slider('Hook load', [0.25, 2, 0.25], c.size, (x) => `${x.toFixed(2)} × own use`, (x) => { c.size = x; changed(); }),
          h('p', { className: 'note' }, `That is a steady ${kw(c.size * state.street.use[c.thief])} kW, day and night.`)]
        : [houses('Whose usage is copied?', c.neighbour, (x) => { c.neighbour = x; changed(); }, c.thief),
          slider('Share of it copied', [0.2, 1, 0.1], c.share, (x) => `${Math.round(100 * x)}%`, (x) => { c.share = x; changed(); })])],
    below: { ask: () => ask('act2', args(0)), draw: (a) => [
      h('h3', {}, 'What theory predicts for each score'),
      para('The rise of score i is Δk_i = q_iᵀh / ‖q_i‖², where h is the stolen energy and q_i is the part of house i\'s usage that no other column explains (Frisch-Waugh-Lovell).'),
      houseChart({ names: state.street.names, chart: a.chart, ...who(), title: 'Predicted rise (%)', limitText: 'A rise above 15% would be flagged', caption: 'Theory only: this chart uses no fitted data.' })] },
    idle: () => 'Press **Solve** to see whether the detector agrees with the theory below.',
    solve: { ask: () => ask('act2', args(1)), draw: (a) => [verdict(a.verdict, a.verdict.fix && !sameSegment() && tryAct3()), scores(a.chart, who())] },
    notes: theory('**Why a steady load is invisible.** The hook adds c·**1** to t. The all-ones vector is itself a column of M, so least squares moves only the fixed-loss term by c: k_new = (MᵀM)⁻¹Mᵀ(t + c·**1**) = k + c·e. No score and no residual changes.',
      '**Why a copied load frames the neighbour.** h = α·m_j lies in house j\'s column, so it raises k_j by α and nobody else\'s score.',
      '**No threshold can fix this.** Two causes that produce the same vector cannot be separated by any estimator. Only a new, independent measurement adds the missing direction (Act 3).'),
  });
}

function protectedMeters() {
  const c = { kind: 'steady', thief: state.street.thief, ...state.handed };
  const other = () => (c.kind === 'steady' ? null : near()[c.kind][c.thief]);
  return act({
    title: 'Act 3: protected meters', button: 'Switch on protected meters',
    controls: (changed) => {
      const { names, use } = state.street, Z = near(), j = other();
      return [
        radios('The theft', [['steady', 'Steady kunda load'], ['elsewhere', 'Copied neighbour on another segment'], ['same', 'Copied neighbour on the same segment']], c.kind, (x) => { c.kind = x; changed(); }),
        houses('Who steals?', c.thief, (x) => { c.thief = x; changed(); }),
        h('p', { className: 'note' }, c.kind === 'steady' ? `A steady ${kw(use[c.thief])} kW hook on segment ${Z.of[c.thief] + 1}.`
          : j === null ? `${names[c.thief]} is alone on its segment, so there is no neighbour to copy.`
            : `${names[c.thief]} copies half of ${names[j]}'s usage (segment ${Z.of[j] + 1}; the thief is on segment ${Z.of[c.thief] + 1}).`),
        select('Segment meters on the street', [2, 4, 8].map((x) => [x, x]), state.G, (x) => { state.G = x; changed(); }),
        select('Line loss computed to within', [[0.1, '10%'], [0.25, '25%']], state.loss, (x) => { state.loss = x; changed(); })];
    },
    idle: () => 'Without protected meters, this theft is invisible (Act 2). Press **Switch on protected meters**.',
    solve: { ask: () => ask('act3', { ...street(), loss: state.loss, kind: c.kind, thief: c.thief }), draw: (a) => [
      verdict(a.verdict),
      h('h3', {}, 'The alarm on each segment'), h('p', {}, 'Energy left over after computed line loss and every meter\'s score.'), segmentChart(a.segments),
      h('h3', {}, 'Scores, each segment solved on its own'), scores(a.chart, { thief: c.thief, neighbour: a.neighbour }, 'Score above the median (%)')] },
    notes: theory('**New rows.** Segment meters see A·s, where A has one row per meter. With the transformer alone rank(A) = 1: only the total is known. With G segment meters rank(A) = G: a theft can be placed on a segment, never on a house inside it.',
      '**Block least squares.** M becomes block diagonal, so each segment is solved on its own with the same QR, and fewer houses compete for each theft.',
      '**Computed loss.** The fit cannot tell fixed loss from a steady theft (both are the 1s column), so line loss is removed using the law the utility computes, and what is left is tested.',
      '**The limit.** A copied neighbour on the same segment is still in the same column space: no test sees it.'),
  });
}

function perfect() {
  const c = { thief: state.street.thief, share: 0.4 };
  c.neighbour = near().elsewhere[c.thief];
  return act({
    title: 'The perfect crime',
    controls: (changed) => [
      houses('Who steals?', c.thief, (x) => { c.thief = x; c.neighbour = near().elsewhere[x]; changed(); }),
      houses('Whose meter carries the stolen usage?', c.neighbour, (x) => { c.neighbour = x; changed(); }, c.thief),
      slider('Share of the thief\'s usage moved', [0.1, 0.6, 0.05], c.share, (x) => `${Math.round(100 * x)}%`, (x) => { c.share = x; changed(); })],
    idle: () => 'The thief rewires so that part of their usage runs through the neighbour\'s meter. Every reading still adds up. Press **Solve**.',
    solve: { ask: () => ask('crime', { ...street(), thief: c.thief, neighbour: c.neighbour, share: c.share }),
      draw: (a) => [verdict(a.verdict), h('h3', {}, 'With real noise and line loss'), scores(a.chart, { thief: c.thief, neighbour: c.neighbour })] },
    notes: theory('If the tampered readings still add up, then M·**1** = t exactly (plus the loss terms), so k = **1** has zero residual and is a least squares solution. M has full column rank, so it is the only one: every house scores 1. The neighbour is the victim, and nothing in t can show it.'),
  });
}

function grid() {
  const c = { meter: 3, bus: 6, shift: 0.2 }, box = h('div', { className: 'answer' }), run = slot(box), left = h('div', { className: 'controls' });
  const load = (changed) => run(() => ask('grid', c), (a) => {
    if (!left.children.length) left.append(h('h2', {}, 'Grid finale'),
      para('The IEEE 14-bus test grid. The operator estimates the voltage angle at every bus from 34 meters by weighted least squares, and raises an alarm when the residual is too big.', { className: 'note' }),
      select('Naive attack: tamper with one meter', a.meters.map((m, i) => [i, m]), c.meter, (x) => { c.meter = x; load(1); }),
      select('Stealthy attack: shift the angle at bus', Array.from({ length: 13 }, (_, i) => [i + 2, i + 2]), c.bus, (x) => { c.bus = x; load(2); }),
      slider('Shift by', [0.05, 0.5, 0.05], c.shift, (x) => `${x.toFixed(2)} radians`, (x) => { c.shift = x; load(2); }));
    return [...a.cases.map(([name, , J, alarm, quiet], i) => verdict({ kind: alarm ? 'bad' : i === 2 ? 'unseen' : 'good', text: `${name}: **${J}**. ${alarm ? 'ALARM' : quiet}.`, ...(i === 2 && !alarm && a.stealth) })),
      para(a.text), h('h3', {}, `The ${a.changed.length} meters the attacker changes`), para(`a = Hc: only meters next to bus ${c.bus}.`),
      table(['Meter', 'Change (per unit)'], a.changed.map(([m, x]) => [m, signed(x, 3)]))];
  }).then(() => changed && reveal(box.querySelectorAll('.verdict')[changed]));      // the answer this control changes
  load();
  return [h('div', { className: 'act' }, left, box),
    theory('The fitted readings are Kz with the hat matrix K = H(HᵀWH)⁻¹HᵀW, and (I − K)H = 0. So for any c, r(z + Hc) = r(z): an attack that lies in the column space of H moves the estimate and leaves the alarm exactly where it was. It is the kunda proof again, at the scale of a national grid (Liu, Ning and Reiter, ACM CCS 2009).')];
}

// ---------------------------------------------------------------------------------------------
// The page
// ---------------------------------------------------------------------------------------------
const ACTS = [['The idea', idea], ['Act 1: naive thief', naive], ['Act 2: smart thief', smart], ['Act 3: protected meters', protectedMeters], ['Perfect crime', perfect], ['Grid finale', grid]];

function show(i) {
  state.act = i;
  hideTip();
  [...$('tabs').children].forEach((b, k) => (k === i ? b.setAttribute('aria-current', 'page') : b.removeAttribute('aria-current')));
  $('main').replaceChildren(...ACTS[i][1]().filter(Boolean));
  const q = new URLSearchParams({ ...(state.seed !== 2026 && { seed: state.seed }), ...(i && { act: i }) }).toString();
  history.replaceState(null, '', q ? `?${q}` : location.pathname);
}

const main = slot($('main'));
async function move(seed) {
  await main(() => (seed === 2026 && state.start ? state.start.street : ask('street', { seed })), (S) => {
    Object.assign(state, { seed, street: S });
    $('seed').value = seed;
    $('facts').replaceChildren(...facts([['Homes on the street', S.homes], ['Equations', S.equations.toLocaleString('en'), 'One per half-hour'],
      ['Unknowns', S.homes + 1, 'One score per house, plus fixed loss'], ['Solver', 'Own QR', 'Householder, written from scratch']]).children);
    $('source').textContent = `${S.homes} real homes from PRECON (LUMS), ${S.dates}. Theft, line loss, noise and segment meters are simulated, so the truth is always known.`;
    queueMicrotask(() => show(state.act));
    return [];
  });
}

$('tabs').append(...ACTS.map(([name], i) => h('button', { type: 'button', onclick: () => state.street && show(i) }, name)));
$('street-form').addEventListener('submit', (e) => { e.preventDefault(); move(+$('seed').value); });
$('seed').addEventListener('change', () => { if ($('seed').reportValidity()) move(+$('seed').value); });
$('random').addEventListener('click', () => move(Math.floor(Math.random() * 100000)));

const whole = (name, max, other) => { const x = params.get(name); return /^\d{1,5}$/.test(x ?? '') && +x <= max ? +x : other; };
state.act = whole('act', ACTS.length - 1, 0);
const seed = whole('seed', 99999, 2026);
ask('warm').catch(() => {});                              // wakes the server while the visitor reads
state.start = await fetch('/start.json').then((r) => (r.ok ? r.json() : null)).catch(() => null);
move(seed);
