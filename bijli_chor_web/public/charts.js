// The page's charts, drawn as SVG: houses, a line over time, and segments. No library.
const NS = 'http://www.w3.org/2000/svg';
export const COLOUR = { honest: 'var(--honest)', thief: 'var(--thief)', neighbour: 'var(--neighbour)' };

export function h(tag, props = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (k in el && k !== 'list') el[k] = v;
    else if (v !== undefined) el.setAttribute(k, v);
  }
  el.append(...kids.flat().filter((x) => x !== null && x !== undefined && x !== false));
  return el;
}
function s(tag, attrs = {}, ...kids) {
  const el = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== undefined) el.setAttribute(k, v);
  el.append(...kids);
  return el;
}
const minus = (t) => t.replace('-', '\u2212');
export const signed = (x, d = 1) => minus((x > 0 ? '+' : '') + x.toFixed(d));
export const plain = (x, d) => minus(x.toFixed(d));

// ---- tooltip: one for the page; the values lead, the names follow
const tip = document.getElementById('tip');
export function hideTip() { tip.hidden = true; }
function showTip(x, y, title, rows) {
  tip.replaceChildren(title, ...rows.map(([name, value, colour]) =>
    h('div', {}, colour ? h('i', { style: `background:${colour}` }) : null, h('b', {}, value), name)));
  tip.hidden = false;
  const r = tip.getBoundingClientRect();
  const left = x + 16 + r.width > innerWidth - 8 ? x - r.width - 16 : x + 16;
  tip.style.transform = `translate(${Math.max(8, left)}px, ${Math.min(Math.max(8, y - r.height - 10), innerHeight - r.height - 8)}px)`;
}
addEventListener('scroll', hideTip, { passive: true });

// ---- scales
function ticks(lo, hi, n = 5) {
  const raw = (hi - lo) / n, p = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * p).find((m) => m >= raw);
  const out = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return { step, values: out, digits: Math.max(0, -Math.floor(Math.log10(step) + 1e-9) + (/^[^1-9]*25/.test(step.toPrecision(3)) && step < 10 ? 1 : 0)) };
}
function yAxis(svg, y, t, left, right) {
  for (const v of t.values) {
    svg.append(s('line', { x1: left, x2: right, y1: y(v), y2: y(v), stroke: v === 0 ? '#8b93a0' : 'var(--hair)' }),
      s('text', { x: left - 8, y: y(v) + 4, 'text-anchor': 'end' }, plain(v, t.digits)));
  }
}
/** A bar from the zero line: square there, rounded at the data end. */
function bar(x, w, y0, y1, colour) {
  const r = Math.min(3, w / 2, Math.abs(y1 - y0)), d = y1 < y0 ? 1 : -1;
  return s('path', { fill: colour, d: `M${x},${y0}V${y1 + d * r}Q${x},${y1} ${x + r},${y1}H${x + w - r}Q${x + w},${y1} ${x + w},${y1 + d * r}V${y0}Z` });
}
const flag = (x, y) => s('path', { d: `M${x - 5.5},${y - 9}h11l-5.5,9z`, fill: 'var(--ink)' });
/** Redraws when the width changes, so text keeps its size on a phone. */
function fluid(label, draw) {
  const svg = s('svg', { role: 'img', 'aria-label': label });
  let last = 0;
  new ResizeObserver(([e]) => {
    const w = Math.round(e.contentRect.width);
    if (w > 0 && w !== last) { last = w; hideTip(); svg.replaceChildren(); svg.setAttribute('viewBox', `0 0 ${w} ${draw(svg, w)}`); }
  }).observe(svg);
  return svg;
}
function hover(target, title, rows) {
  const show = (e) => {
    const r = target.getBoundingClientRect();
    showTip(e.clientX || r.left + r.width / 2, e.clientY || r.top + 40, title, rows);
  };
  target.addEventListener('pointermove', show);
  target.addEventListener('pointerdown', show);
  target.addEventListener('pointerleave', hideTip);
}

// ---- legend and table
const mark = {
  box: (c) => s('svg', { viewBox: '0 0 12 12', 'aria-hidden': true }, s('rect', { width: 12, height: 12, rx: 2, fill: c })),
  line: (c) => s('svg', { viewBox: '0 0 20 12', 'aria-hidden': true }, s('line', { x1: 0, x2: 20, y1: 6, y2: 6, stroke: c, 'stroke-width': 2.5 })),
  dash: () => s('svg', { viewBox: '0 0 26 12', 'aria-hidden': true }, s('line', { x1: 0, x2: 26, y1: 6, y2: 6, stroke: 'var(--muted)', 'stroke-width': 1.5, 'stroke-dasharray': '6 4' })),
  flag: () => s('svg', { viewBox: '0 0 12 12', 'aria-hidden': true }, flag(6, 11)),
  range: () => s('svg', { viewBox: '0 0 6 12', 'aria-hidden': true }, s('line', { x1: 3, x2: 3, y1: 0, y2: 12, stroke: 'var(--ink)', 'stroke-width': 1.3 })),
};
const keys = (items) => h('ul', { className: 'keys' }, items.map(([kind, text, colour]) => h('li', {}, mark[kind](colour), text)));
export function table(head, rows, left = 1) {
  const cls = (i) => (i < left ? 'left' : '');
  return h('table', {}, h('thead', {}, h('tr', {}, head.map((t, i) => h('th', { className: cls(i), scope: 'col' }, t)))),
    h('tbody', {}, rows.map((r) => h('tr', {}, r.map((v, i) => h('td', { className: cls(i) }, v))))));
}
const numbers = (make) => {
  const d = h('details', {}, h('summary', {}, 'Show the numbers'));
  d.addEventListener('toggle', () => { if (d.open && d.children.length === 1) d.append(h('div', { className: 'scroll', tabIndex: 0 }, make())); });
  return d;
};

// ---- one bar per house
export function houseChart({ names, chart, thief, neighbour, title, caption, limitText = 'Flag line, 15% above the median' }) {
  const LIMIT = 15, { value, lo, hi } = chart, flagged = new Set(chart.flagged);
  const num = (n) => +n.replace(/\D/g, '');
  const order = names.map((_, i) => i).sort((a, b) => num(names[a]) - num(names[b]));
  const role = (i) => (i === thief ? 'thief' : i === neighbour ? 'neighbour' : 'honest');
  const ROLE = { honest: 'Honest house', thief: 'Thief', neighbour: 'Copied neighbour' };
  const has = (i) => role(i) !== 'honest';
  const rows = (i) => [[title, `${signed(value[i])}%`], ...(lo ? [['-2 standard errors', `${signed(lo[i])}%`], ['+2 standard errors', `${signed(hi[i])}%`]].map(([a, b]) => [a.replace('-', '\u2212'), b]) : []),
    ['', flagged.has(i) ? 'Flagged' : 'Not flagged']];

  const svg = fluid(`${title}. Highest: ${names[order.reduce((a, b) => (value[b] > value[a] ? b : a))]}. Flagged: ${[...flagged].map((i) => names[i]).join(', ') || 'none'}.`, (svg, w) => {
    const H = 340, L = 46, R = w - 38, T = 52, B = H - 40, band = (R - L) / order.length, bw = Math.min(24, Math.max(2, band - Math.max(2, band * 0.22)));
    const top = Math.max(LIMIT * 1.2, ...value, ...(hi || [])), low = Math.min(0, ...value, ...(lo || []));
    const y = (v) => B - ((v - low) / (top - low)) * (B - T), t = ticks(low, top);
    yAxis(svg, y, t, L, R);
    const over = [], labels = [];
    order.forEach((i, n) => {
      const x = L + n * band, mid = x + band / 2;
      svg.append(bar(mid - bw / 2, bw, y(0), y(value[i]), COLOUR[role(i)]));
      if (lo) over.push(s('line', { x1: mid, x2: mid, y1: y(lo[i]), y2: y(hi[i]), stroke: 'var(--ink)', 'stroke-width': 1.2, 'stroke-opacity': 0.75 }));
      let tipY = y(Math.max(0, value[i], hi ? hi[i] : 0)) - 5;
      if (flagged.has(i)) { over.push(flag(mid, tipY)); tipY -= 12; }
      if (has(i)) labels.push({ x: mid, y: tipY - 2, text: role(i), half: role(i) === 'thief' ? 17 : 31 });
      if (band >= 14 || has(i) || flagged.has(i)) {
        svg.append(s('text', { x: mid, y: B + 17, 'text-anchor': 'middle', class: has(i) || flagged.has(i) ? 'strong' : undefined, style: 'font-size:11px' }, String(num(names[i]))));
      }
    });
    svg.append(s('line', { x1: L, x2: R, y1: y(LIMIT), y2: y(LIMIT), stroke: 'var(--muted)', 'stroke-width': 1.5, 'stroke-dasharray': '6 4' }),
      s('text', { x: R + 5, y: y(LIMIT) + 4 }, `${LIMIT}%`), ...over);
    labels.sort((a, b) => a.x - b.x);
    if (labels.length === 2 && labels[1].x - labels[0].x < labels[0].half + labels[1].half + 6 && Math.abs(labels[0].y - labels[1].y) < 15) {
      const up = labels[0].y < labels[1].y ? 0 : 1;
      labels[up].y = labels[1 - up].y - 15;
    }
    for (const l of labels) svg.append(s('text', { x: Math.min(Math.max(l.x, L + l.half), R - l.half), y: l.y, 'text-anchor': 'middle', class: 'strong' }, l.text));
    svg.append(s('text', { x: (L + R) / 2, y: H - 5, 'text-anchor': 'middle' }, 'House number'), s('text', { x: 0, y: 14 }, title));
    order.forEach((i, n) => {
      const hit = s('rect', { class: 'band', x: L + n * band, y: T - 14, width: band, height: B - T + 14, fill: 'transparent' });
      hover(hit, `${names[i]}, ${ROLE[role(i)].toLowerCase()}`, rows(i));
      svg.append(hit);
    });
    return H;
  });
  return h('figure', {},
    keys([['box', 'Honest house', COLOUR.honest], ['box', 'Thief', COLOUR.thief], neighbour != null && ['box', 'Copied neighbour', COLOUR.neighbour],
      lo && ['range', '± 2 standard errors'], ['dash', limitText], flagged.size && ['flag', 'Flagged by the rule']].filter(Boolean)),
    svg, caption && h('figcaption', {}, caption),
    numbers(() => table(['House', 'Role', title, ...(lo ? ['\u22122 se', '+2 se'] : []), 'Flagged'],
      order.map((i) => [names[i], ROLE[role(i)], signed(value[i], 2), ...(lo ? [signed(lo[i], 2), signed(hi[i], 2)] : []), flagged.has(i) ? 'yes' : 'no']), 2)));
}

// ---- lines over one week
export function lineChart({ start, halfhours, series, title, height, digits }) {
  const t0 = Date.parse(start), at = halfhours.map((n) => t0 + n * 18e5);
  const day = new Intl.DateTimeFormat('en-GB', { weekday: 'short', day: 'numeric', month: 'short', timeZone: 'UTC' });
  const clock = new Intl.DateTimeFormat('en-GB', { weekday: 'short', day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit', timeZone: 'UTC' });
  const svg = fluid(`${title} over one week`, (svg, w) => {
    const L = 46, R = w - 8, T = 28, B = height - 24, all = series.flatMap((q) => q.values);
    const low = Math.min(0, ...all), top = Math.max(...all);
    const y = (v) => B - ((v - low) / (top - low)) * (B - T), x = (ms) => L + ((ms - at[0]) / (at.at(-1) - at[0])) * (R - L);
    yAxis(svg, y, ticks(low, top, height > 200 ? 5 : 3), L, R);
    const DAY = 864e5, every = (R - L) / ((at.at(-1) - at[0]) / DAY) < 74 ? 2 : 1;
    for (let d = Math.ceil(at[0] / DAY) * DAY, n = 0; d <= at.at(-1); d += DAY, n++) {
      if (n % every || x(d) > R - 26) continue;
      svg.append(s('line', { x1: x(d), x2: x(d), y1: B, y2: B + 5, stroke: '#8b93a0' }), s('text', { x: Math.max(x(d), L + 20), y: B + 19, 'text-anchor': 'middle' }, day.format(d)));
    }
    for (const q of series) svg.append(s('path', { d: 'M' + q.values.map((v, i) => `${x(at[i]).toFixed(1)},${y(v).toFixed(1)}`).join('L'), fill: 'none', stroke: q.colour, 'stroke-width': 2, 'stroke-linejoin': 'round' }));
    svg.append(s('text', { x: 0, y: 14 }, title));
    const hair = s('line', { y1: T, y2: B, stroke: 'var(--muted)' }), dots = series.map((q) => s('circle', { r: 4.5, fill: q.colour, stroke: '#fff', 'stroke-width': 2 }));
    const cursor = s('g', { visibility: 'hidden' }, hair, ...dots), hit = s('rect', { x: L, y: T, width: R - L, height: B - T, fill: 'transparent' });
    svg.append(cursor, hit);
    const move = (e) => {
      const px = e.clientX - svg.getBoundingClientRect().left, ms = at[0] + ((px - L) / (R - L)) * (at.at(-1) - at[0]);
      const i = at.reduce((best, v, n) => (Math.abs(v - ms) < Math.abs(at[best] - ms) ? n : best), 0);
      hair.setAttribute('x1', x(at[i])); hair.setAttribute('x2', x(at[i]));
      dots.forEach((d, n) => { d.setAttribute('cx', x(at[i])); d.setAttribute('cy', y(series[n].values[i])); });
      cursor.setAttribute('visibility', 'visible');
      showTip(e.clientX, e.clientY, clock.format(at[i]), series.map((q) => [q.name, `${plain(q.values[i], digits)} kW`, q.colour]));
    };
    hit.addEventListener('pointermove', move); hit.addEventListener('pointerdown', move);
    hit.addEventListener('pointerleave', () => { cursor.setAttribute('visibility', 'hidden'); hideTip(); });
    return height;
  });
  return h('figure', {}, series.length > 1 && keys(series.map((q) => ['line', q.name, q.colour])), svg,
    numbers(() => table(['Half-hour', ...series.map((q) => `${q.name} (kW)`)], at.map((ms, i) => [clock.format(ms), ...series.map((q) => plain(q.values[i], digits))]))));
}

// ---- one bar per protected segment
export function segmentChart({ share, homes, thief, lit, threshold }) {
  const title = 'Unexplained energy (%)';
  const svg = fluid(`${title} per segment. Alarm on: ${lit.map((i) => `segment ${i + 1}`).join(', ') || 'none'}.`, (svg, w) => {
    const H = 250, L = 46, R = w - 52, T = 40, B = H - 38, band = (R - L) / share.length, bw = Math.min(24, band * 0.7);
    const top = Math.max(threshold * 1.3, ...share), low = Math.min(0, ...share);
    const y = (v) => B - ((v - low) / (top - low)) * (B - T);
    yAxis(svg, y, ticks(low, top, 4), L, R);
    share.forEach((v, i) => {
      const mid = L + (i + 0.5) * band;
      svg.append(bar(mid - bw / 2, bw, y(0), y(v), i === thief ? COLOUR.thief : COLOUR.honest),
        s('text', { x: mid, y: B + 17, 'text-anchor': 'middle', class: i === thief ? 'strong' : undefined }, String(i + 1)));
      if (lit.includes(i)) svg.append(flag(mid, y(Math.max(v, 0)) - 5));
    });
    svg.append(s('line', { x1: L, x2: R, y1: y(threshold), y2: y(threshold), stroke: 'var(--muted)', 'stroke-width': 1.5, 'stroke-dasharray': '6 4' }),
      s('text', { x: R + 5, y: y(threshold) + 4 }, `${threshold.toFixed(2)}%`),
      s('text', { x: (L + R) / 2, y: H - 3, 'text-anchor': 'middle' }, 'Segment'), s('text', { x: 0, y: 14 }, title));
    share.forEach((v, i) => {
      const hit = s('rect', { class: 'band', x: L + i * band, y: T - 14, width: band, height: B - T + 14, fill: 'transparent' });
      hover(hit, `Segment ${i + 1}${i === thief ? ', with the thief' : ''}`, [['unexplained', `${signed(v, 2)}%`], ['', lit.includes(i) ? 'Alarm' : 'No alarm'], [homes[i].join(', '), '']]);
      svg.append(hit);
    });
    return H;
  });
  return h('figure', {}, keys([['box', 'Segment with the thief', COLOUR.thief], ['box', 'Other segments', COLOUR.honest], ['dash', 'Alarm line'], lit.length && ['flag', 'Alarm']].filter(Boolean)), svg,
    h('figcaption', {}, 'The threshold was set on 60 separate honest streets, never on this one.'),
    numbers(() => table(['Segment', 'Homes', title, 'Alarm'], share.map((v, i) => [`Segment ${i + 1}`, homes[i].join(', '), signed(v, 2), lit.includes(i) ? 'yes' : 'no']), 2)));
}
