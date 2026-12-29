/** Interface for the interpretability lab and the active lesson marker. */
import { transformer, repeated, accuracy } from './induction.js';

const $ = (id) => document.getElementById(id);
const HEADS = ['0.0', '0.1', '1.0', '1.1'];
const SYMBOLS = 'ABCDEFGHIJKLMNOPQRST';

export async function interpretability() {
  let model;
  try {
    const res = await fetch('model/induction.json');
    if (!res.ok) throw new Error(res.status);
    model = await res.json();
  } catch {
    $('ablation').textContent = 'The model could not be loaded. Reload the page to try again.';
    return;
  }
  const off = new Set();
  let seed = 11;
  const full = accuracy(model, off);

  function draw() {
    const period = Number($('period').value);
    $('periodOut').textContent = period;
    const tokens = repeated(period, seed);
    const { logits, attn } = transformer(model, tokens, off);
    $('tape').replaceChildren(...tokens.map((t, i) => {
      const cell = document.createElement('span');
      const guess = logits[i].indexOf(Math.max(...logits[i]));
      const scored = i + 1 >= period;
      cell.textContent = SYMBOLS[t];
      if (scored) cell.className = guess === tokens[(i + 1) % period] ? 'hit' : 'miss';
      cell.title = scored ? `Predicts ${SYMBOLS[guess]} next` : 'Next symbol is new, so it cannot be predicted';
      return cell;
    }));
    for (const head of HEADS) {
      const canvas = $(`head-${head}`);
      const c = canvas.getContext('2d');
      const size = canvas.width / 19;
      c.clearRect(0, 0, canvas.width, canvas.height);
      c.font = '12px system-ui';
      c.textAlign = 'center';
      tokens.forEach((t, i) => {
        c.fillStyle = '#171a3a';
        c.fillText(SYMBOLS[t], size / 2, (i + 1.7) * size);
        c.fillText(SYMBOLS[t], (i + 1.5) * size, size * 0.7);
        attn[head][i].forEach((w, j) => {
          c.fillStyle = off.has(head) ? '#e3e3ea' : `rgba(67,56,202,${Math.sqrt(w)})`;
          if (j <= i) c.fillRect((j + 1) * size, (i + 1) * size, size - 1, size - 1);
        });
      });
      canvas.onpointermove = canvas.onclick = (e) => {
        const r = canvas.getBoundingClientRect();
        const j = Math.floor(((e.clientX - r.left) / r.width) * 19) - 1;
        const i = Math.floor(((e.clientY - r.top) / r.height) * 19) - 1;
        if (i < 0 || j < 0 || j > i || i >= 18) return;
        $('cell').textContent = off.has(head) ? `Head ${head} is switched off.`
          : `Head ${head}: position ${i + 1} (${SYMBOLS[tokens[i]]}) puts ${(100 * attn[head][i][j]).toFixed(0)}% of its attention on position ${j + 1} (${SYMBOLS[tokens[j]]}).`;
      };
    }
  }

  function score() {
    const now = off.size ? accuracy(model, off) : full;
    $('ablation').dataset.accuracy = now;
    $('ablation').textContent = `Accuracy on 100 sequences: ${(100 * now).toFixed(1)}% (all heads on: ${(100 * full).toFixed(1)}%, random guess: 5%).`;
  }

  for (const button of document.querySelectorAll('[data-head]')) {
    button.onclick = () => {
      const head = button.dataset.head;
      if (!off.delete(head)) off.add(head);
      button.setAttribute('aria-pressed', String(!off.has(head)));
      button.textContent = `Head ${head}: ${off.has(head) ? 'off' : 'on'}`;
      score();
      draw();
    };
  }
  $('period').oninput = draw;
  $('shuffle').onclick = () => { seed += 1; draw(); };
  draw();
  score();
}

/** Marks the lesson currently on screen in the navigation. */
export function trackSection() {
  const observer = new IntersectionObserver((entries) => {
    for (const e of entries.filter((x) => x.isIntersecting)) {
      for (const a of document.querySelectorAll('nav a')) a.toggleAttribute('aria-current', a.hash === `#${e.target.id}`);
    }
  }, { rootMargin: '-30% 0px -60% 0px' });
  document.querySelectorAll('main section[id]').forEach((s) => observer.observe(s));
}
