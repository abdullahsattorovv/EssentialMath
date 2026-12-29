/** One experiment and one quiz question per lesson, with progress saved locally. */
const $ = (id) => document.getElementById(id);
const LESSONS = {
  optimizers: {
    task: 'Make plain gradient descent diverge on the bowl.',
    done: () => $('surf').value === 'valley' && $('scores').rows[0]?.cells[2].textContent === 'diverged',
    q: 'The bowl’s largest curvature is 25. Below which step size is gradient descent stable?',
    options: ['0.04', '0.08', '0.25'], answer: 1,
    why: 'The limit is 2/L, so 2/25 = 0.08.',
  },
  digits: {
    task: 'Draw a digit and get a prediction.',
    done: () => $('guess').textContent.startsWith('The model reads'),
    q: 'What did shift augmentation improve most?',
    options: ['Accuracy on shifted digits', 'Training speed', 'Number of classes'], answer: 0,
    why: 'Shifted accuracy rose from 46.0% to 96.6%, far more than clean accuracy.',
  },
  network: {
    task: 'Train on the spiral until test accuracy reaches 90%.',
    done: () => $('data').value === 'spiral' && Number($('stats').textContent.match(/test ([\d.]+)%/)?.[1]) >= 90,
    q: 'Why are some points held out from training?',
    options: ['To train faster', 'To estimate performance on unseen data', 'To balance the classes'], answer: 1,
    why: 'Training accuracy alone can reward memorisation.',
  },
  attention: {
    task: 'Turn on the causal mask.',
    done: () => $('causal').checked,
    q: 'Why divide attention scores by √d?',
    options: ['To save memory', 'To hide future words', 'To stop the softmax saturating'], answer: 2,
    why: 'Dot products grow with dimension, which pushes softmax toward one-hot rows.',
  },
  induction: {
    task: 'Switch off one head that drops accuracy below 50%.',
    done: () => Number($('ablation').dataset.accuracy) < 0.5 && document.querySelectorAll('[data-head][aria-pressed="false"]').length === 1,
    q: 'Switching off head 1.0 or head 1.1 alone does limited damage. What does that suggest?',
    options: ['Layer 1 is unused', 'The two heads partly back each other up', 'The model memorised the test set'], answer: 1,
    why: 'Removing one leaves the other to do much of the same job. Compare the result with both switched off.',
  },
  sampling: {
    task: 'Set the temperature to 0.3 or lower.',
    done: () => Number($('lmTemp').value) <= 0.3,
    q: 'As temperature approaches 0, sampling approaches…',
    options: ['Uniform random choice', 'Greedy decoding', 'Beam search'], answer: 1,
    why: 'Nearly all probability moves to the most likely token.',
  },
  rl: {
    task: 'Remove all randomness: set the slip probability to 0.',
    done: () => Number($('slip').value) === 0,
    q: 'What guarantees that value iteration converges when γ < 1?',
    options: ['The Bellman backup is a contraction', 'The grid is small', 'The policy is random'], answer: 0,
    why: 'Each sweep shrinks the max-norm error by at least a factor of γ.',
  },
};

export function lessons() {
  const KEY = 'gradient-lab-progress';
  let saved = [];
  try { saved = JSON.parse(localStorage.getItem(KEY)) ?? []; } catch { /* storage unavailable */ }
  const earned = new Set(saved);
  const total = Object.keys(LESSONS).length * 2;

  const show = () => {
    $('progress').max = total;
    $('progress').value = earned.size;
    $('progressText').textContent = `${earned.size} of ${total} complete`;
    for (const id of Object.keys(LESSONS)) {
      const task = $(`task-${id}`);
      task.classList.toggle('done', earned.has(`${id}:task`));
      task.querySelector('b').textContent = earned.has(`${id}:task`) ? 'Done' : 'Try it';
      document.querySelector(`nav a[href="#${id}"]`).classList.toggle('done', earned.has(`${id}:task`) && earned.has(`${id}:quiz`));
    }
  };
  const save = () => {
    try { localStorage.setItem(KEY, JSON.stringify([...earned])); } catch { /* keep in memory */ }
    show();
  };

  for (const [id, l] of Object.entries(LESSONS)) {
    const section = $(id);
    section.insertAdjacentHTML('beforeend', `
      <p class="task" id="task-${id}"><b>Try it</b> ${l.task}</p>
      <details><summary>Check your understanding</summary><p>${l.q}</p>
      <div class="row">${l.options.map((o) => `<button class="quiet">${o}</button>`).join('')}</div>
      <p class="feedback" aria-live="polite"></p></details>`);
    section.querySelectorAll('details button').forEach((button, i) => {
      button.onclick = () => {
        const right = i === l.answer;
        section.querySelector('.feedback').textContent = right ? `Correct. ${l.why}` : 'Not yet. Experiment above and try again.';
        if (right) { earned.add(`${id}:quiz`); save(); }
      };
    });
  }

  // Only check a lesson after the learner interacts with it, so defaults never count.
  for (const [id, l] of Object.entries(LESSONS)) {
    const section = $(id);
    let touched = false;
    const check = () => {
      if (touched && !earned.has(`${id}:task`) && l.done()) { earned.add(`${id}:task`); save(); }
    };
    for (const type of ['input', 'change', 'click', 'pointerup']) {
      section.addEventListener(type, () => { touched = true; setTimeout(check); });
    }
    new MutationObserver(check).observe(section, { subtree: true, childList: true, characterData: true });
  }
  $('forget').onclick = () => { earned.clear(); save(); };
  show();
}
