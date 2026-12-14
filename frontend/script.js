/**
 * script.js — CineRead frontend logic
 *
 * Handles:
 *  - Live word count
 *  - Example review injection
 *  - POST /predict → render result
 *  - Confidence bar animation
 *  - N-gram signal word display
 *  - Error handling
 */

const API_URL = 'http://127.0.0.1:5000';

// ── DOM refs ──────────────────────────────────────────────────────────────────
const textarea       = document.getElementById('reviewInput');
const wordCountEl    = document.getElementById('wordCount');
const analyseBtn     = document.getElementById('analyseBtn');
const clearBtn       = document.getElementById('clearBtn');
const resultCard     = document.getElementById('resultCard');
const errorCard      = document.getElementById('errorCard');
const errorMsg       = document.getElementById('errorMsg');

const verdictBadge   = document.getElementById('verdictBadge');
const verdictEmoji   = document.getElementById('verdictEmoji');
const verdictText    = document.getElementById('verdictText');
const confidenceNum  = document.getElementById('confidenceNum');
const confidenceBar  = document.getElementById('confidenceBar');
const positiveTerms  = document.getElementById('positiveTerms');
const negativeTerms  = document.getElementById('negativeTerms');
const resultMeta     = document.getElementById('resultMeta');

// ── Example reviews ───────────────────────────────────────────────────────────
const EXAMPLES = {
  positive: `An absolute masterpiece of modern cinema. The director weaves a breathtaking narrative with stunning visuals and performances that linger long after the credits roll. Every frame is deliberate, every line of dialogue charged with meaning. The lead actor delivers a career-best performance, and the supporting cast matches every beat. This is the kind of film that reminds you why storytelling matters. Highly recommended.`,

  negative: `A complete waste of two hours. The plot is riddled with holes, the dialogue is painfully clichéd, and the CGI looks unfinished. The characters have no depth whatsoever — I could not root for a single one of them. The pacing is so slow that I nearly fell asleep three times. The twist ending makes no sense and undermines everything that came before. Avoid this one at all costs.`,

  mixed: `I really wanted to love this film, and in many ways it delivers — the cinematography is gorgeous and the opening act genuinely gripped me. But the second half loses its way completely. The story grows incoherent, the villain is underdeveloped, and the runtime could have been cut by thirty minutes. It's a frustrating watch because the talent is clearly there; the execution just lets it down. Worth a single viewing for the visuals alone, but don't expect a satisfying story.`
};

// ── Word count ────────────────────────────────────────────────────────────────
textarea.addEventListener('input', () => {
  const words = textarea.value.trim().split(/\s+/).filter(Boolean).length;
  wordCountEl.textContent = `${words} word${words !== 1 ? 's' : ''}`;
});

// ── Clear ─────────────────────────────────────────────────────────────────────
clearBtn.addEventListener('click', () => {
  textarea.value = '';
  wordCountEl.textContent = '0 words';
  hideResult();
  hideError();
  textarea.focus();
});

// ── Example chips ─────────────────────────────────────────────────────────────
document.querySelectorAll('.chip[data-example]').forEach(chip => {
  chip.addEventListener('click', () => {
    const key = chip.dataset.example;
    textarea.value = EXAMPLES[key] || '';
    textarea.dispatchEvent(new Event('input'));
    hideResult();
    hideError();
    textarea.scrollIntoView({ behavior: 'smooth', block: 'center' });
  });
});

// ── Analyse ───────────────────────────────────────────────────────────────────
analyseBtn.addEventListener('click', analyse);
textarea.addEventListener('keydown', e => {
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') analyse();
});

async function analyse() {
  const review = textarea.value.trim();
  if (!review) {
    showError('Please write or paste a movie review first.');
    return;
  }

  setLoading(true);
  hideResult();
  hideError();

  try {
    const response = await fetch(`${API_URL}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ review })
    });

    const data = await response.json();

    if (!response.ok) {
      showError(data.error || 'Server error. Please try again.');
      return;
    }

    renderResult(data);

  } catch (err) {
    showError('Could not connect to the Flask server. Make sure it is running on http://127.0.0.1:5000');
  } finally {
    setLoading(false);
  }
}

// ── Render result ─────────────────────────────────────────────────────────────
function renderResult(data) {
  const isPositive = data.sentiment === 'positive';

  // Verdict badge
  verdictEmoji.textContent = isPositive ? '😊' : '😞';
  verdictText.textContent  = isPositive ? 'Positive' : 'Negative';
  verdictBadge.className   = `verdict-badge ${data.sentiment}`;

  // Confidence number
  confidenceNum.textContent = `${data.confidence}%`;

  // Confidence bar — animate from current to new value
  requestAnimationFrame(() => {
    confidenceBar.style.width = isPositive
      ? `${data.confidence}%`
      : `${100 - data.confidence}%`;
  });

  // N-gram signal words
  renderTermList(positiveTerms, data.top_positive, 'No positive signals found');
  renderTermList(negativeTerms, data.top_negative, 'No negative signals found');

  // Meta line
  resultMeta.textContent =
    `Analysed ${data.word_count} word${data.word_count !== 1 ? 's' : ''} · ` +
    `N-gram (1,2)-gram TF-IDF + Logistic Regression`;

  resultCard.classList.add('visible');
  resultCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function renderTermList(el, terms, emptyMsg) {
  if (!terms || terms.length === 0) {
    el.innerHTML = `<li style="color:var(--ink-muted);font-style:italic">${emptyMsg}</li>`;
    return;
  }
  el.innerHTML = terms
    .map(t => `<li>${t}</li>`)
    .join('');
}

// ── Helpers ───────────────────────────────────────────────────────────────────
function setLoading(on) {
  analyseBtn.disabled = on;
  analyseBtn.classList.toggle('btn--loading', on);
}

function showError(msg) {
  errorMsg.textContent = msg;
  errorCard.classList.add('visible');
}

function hideError() {
  errorCard.classList.remove('visible');
}

function hideResult() {
  resultCard.classList.remove('visible');
}
