'use strict';

const byId = (id) => document.getElementById(id);
const roundsUrl = new URL('./rounds/', document.baseURI);
const phoneLayout = matchMedia('(max-width: 760px)');
const caseMenu = byId('case-menu');
const imageDialog = byId('image-dialog');
const exportDialog = byId('export-dialog');
const memoryDrafts = new Map();

let catalogue;
let currentRound;
let manifestUrl;
let draft;
let caseIndex = 0;
let caseLinks = [];
let requestId = 0;
let toastTimer;
let localStorageAvailable = true;

function make(tag, className, value) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (value !== undefined) element.textContent = value;
  return element;
}

function announce(message) {
  const toast = byId('toast');
  clearTimeout(toastTimer);
  toast.textContent = message;
  toastTimer = setTimeout(() => { toast.textContent = ''; }, 3800);
}

async function loadJson(url) {
  const response = await fetch(url, { cache: 'no-cache' });
  if (!response.ok) throw new Error('Could not load ' + url.pathname);
  return response.json();
}

function isId(value) {
  return typeof value === 'string' && /^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(value);
}

function isText(value) {
  return typeof value === 'string' && value.trim().length > 0;
}

function uniqueIds(items) {
  return Array.isArray(items) && items.every((item) => item && isId(item.id))
    && new Set(items.map((item) => item.id)).size === items.length;
}

function isCatalogue(value) {
  return value && uniqueIds(value.rounds) && value.rounds.some((round) => round.id === value.defaultRound)
    && value.rounds.every((round) => isText(round.title));
}

function isQuestion(question) {
  if (!isText(question.prompt)) return false;
  if (question.type === 'comment') return true;
  return ['choice', 'multiple'].includes(question.type) && uniqueIds(question.choices)
    && question.choices.length > 0 && question.choices.every((option) => isText(option.label));
}

function isRound(value, expectedId) {
  return value && value.id === expectedId && isText(value.title) && isText(value.goal)
    && uniqueIds(value.cases) && value.cases.length > 0 && value.cases.every((item) => (
      isText(item.title) && Array.isArray(item.images) && item.images.length > 0
      && item.images.every((image) => image && isText(image.src) && isText(image.alt) && isText(image.label))
      && uniqueIds(item.questions) && item.questions.length > 0 && item.questions.every(isQuestion)
    ));
}

function route() {
  const query = new URL(window.location.href).searchParams;
  return { roundId: query.get('round'), caseId: query.get('case') };
}

function caseUrl(caseId) {
  const url = new URL(window.location.href);
  url.search = '';
  url.hash = '';
  url.searchParams.set('round', currentRound.id);
  url.searchParams.set('case', caseId);
  return url;
}

function draftKey() {
  return 'unrenderer:guided-review:v1:' + roundsUrl.pathname + currentRound.id;
}

function emptyDraft() {
  return { answers: Object.create(null), skipped: new Set(), lastCase: null };
}

function readDraft() {
  const key = draftKey();
  if (!localStorageAvailable && memoryDrafts.has(key)) return memoryDrafts.get(key);
  try {
    const saved = JSON.parse(localStorage.getItem(key));
    const result = emptyDraft();
    if (!saved || typeof saved !== 'object') return result;

    result.lastCase = isId(saved.lastCase) ? saved.lastCase : null;
    result.skipped = new Set(Array.isArray(saved.skipped) ? saved.skipped.filter(isId) : []);
    for (const item of currentRound.cases) {
      const savedAnswers = Object.hasOwn(saved.answers ?? {}, item.id) && saved.answers[item.id];
      if (!savedAnswers || typeof savedAnswers !== 'object') continue;

      const answers = Object.create(null);
      for (const question of item.questions) {
        const savedValue = Object.hasOwn(savedAnswers, question.id) && savedAnswers[question.id];
        if (question.type === 'multiple' && Array.isArray(savedValue)) {
          answers[question.id] = question.choices.map((choice) => choice.id).filter((id) => savedValue.includes(id));
        } else if (typeof savedValue === 'string' && (question.type === 'comment'
          || (question.type === 'choice' && question.choices.some((choice) => choice.id === savedValue)))) {
          answers[question.id] = savedValue;
        }
      }
      result.answers[item.id] = answers;
    }
    return result;
  } catch {
    return memoryDrafts.get(key) ?? emptyDraft();
  }
}

function saveDraft(update) {
  // Starting from the saved draft preserves other answers edited in a separate tab.
  if (localStorageAvailable) draft = readDraft();
  update(draft);
  const key = draftKey();
  memoryDrafts.set(key, draft);
  try {
    localStorage.setItem(key, JSON.stringify({ ...draft, skipped: [...draft.skipped] }));
    localStorageAvailable = true;
  } catch {
    localStorageAvailable = false;
  }
  byId('draft-status').textContent = localStorageAvailable
    ? 'Answers are saved in this browser. Export and share them in chat when ready.'
    : 'Browser storage is unavailable. Export your answers before leaving this page.';
}

function responseValue(item, question) {
  return draft.answers[item.id]?.[question.id] ?? (question.type === 'multiple' ? [] : '');
}

function hasAnswer(answer) {
  return typeof answer === 'string' ? answer.trim().length > 0 : answer.length > 0;
}

function caseStatus(item) {
  if (draft.skipped.has(item.id)) return 'skipped';
  if (!item.questions.some((question) => hasAnswer(responseValue(item, question)))) return 'unanswered';
  return item.questions.every((question) => question.required === false || hasAnswer(responseValue(item, question)))
    ? 'answered'
    : 'started';
}

const statusNames = { unanswered: 'Unanswered', started: 'In progress', answered: 'Answered', skipped: 'Skipped' };

function priorityText(item) {
  if (!item.priority) return '';
  return typeof item.priority === 'string' ? item.priority : 'Priority';
}

function roundStats() {
  const counts = { unanswered: 0, started: 0, answered: 0, skipped: 0 };
  for (const item of currentRound.cases) counts[caseStatus(item)]++;
  return counts;
}

function updateProgress() {
  const counts = roundStats();
  const total = currentRound.cases.length;
  const answered = counts.answered + ' of ' + total + ' answered';
  const skipped = counts.skipped ? ' · ' + counts.skipped + ' skipped' : '';
  byId('progress-text').textContent = answered + skipped;
  byId('mobile-progress').textContent = answered + skipped;
  byId('progress').max = total;
  byId('progress').value = counts.answered;

  for (const [index, item] of currentRound.cases.entries()) {
    const status = caseStatus(item);
    const { link, dot, description } = caseLinks[index];
    if (index === caseIndex) link.setAttribute('aria-current', 'true');
    else link.removeAttribute('aria-current');
    dot.className = 'dot ' + status;
    description.textContent = [item.group, priorityText(item), statusNames[status]].filter(Boolean).join(' · ');
  }
}

function buildCaseLinks() {
  caseLinks = currentRound.cases.map((item, index) => {
    const link = make('a', 'case-link');
    link.href = caseUrl(item.id);
    const dot = make('span', 'dot');
    dot.setAttribute('aria-hidden', 'true');
    const description = make('span', 'case-link-meta');
    link.append(dot, make('span', 'case-link-title', item.title), description);
    link.addEventListener('click', (event) => {
      if (event.button !== 0 || event.metaKey || event.ctrlKey || event.altKey || event.shiftKey) return;
      event.preventDefault();
      showCase(index, 'push', true);
    });
    return { link, dot, description };
  });
  byId('case-list').replaceChildren(...caseLinks.map(({ link }) => link));
}

function openImage(imageData, src) {
  byId('image-title').textContent = imageData.label;
  byId('image-original').href = src;
  byId('image-detail').alt = imageData.alt;
  byId('image-detail').src = src;
  setActualSize(false);
  imageDialog.showModal();
}

function setActualSize(actual) {
  const region = byId('image-scroll');
  region.classList.toggle('actual-size', actual);
  region.tabIndex = actual ? 0 : -1;
  region.scrollTo(0, 0);
  const button = byId('image-size');
  button.setAttribute('aria-pressed', String(actual));
  button.textContent = actual ? 'Fit image' : 'Actual size';
}

function screenshotCard(data) {
  const card = make('figure', 'image-card');
  const caption = make('figcaption');
  caption.append(make('span', '', data.label));
  card.append(caption);
  const errorMessage = make('p', 'image-error', 'Screenshot unavailable for ' + data.label + '.');
  errorMessage.setAttribute('role', 'status');

  let src;
  try {
    const url = new URL(data.src, manifestUrl);
    if (url.origin !== location.origin) throw new Error('Screenshot URL must be on this site.');
    src = url.href;
  } catch {
    card.prepend(errorMessage);
    return card;
  }

  const original = make('a', '', 'Open original ↗');
  original.href = src;
  original.target = '_blank';
  original.rel = 'noopener';
  original.setAttribute('aria-label', 'Open original ' + data.label + ' in a new tab');
  caption.append(original);

  const button = make('button', 'image-expand');
  button.type = 'button';
  button.setAttribute('aria-label', 'Enlarge ' + data.label);
  button.addEventListener('click', () => openImage(data, src));
  const image = make('img');
  image.alt = data.alt;
  image.decoding = 'async';
  image.addEventListener('error', () => {
    button.replaceWith(errorMessage);
    original.remove();
  }, { once: true });
  const magnify = make('span', 'magnify', 'Enlarge ↗');
  magnify.setAttribute('aria-hidden', 'true');
  button.append(image, magnify);
  card.prepend(button);
  image.src = src;
  return card;
}

function updateResponse(item, question, value) {
  saveDraft((saved) => {
    saved.answers[item.id] ??= Object.create(null);
    saved.answers[item.id][question.id] = value;
    saved.skipped.delete(item.id);
  });
  updateProgress();
  refreshSkip(item);
}

function questionField(item, question, index) {
  const field = make('section', 'question');
  const fieldId = 'question-' + index;
  const title = make('h3', '', question.prompt);
  title.id = fieldId + '-title';
  field.append(title);

  const help = [];
  if (question.help) help.push(question.help);
  if (question.type === 'multiple') help.push('Select all that apply.');
  if (question.required === false) help.push('Optional.');
  if (help.length) {
    const hint = make('p', 'question-help', help.join(' '));
    hint.id = fieldId + '-help';
    field.append(hint);
  }

  const value = responseValue(item, question);
  if (question.type === 'comment') {
    const input = make('textarea');
    input.id = fieldId;
    input.rows = 3;
    input.value = value;
    input.setAttribute('aria-labelledby', title.id);
    if (help.length) input.setAttribute('aria-describedby', fieldId + '-help');
    input.addEventListener('input', () => updateResponse(item, question, input.value));
    field.append(input);
    return field;
  }

  const options = make('div', 'options');
  const multiple = question.type === 'multiple';
  options.setAttribute('role', multiple ? 'group' : 'radiogroup');
  options.setAttribute('aria-labelledby', title.id);
  if (help.length) options.setAttribute('aria-describedby', fieldId + '-help');
  for (const choice of question.choices) {
    const label = make('label', 'option');
    const input = make('input');
    input.type = multiple ? 'checkbox' : 'radio';
    input.name = fieldId;
    input.value = choice.id;
    input.checked = multiple ? value.includes(choice.id) : value === choice.id;
    input.addEventListener('change', () => {
      const checked = multiple ? [...options.querySelectorAll('input:checked')].map((option) => option.value) : input.value;
      updateResponse(item, question, checked);
    });
    label.append(input, make('span', '', choice.label));
    options.append(label);
  }
  field.append(options);
  return field;
}

function refreshSkip(item) {
  byId('skip').textContent = draft.skipped.has(item.id) ? 'Resume case' : 'Skip case';
}

function showCase(index, historyMode, focus = false) {
  const item = currentRound.cases[index];
  caseIndex = index;
  if (historyMode) {
    const url = caseUrl(item.id);
    if (url.href !== location.href) history[historyMode + 'State'](null, '', url);
  }
  saveDraft((saved) => { saved.lastCase = item.id; });

  const metadata = [make('span', '', 'Case ' + (index + 1) + ' of ' + currentRound.cases.length)];
  if (item.group) metadata.push(make('span', '', item.group));
  if (item.priority) metadata.push(make('span', 'priority', priorityText(item)));
  byId('case-meta').replaceChildren(...metadata);
  const heading = byId('case-title');
  heading.textContent = item.title;
  document.title = item.title + ' · Screenshot review · unrenderer';
  const context = byId('case-context');
  context.hidden = !item.context;
  context.textContent = item.context ?? '';

  const images = byId('case-images');
  images.dataset.count = item.images.length;
  images.replaceChildren(...item.images.map(screenshotCard));

  byId('questions').replaceChildren(...item.questions.map((question, i) => questionField(item, question, i)));
  byId('previous').disabled = index === 0;
  byId('next').textContent = index === currentRound.cases.length - 1 ? 'Export feedback' : 'Next case →';
  refreshSkip(item);
  updateProgress();
  const list = byId('case-list');
  const link = caseLinks[index].link;
  list.scrollTop = Math.max(0, link.offsetTop - caseMenu.offsetTop - list.clientHeight / 2);

  if (focus) {
    if (phoneLayout.matches) caseMenu.open = false;
    heading.focus({ preventScroll: true });
    byId('case').scrollIntoView({ block: 'start' });
  }
}

function selectedCase(round, caseId) {
  const requestedIndex = round.cases.findIndex((item) => item.id === caseId);
  if (requestedIndex >= 0) return requestedIndex;
  const savedIndex = round.cases.findIndex((item) => item.id === draft.lastCase);
  return savedIndex >= 0 ? savedIndex : 0;
}

function showRoundLinkWarning(requestedRound, round, caseId) {
  if (requestedRound && requestedRound !== round.id) announce('That round is unavailable. Showing the default round.');
  else if (caseId && !round.cases.some((item) => item.id === caseId)) announce('That case is unavailable in this round.');
}

async function switchRound(roundId, caseId, historyMode, focus = false) {
  const request = ++requestId;
  const descriptor = catalogue.rounds.find((round) => round.id === roundId)
    ?? catalogue.rounds.find((round) => round.id === catalogue.defaultRound);
  const status = byId('load-status');
  if (descriptor.id === currentRound?.id) {
    status.textContent = '';
    byId('round-select').value = descriptor.id;
    byId('workspace').hidden = false;
    showCase(selectedCase(currentRound, caseId), historyMode, focus);
    showRoundLinkWarning(roundId, currentRound, caseId);
    return;
  }

  status.textContent = 'Loading ' + descriptor.title + '…';
  const candidateUrl = new URL(encodeURIComponent(descriptor.id) + '/review.json', roundsUrl);
  try {
    const round = await loadJson(candidateUrl);
    if (request !== requestId) return;
    if (!isRound(round, descriptor.id)) throw new Error('Invalid review manifest');

    currentRound = round;
    manifestUrl = candidateUrl;
    draft = readDraft();
    status.textContent = '';
    byId('round-select').value = round.id;
    byId('round-title').textContent = round.title;
    byId('round-goal').textContent = round.goal;
    byId('round-decision').hidden = !round.decision;
    byId('decision-text').textContent = round.decision ?? '';
    byId('workspace').hidden = false;
    buildCaseLinks();
    showCase(selectedCase(round, caseId), historyMode, focus);
    showRoundLinkWarning(roundId, round, caseId);
  } catch {
    if (request !== requestId) return;
    if (currentRound) byId('round-select').value = currentRound.id;
    status.textContent = 'Could not load “' + descriptor.title + '”. Reload the page or choose another round.';
    byId('workspace').hidden = !currentRound;
    if (!currentRound) {
      // Keep round selection usable even when the first manifest is unavailable.
      byId('workspace').hidden = false;
      byId('round-title').textContent = 'Screenshot review';
      byId('case-layout').hidden = true;
    }
  } finally {
    if (request === requestId && currentRound) byId('case-layout').hidden = false;
  }
}

function collectFeedback() {
  return {
    schemaVersion: 1,
    round: { id: currentRound.id, title: currentRound.title, sourceRevision: currentRound.sourceRevision || undefined },
    cases: currentRound.cases.map((item) => ({
      id: item.id,
      title: item.title,
      status: caseStatus(item),
      questions: item.questions.map((question) => {
        const value = responseValue(item, question);
        const entry = { id: question.id, prompt: question.prompt, type: question.type };
        if (question.type === 'comment') return { ...entry, comment: value.trim() };
        const selected = question.choices.filter((choice) => question.type === 'multiple'
          ? value.includes(choice.id)
          : value === choice.id);
        return { ...entry, choices: selected };
      }),
    })),
  };
}

function feedbackText(feedback) {
  const lines = [feedback.round.title + ' (' + feedback.round.id + ')'];
  for (const item of feedback.cases) {
    if (item.status === 'unanswered') continue;
    lines.push('', item.title + ' (' + item.id + ') — ' + statusNames[item.status]);
    for (const question of item.questions) {
      const value = question.type === 'comment'
        ? question.comment
        : question.choices.map((choice) => choice.label + ' [' + choice.id + ']').join(', ');
      if (!value) continue;
      lines.push('- ' + question.prompt + ' [' + question.id + ']');
      lines.push('  ' + value.replaceAll('\n', '\n  '));
    }
  }
  if (lines.length === 1) lines.push('', 'No feedback recorded yet.');
  return lines.join('\n');
}

async function copyText(value) {
  try {
    await navigator.clipboard.writeText(value);
    return true;
  } catch {
    return false;
  }
}

function openExport() {
  const counts = roundStats();
  byId('export-progress').textContent = [
    counts.answered + ' answered',
    counts.started + ' in progress',
    counts.skipped + ' skipped',
    counts.unanswered + ' unanswered',
  ].join(' · ');
  byId('export-preview').value = feedbackText(collectFeedback());
  byId('export-preview-wrap').open = false;
  byId('export-status').textContent = '';
  exportDialog.showModal();
}

function downloadFeedback() {
  const json = JSON.stringify(collectFeedback(), null, 2) + '\n';
  const url = URL.createObjectURL(new Blob([json], { type: 'application/json' }));
  const link = make('a');
  link.href = url;
  link.download = currentRound.id + '-feedback.json';
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  byId('export-status').textContent = 'JSON download started.';
}

function forward() {
  if (caseIndex === currentRound.cases.length - 1) openExport();
  else showCase(caseIndex + 1, 'push', true);
}

byId('round-select').addEventListener('change', (event) => {
  switchRound(event.target.value, null, 'push');
});

byId('questions').addEventListener('submit', (event) => event.preventDefault());

byId('previous').addEventListener('click', () => showCase(caseIndex - 1, 'push', true));
byId('next').addEventListener('click', forward);
byId('skip').addEventListener('click', () => {
  const item = currentRound.cases[caseIndex];
  const resume = draft.skipped.has(item.id);
  saveDraft((saved) => {
    if (resume) saved.skipped.delete(item.id);
    else saved.skipped.add(item.id);
  });
  updateProgress();
  refreshSkip(item);
  if (!resume) forward();
});
byId('copy-link').addEventListener('click', async () => {
  const ok = await copyText(caseUrl(currentRound.cases[caseIndex].id).href);
  announce(ok ? 'Case link copied.' : 'Copy the case link from your browser’s address bar.');
});

byId('image-size').addEventListener('click', (event) => {
  setActualSize(event.target.getAttribute('aria-pressed') !== 'true');
});
byId('image-close').addEventListener('click', () => imageDialog.close());
byId('export-open').addEventListener('click', openExport);
byId('export-close').addEventListener('click', () => exportDialog.close());
byId('copy-feedback').addEventListener('click', async () => {
  const preview = byId('export-preview');
  const ok = await copyText(preview.value);
  byId('export-status').textContent = ok ? 'Feedback copied. Paste it into chat.'
    : 'Clipboard access is unavailable. Copy the selected text below.';
  if (!ok) {
    byId('export-preview-wrap').open = true;
    preview.focus();
    preview.select();
  }
});
byId('download-feedback').addEventListener('click', downloadFeedback);

function syncCaseMenu() {
  caseMenu.open = !phoneLayout.matches;
}
phoneLayout.addEventListener('change', syncCaseMenu);
syncCaseMenu();

window.addEventListener('popstate', () => {
  if (!catalogue) return;
  const { roundId, caseId } = route();
  switchRound(roundId, caseId, 'replace');
});

async function start() {
  const status = byId('load-status');
  status.textContent = 'Loading review rounds…';
  try {
    const loadedCatalogue = await loadJson(new URL('index.json', roundsUrl));
    if (!isCatalogue(loadedCatalogue)) throw new Error('Invalid round list');
    catalogue = loadedCatalogue;
    const options = catalogue.rounds.map((item) => {
      const option = make('option', '', item.title);
      option.value = item.id;
      return option;
    });
    byId('round-select').replaceChildren(...options);
    const { roundId, caseId } = route();
    byId('round-select').value = roundId ?? catalogue.defaultRound;
    await switchRound(roundId, caseId, 'replace');
  } catch {
    status.textContent = 'The review round list could not be loaded. Reload to try again.';
  }
}

start();
