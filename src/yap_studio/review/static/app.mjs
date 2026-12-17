import {renderTextHook} from './text-hook.mjs';
import {renderBrief} from './brief.mjs';
import {mountCoverParts, tilePercent} from './cover-parts.mjs';
import {
  decisionBody, metaText, pendingCount, sentenceText, sourceRows, splitProposals,
  stateText, tasteActions,
} from './taste.mjs';
import {
  voiceSentence, voiceCost, voiceSource, voiceState, voiceActions, voiceDecisionBody, voiceClipUrl,
} from './voice-fixes.mjs';
import {
  assignLanes, fpsLabel, frameAt, frameCount, frameMid, frameStart, frameTimeText,
  normalizeSelection, normalizeTimeSelection, parseFps, secondsText, sortComments, spanText,
  TARGET_NAMES, targetName, mapBlockPosition,
  defaultCompareVersion, mapStatusMessage, threadStateLabel, versionUrl,
  replyEvidence, replyHeading, replyMomentText, keepCheckText, changeText,
  doneText, draftNotesText, roundStatusText, sendStateLabel, reviewPollInterval, projectTitle, homeUrl, phoneLinkLabel, sendNextText, storyCutStep,
  awaitingAnswer, noteOpen, noteSendable, askAnswerText,
  questionsForComment, questionAnswerBody,
  captionRange, spellingAvailable, spellingRequest, requestText, editedRequest,
  wordsInRange, cutWordsText, cutState, cutBody, rangeLengthText,
  removedKindName, visibleRemovedRanges, rangeRequested,
  versionBadges, reportStatusLabel, offlineState, approvalConfirmation,
  findingKindLabel, findingSourceLabel, findingEvidenceText, findingNoteBody, findingAdded,
  pictureRect, pinAt, pinPoint, pinText, pinBody, pinInSpan, pinShown, captionAt,
  coverPinNumbers, fileDecisionText, allDecidedText, listTokenFrom, nextUndecided, showsNoNote,
} from './timeline.mjs';

const agentName = () => ({codex: 'Codex', cursor: 'Cursor'}[review?.agent] ?? 'Claude Code');
const $ = (id) => document.getElementById(id);
const el = {
  fixCaption: $('fix-caption'), captionFix: $('caption-fix'), captionWords: $('caption-words'),
  captionTo: $('caption-to'), captionEvery: $('caption-every'),
  captionEveryLabel: $('caption-every-label'), captionError: $('caption-error'),
  captionSave: $('caption-save'), captionCancel: $('caption-cancel'),
  textHook: $('text-hook-panel'), brief: $('brief-panel'),
  reviewHeading: $('review-heading'), playerPanel: $('player-panel'),
  name: $('media-name'), facts: $('media-facts'), status: $('status'),
  video: $('video'), codecError: $('codec-error'), scrubber: $('scrubber'),
  coverFrame: $('cover-frame'), coverImage: $('cover-image'), coverPins: $('cover-pins'),
  coverFeed: $('cover-feed'), coverMockups: $('cover-mockups'),
  playerMessage: $('player-message'), playerRetry: $('player-retry'),
  offlinePlayer: $('offline-player'), offlinePlayerMessage: $('offline-player-message'),
  offlinePlayerRetry: $('offline-player-retry'),
  videoMap: $('video-map'), videoMapToggle: $('video-map-toggle'),
  videoMapLanes: $('video-map-lanes'), videoMapPlayhead: $('video-map-playhead'),
  pinLayer: $('pin-layer'), pinMarker: $('pin-marker'),
  composePinText: $('compose-pin-text'), composePinRemove: $('compose-pin-remove'),
  markers: $('markers'), ranges: $('ranges'), playhead: $('playhead'), readout: $('time-readout'),
  selection: $('selection'), selectionStart: $('selection-start'), selectionEnd: $('selection-end'),
  selectionReadout: $('selection-readout'), selectionText: $('selection-text'),
  selectionClear: $('selection-clear'), composeClearRange: $('compose-clear-range'),
  markStart: $('mark-start'), markEnd: $('mark-end'), rangePanel: $('range-panel'),
  rangeLength: $('range-length'), rangeWords: $('range-words'), rangePlay: $('range-play'),
  rangeCut: $('range-cut'), rangeError: $('range-error'), rangeNote: $('range-note'),
  rangeChange: $('range-change'), rangeKeep: $('range-keep'),
  playPause: $('play-pause'), previousFrame: $('previous-frame'), nextFrame: $('next-frame'),
  playbackSpeed: $('playback-speed'),
  shortcutHint: $('shortcut-hint'),
  newComment: $('new-comment'), allVideos: $('all-videos'), copy: $('copy-feedback'), copyHint: $('copy-notes-hint'),
  previousBanner: $('previous-banner'),
  previousMessage: $('previous-message'), previousView: $('previous-view'),
  previousCopy: $('previous-copy'), previousText: $('previous-text'),
  count: $('comment-count'), empty: $('empty-state'), list: $('comment-list'),
  doneToggle: $('done-toggle'), doneList: $('done-list'),
  compose: $('compose'), composeTime: $('compose-time'), composeText: $('compose-text'),
  composeError: $('compose-error'), composeSubmit: $('compose-submit'),
  composeCancel: $('compose-cancel'), composeFix: $('compose-fix'),
  composeKeep: $('compose-keep'),
  composeSpelling: $('compose-spelling'), spellingFrom: $('compose-spelling-from'),
  spellingTo: $('compose-spelling-to'),
  toast: $('toast'), copyFallback: $('copy-fallback'),
  copyFallbackText: $('copy-fallback-text'), copyFallbackClose: $('copy-fallback-close'),
  versionBar: $('version-bar'), versionButtons: $('version-buttons'),
  versionChanges: $('version-changes'), versionChain: $('version-chain'),
  versionActions: $('version-actions'), rollback: $('rollback-version'), approve: $('approve-version'),
  makeFinal: $('make-final'), approveHint: $('approve-hint'),
  checks: $('version-checks'), checksTitle: $('version-checks-title'),
  checksList: $('version-checks-list'),
  youtubeChapters: $('youtube-chapters'), youtubeChapterText: $('youtube-chapter-text'),
  youtubeChapterCopy: $('youtube-chapter-copy'),
  downloadVideo: $('download-video'), downloadReport: $('download-report'), offline: $('offline-banner'),
  offlineQueue: $('offline-queue'), offlineTools: $('offline-tools'),
  approval: $('approval-confirmation'), approvalTitle: $('approval-title'),
  approvalText: $('approval-text'), approvalHome: $('approval-home'),
  compareToggle: $('compare-toggle'), players: $('players'), comparePanel: $('compare-panel'),
  compareVersion: $('compare-version'), compareVideo: $('compare-video'),
  matchMoment: $('match-moment'), matchReverse: $('match-reverse'),
  mapStatus: $('map-status'), mapCandidates: $('map-candidates'),
  earlierThreads: $('earlier-threads'), threadList: $('thread-list'),
  threadDoneToggle: $('thread-done-toggle'), threadDoneList: $('thread-done-list'),
  threadEmpty: $('thread-empty'),
  sendBar: $('send-bar'), draftCount: $('draft-count'), sendNotes: $('send-notes'),
  sendBlocked: $('send-blocked'),
  roundList: $('round-list'), homeLink: $('home-link'), sendNext: $('send-next'),
  versionNote: $('version-note'),
  removed: $('removed-section'), removedCount: $('removed-count'),
  removedList: $('removed-list'), removedEmpty: $('removed-empty'), showPauses: $('show-pauses'),
  taste: $('taste-section'), tasteCount: $('taste-count'), tasteError: $('taste-error'),
  tasteList: $('taste-list'),
  tasteEmpty: $('taste-empty'), tasteDecided: $('taste-decided'),
  tasteDecidedCount: $('taste-decided-count'), tasteDecidedList: $('taste-decided-list'),
  voiceFixes: $('voice-fixes-section'), voiceFixList: $('voice-fixes-list'),
  voiceFixError: $('voice-fixes-error'),
  findings: $('findings-section'), findingsCount: $('findings-count'),
  findingsList: $('findings-list'), findingsStatus: $('findings-status'),
  findingMarkers: $('finding-markers'),
  fileDecision: $('file-decision'), fileApprove: $('file-approve'), fileUndo: $('file-undo'),
  fileScrap: $('file-scrap'), fileUnscrap: $('file-unscrap'),
  fileSend: $('file-send'), fileDecisionStatus: $('file-decision-status'),
};
const composeTargetButtons = Object.keys(TARGET_NAMES).map((target) =>
  ({target, button: $(`compose-target-${target}`)}));

// Keep tab order in step with the phone layout without moving the playing video.
const phoneLayout = globalThis.matchMedia?.('(max-width: 480px)');
if (phoneLayout) {
  const actions = document.querySelector('.header-actions');
  const workspace = el.players.closest('main');
  const playback = document.querySelector('.playback-controls');
  const arrange = () => {
    if (phoneLayout.matches) {
      document.querySelector('.video-wrap').after(playback);
      $('play-pause').after($('new-comment'));
      el.players.after(actions, el.versionNote, el.previousBanner);
      workspace.after(el.versionBar, el.versionChanges);
    } else {
      document.querySelector('.readouts').after(playback);
      $('next-frame').after($('new-comment'));
      document.querySelector('.heading').append(el.versionNote);
      document.querySelector('.header').append(actions);
      el.brief.after(el.previousBanner);
      workspace.before(el.versionBar, el.versionChanges);
    }
  };
  if (phoneLayout.matches) arrange();
  phoneLayout.addEventListener('change', arrange);
}

const pageToken = new URLSearchParams(location.search).get('t');
let token = pageToken;
let mediaPrefix = '';
let parentReview = null;
let currentStep = null;
let review = null;
let fps = null;
let displayedTime = 0;
let selectedId = null;
let composeKind = 'fix';
let composeTarget = null;
let composeBusy = false;
let editState = null;
let composePin = null;
let pinDrag = null;
let ignorePinClick = false;
const pinPosition = {left: null, top: null};
let manualSeek = false;
let toastTimer = null;
let dragPointer = null;
let dragFraction = null;
let dragFrame = null;
let selection = null;
let rangePlayback = null;
let wordsState = {available: false, version: null, words: []};
let captionsState = {available: false, version: null, phrases: []};
let captionEdit = null;
let rangeWordsCache = null;
let cutBusy = false;
let cutError = '';
let refreshPending = false;
let refreshTimer = null;
let roundBusy = false;
let releaseBusy = false;
let approvedVersion = null;
let offline = false;
let decisionBusy = false;
let nextVideoTimer = null;
let nextVideoRequest = 0;
let reviewListToken = null;
// Offline kit, outbox and the notes waiting in it for this page; null where the browser lacks them.
let offlineKit = null;
let outbox = null;
let pendingNotes = [];
let pendingAnswers = new Map();
let flushOutbox = null;
const NEXT_VIDEO_DELAY_MS = 1500;
const MEDIA_METADATA_DEADLINE_MS = 10000;
const MEDIA_FIRST_FRAME_DEADLINE_MS = 15000;
const MEDIA_REACHABILITY_DEADLINE_MS = 3000;
let playerGeneration = 0;
let metadataTimer = null;
let firstFrameTimer = null;
let playerResumeTime = null;
let playerNetworkRetried = false;
let playerMessage = '';
let playerRecoveryPending = false;
let playerRecoveryController = null;
let playerMetadataLoaded = false;
let answerBusy = false;
let activeWrites = 0;
const addedFindings = new Map();
let findingControls = [];
let layerChecksSummary = null;
let layerStaleSummary = null;
const questionDrafts = new Map();
const tasteDrafts = new Map();
const tasteErrors = new Map();
const tasteSaving = new Set();
const openedChainVersions = new Set();
const seenChainVersions = new Set();
let tasteDecidedOpen = false;
const voiceFixSaving = new Set();
const voiceFixErrors = new Map();
let voiceFixRendered = null;
const askSaving = new Set();
const askClipSides = new Map();
const askConflicts = new Map();
let removed = {available: false, ranges: []};
const restorePending = new Set();
let refreshStatusError = false;
let loadVersion = 0;
let selectedVersion = new URLSearchParams(location.search).get('version');
let switchingVersion = false;
let coverMixer = null;
let compareVersion = null;
let compareOpen = false;
let matchTimer = null;
let mapGeneration = 0;
let suppressMatchUntil = 0;
let openingReplyEvidence = false;
let replyEvidenceTime = null;
const showDoneKey = `yap-review-show-done:${location.pathname}`;
const draftKey = `yap-review-draft:${location.pathname}`;
let showDone = false;
let showHandledThreads = false;
const emptyText = el.empty.textContent;
const coverEmptyText = 'Tap the cover to pin a note to a spot, or press Comment for a general note.';
const askConflictFor = (comment) => {
  if (!comment?.ask) return null;
  const queued = pendingAnswers.get(comment.id);
  if (queued?.conflict) return queued;
  return askConflicts.get(comment.id) ?? null;
};
const hasAskConflict = () => (review?.comments ?? []).some((comment) => Boolean(askConflictFor(comment)));
const isOpenComment = (comment) => noteOpen(comment) || Boolean(askConflictFor(comment));
const openComments = () => (review?.comments ?? []).filter(isOpenComment);
const mediaChangedMessage = () => `This ${review?.cover ? 'cover' : 'video'} changed after the page opened. Ask ${agentName()} to open the review again to see the new one.`;

function showStatus(message) {
  refreshStatusError = false;
  el.status.textContent = review?.media_changed ? mediaChangedMessage() : message;
}

function errorMessage(error) {
  return error instanceof Error ? error.message : String(error);
}

async function api(path, options = {}) {
  const writing = options.method && options.method !== 'GET';
  if (writing) {
    activeWrites += 1;
    updateFindingControls();
  }
  try {
    return await request(mediaPrefix + path, options);
  } finally {
    if (writing) {
      activeWrites -= 1;
      updateFindingControls();
    }
  }
}

async function request(path, options, auth = token) {
  const headers = {'X-Yap-Token': auth};
  if (options.body !== undefined) headers['Content-Type'] = 'application/json';
  let response;
  try {
    response = await fetch(path, {...options, headers, body: options.body === undefined
      ? undefined : JSON.stringify(options.body)});
    options.signal?.throwIfAborted();
  } catch (error) {
    if (!options.signal?.aborted || options.signal.reason?.name !== 'AbortError') {
      setOffline(offlineState(offline, 'network_error'));
    }
    throw error;
  }
  const reconnecting = offline;
  // The offline worker answers from its saved copy when the server cannot be reached.
  const saved = response.headers?.get?.('X-Yap-Offline') === '1';
  setOffline(offlineState(offline, saved ? 'network_error' : 'response'));
  if (reconnecting && !path.startsWith('api/review')) void refreshReview();
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    let payload = null;
    try {
      payload = await response.json();
      message = payload.error?.message || message;
    } catch { /* Keep the HTTP status when the body is unavailable. */ }
    const error = new Error(message);
    error.status = response.status;
    if (payload?.error?.code) error.code = payload.error.code;
    if (payload?.comment) error.comment = payload.comment;
    throw error;
  }
  try {
    return response.status === 204 ? null : await response.json();
  } catch (error) {
    if (error instanceof TypeError && !options.signal?.aborted) {
      setOffline(offlineState(offline, 'network_error'));
    }
    throw error;
  }
}

function schedulePoll() {
  if (refreshTimer !== null) clearInterval(refreshTimer);
  if (approvedVersion !== null) return;
  refreshTimer = setInterval(refreshReview, reviewPollInterval(review?.series?.rounds, offline));
}

function setOffline(value) {
  if (offline === value) return;
  offline = value;
  renderPin();
  el.offline.hidden = !offline;
  renderPlayerRecovery();
  if (!offline) showStatus('');
  if (!offline) flushOutbox?.();
  el.newComment.disabled = notesLocked() || !review || Boolean(review.media_changed);
  updateComposeSubmit();
  if (review) {
    // Keep a mounted mixer (and any typed headline) across a disconnect; just freeze it.
    if (review.cover?.parts) {
      if (coverMixer) coverMixer.freeze(offline || decisionBusy);
      else if (!offline) renderCover();
    } else if (review.cover?.feed?.length && !offline) {
      renderCover();
    }
    renderVersions();
    renderThreads();
    renderSendBar();
    updateTasteControls();
    updateVoiceFixControls();
    updateAskControls();
  }
  schedulePoll();
}

function notesLocked() {
  return offline && outbox === null;
}

function renderPlayerRecovery() {
  el.playerMessage.textContent = playerMessage;
  el.offlinePlayerMessage.textContent = playerMessage;
  el.codecError.hidden = !playerMessage || offline;
  el.offlinePlayer.hidden = !playerMessage;
}

function clearPlayerDeadlines() {
  clearTimeout(metadataTimer);
  clearTimeout(firstFrameTimer);
  playerRecoveryController?.abort();
}

function beginPlayerLoad(time = null, resetNetworkRetry = true) {
  clearPlayerDeadlines();
  playerGeneration += 1;
  playerRecoveryPending = false;
  playerMetadataLoaded = false;
  playerResumeTime = time;
  if (resetNetworkRetry) {
    playerNetworkRetried = false;
    playerMessage = '';
  }
  renderPlayerRecovery();
  metadataTimer = setTimeout(() => recoverPlayer('metadata'), MEDIA_METADATA_DEADLINE_MS);
  firstFrameTimer = setTimeout(() => recoverPlayer('frame'), MEDIA_FIRST_FRAME_DEADLINE_MS);
}

function retryPlayer(automatic = false) {
  const time = el.video.readyState === 0 && playerResumeTime !== null
    ? playerResumeTime : el.video.currentTime;
  beginPlayerLoad(Number.isFinite(time) ? time : 0, !automatic);
  el.video.load();
}

async function recoverPlayer(reason) {
  if (review?.cover) return;
  if (approvedVersion !== null || playerRecoveryPending) return;
  playerRecoveryPending = true;
  if (reason === 'error') clearPlayerDeadlines();
  const generation = playerGeneration;
  const code = el.video.error?.code;
  const controller = new AbortController();
  playerRecoveryController = controller;
  const timer = setTimeout(() => controller.abort(new DOMException(
    'The video reachability check timed out.', 'TimeoutError')), MEDIA_REACHABILITY_DEADLINE_MS);
  let fresh;
  let unreachable = false;
  try {
    fresh = await api(versionUrl('api/review', selectedVersion), {signal: controller.signal});
  } catch {
    unreachable = offline;
  } finally {
    clearTimeout(timer);
    if (playerRecoveryController === controller) playerRecoveryController = null;
  }
  if (generation !== playerGeneration) return;
  playerRecoveryPending = false;
  if (reason === 'metadata' && playerMetadataLoaded) return;
  if (fresh?.media_changed) {
    renderReview(fresh);
    playerMessage = 'The file is still being written or has changed. Wait, then retry.';
  } else if (unreachable) {
    playerMessage = 'The video could not reach the Mac. Check the connection, then retry.';
  } else if (code === 3 || code === 4) {
    playerMessage = 'This browser cannot play this file. Retry, or try another browser.';
  } else if (code === 2) {
    playerMessage = 'The video could not load from the Mac. Check the connection, then retry.';
  } else {
    playerMessage = reason === 'frame'
      ? 'The first frame has not loaded. The video load stalled. Retry to load it again.'
      : 'The video load stalled before its details arrived. Retry to load it again.';
  }
  renderPlayerRecovery();
  if (!fresh?.media_changed && (code === 2 || unreachable) && !playerNetworkRetried) {
    playerNetworkRetried = true;
    retryPlayer(true);
  }
}

function duration() {
  const reported = review?.media.duration_s;
  if (Number.isFinite(reported) && reported > 0) return reported;
  return Number.isFinite(el.video.duration) && el.video.duration > 0 ? el.video.duration : null;
}

function lastFrame() {
  const picture = review?.media.duration_s;  // frame bounds use the picture duration only
  return Number.isFinite(picture) && picture > 0 && fps ? frameCount(picture, fps) - 1 : Infinity;
}

function currentFrame() {
  return Math.min(lastFrame(), frameAt(displayedTime, fps));
}

function currentPositionText() {
  return fps ? frameTimeText(currentFrame(), fps) : secondsText(Math.max(0, displayedTime));
}

function completeSelection() {
  if (!selection) return null;
  if (fps && selection.inFrame !== undefined && selection.outFrame !== undefined) {
    return normalizeSelection(selection.inFrame, selection.outFrame);
  }
  if (!fps && selection.inTime !== undefined && selection.outTime !== undefined) {
    return normalizeTimeSelection(selection.inTime, selection.outTime);
  }
  return null;
}

function canonicalizeSelection() {
  const marked = completeSelection();
  if (!marked) return;
  selection = fps
    ? {inFrame: marked.start_frame, outFrame: (marked.end_frame ?? marked.start_frame + 1) - 1}
    : {inTime: marked.start_s, outTime: marked.end_s ?? marked.start_s};
}

function timelinePercent(time) {
  const length = duration();
  return length === null ? 0 : Math.max(0, Math.min(100, time / length * 100));
}

function renderSelection() {
  if (review?.cover) {
    el.selection.hidden = true;
    el.selectionReadout.hidden = true;
    el.composeClearRange.hidden = true;
    el.composeTime.textContent = '';
    renderRangePanel();
    return;
  }
  const marked = completeSelection();
  renderRangePanel();
  const hasMark = selection && Object.keys(selection).length > 0;
  el.selection.hidden = !hasMark;
  el.selectionReadout.hidden = marked === null;
  el.composeClearRange.hidden = marked === null;
  if (!hasMark) {
    el.composeTime.textContent = currentPositionText();
    return;
  }
  let start;
  let end;
  if (fps) {
    start = marked ? frameStart(marked.start_frame, fps)
      : frameStart(selection.inFrame ?? selection.outFrame, fps);
    end = marked ? frameStart(marked.end_frame ?? marked.start_frame + 1, fps) : start;
  } else {
    start = marked ? marked.start_s : selection.inTime ?? selection.outTime;
    end = marked ? marked.end_s ?? marked.start_s : start;
  }
  el.selection.style.setProperty('--start', `${timelinePercent(start)}%`);
  el.selection.style.setProperty('--end', `${timelinePercent(end)}%`);
  el.selection.classList.toggle('incomplete', marked === null);
  if (marked) {
    const span = spanText(fps ? marked : {start_frame: null, ...marked}, fps);
    el.selectionText.textContent = `Marked ${span}`;
    el.composeTime.textContent = span;
  } else {
    el.composeTime.textContent = currentPositionText();
  }
}

function clearSelection() {
  selection = null;
  cutError = '';
  renderSelection();
}

function markSelection(edge) {
  if (!review || review.cover || cutBusy) return;
  cutError = '';
  canonicalizeSelection();
  selection ||= {};
  if (fps) selection[edge === 'in' ? 'inFrame' : 'outFrame'] = currentFrame();
  else selection[edge === 'in' ? 'inTime' : 'outTime'] = displayedTime;
  canonicalizeSelection();
  renderSelection();
}

function selectionWords(marked) {
  if (!marked || !wordsState.available || wordsState.version !== selectedVersion) return [];
  const start = fps ? marked.start_frame : marked.start_s;
  const end = fps ? marked.end_frame : marked.end_s;
  if (rangeWordsCache?.state !== wordsState || rangeWordsCache.start !== start
    || rangeWordsCache.end !== end) {
    const covered = wordsInRange(wordsState.words,
      fps ? {num: start * fps.den, den: fps.num} : start,
      fps ? {num: end * fps.den, den: fps.num} : end);
    const phrases = new Set(covered.map((word) => word.phrase));
    rangeWordsCache = {state: wordsState, start, end,
      covered: wordsState.words.filter((word) => word.phrase === undefined
        ? covered.includes(word) : phrases.has(word.phrase))};
  }
  return rangeWordsCache.covered;
}

function selectedRange() {
  const marked = completeSelection();
  return marked && (fps ? marked.end_frame !== null : marked.end_s !== null) ? marked : null;
}

function renderRangePanel() {
  const blocked = !review || notesLocked() || Boolean(review.media_changed);
  el.markStart.disabled = blocked || cutBusy;
  el.markEnd.disabled = blocked || cutBusy;
  const marked = selectedRange();
  el.rangePanel.hidden = !marked;
  if (!marked) return;
  const covered = selectionWords(marked);
  const state = cutState(wordsState.version === selectedVersion ? wordsState : null, covered);
  const start = fps ? frameStart(marked.start_frame, fps) : marked.start_s;
  const end = fps ? frameStart(marked.end_frame, fps) : marked.end_s;
  el.rangeLength.textContent = rangeLengthText(start, end);
  el.rangeWords.textContent = state.reason || (state.show ? cutWordsText(covered) : '');
  el.rangeWords.hidden = !state.show;
  el.rangePlay.disabled = blocked;
  el.rangeCut.hidden = !state.show;
  el.rangeCut.disabled = blocked || offline || !state.enabled || composeBusy || Boolean(editState)
    || switchingVersion || roundBusy || releaseBusy || answerBusy || cutBusy;
  for (const button of [el.rangeChange, el.rangeKeep]) {
    if (button) button.disabled = blocked || composeBusy || cutBusy || Boolean(editState) || switchingVersion;
  }
  el.rangeError.textContent = cutError.replace(/^Bad value for [^:]+: /u, '');
  el.rangeError.hidden = !cutError;
}

async function cutSelection() {
  const marked = selectedRange();
  if (!marked || !review || offline || review.media_changed || editState || composeBusy
    || switchingVersion || roundBusy || releaseBusy || answerBusy || cutBusy
    || wordsState.version !== selectedVersion || !cutState(wordsState, selectionWords(marked)).enabled) return;
  const version = selectedVersion;
  const note = String(el.rangeNote?.value ?? '').trim();
  const body = cutBody(marked, fps, note || (el.compose.hidden ? '' : el.composeText.value));
  cutBusy = true;
  composeBusy = true;
  cutError = '';
  updateComposeSubmit();
  renderVersions();
  renderSendBar();
  try {
    const created = await api(versionUrl('api/cut', version), {method: 'POST', body});
    selectedId = created.id;
    review.comments.push(created);
    if (!el.compose.hidden) closeCompose();
    if (el.rangeNote) el.rangeNote.value = '';
    clearSelection();
    renderHeader();
    renderComments();
    renderMarkers();
    try {
      await loadReview(version);
    } catch { /* Keep the saved comment visible when the refresh cannot reconnect. */ }
    showToast('Cut saved');
  } catch (error) {
    cutError = errorMessage(error);
    showStatus(cutError);
  } finally {
    cutBusy = false;
    composeBusy = false;
    updateComposeSubmit();
    renderVersions();
    renderSendBar();
  }
}

async function commentOnRange(kind) {
  // Change this and Keep this save a note on the marked part, right under the video.
  const marked = selectedRange();
  if (!marked || !review || notesLocked() || review.media_changed || composeBusy || cutBusy || editState) return;
  let text = String(el.rangeNote?.value ?? '').trim();
  if (!text && kind === 'fix') {
    cutError = 'Say what should change, then press Change this.';
    renderRangePanel();
    el.rangeNote?.focus();
    return;
  }
  if (!text) text = 'Keep this part as it is.';
  composeBusy = true;
  cutError = '';
  renderRangePanel();
  try {
    const created = await postNote({kind, target: null, text, ...marked});
    if (el.rangeNote) el.rangeNote.value = '';
    clearSelection();
    if (created === null) return;
    selectedId = created.id;
    await loadReview();
    showToast(kind === 'keep' ? 'Keep saved' : 'Note saved');
  } catch (error) {
    cutError = errorMessage(error);
    showStatus(cutError);
  } finally {
    composeBusy = false;
    updateComposeSubmit();
    renderVersions();
    renderSendBar();
  }
}

function updateTimeline() {
  if (review === null) return;
  if (review.cover) {
    el.readout.textContent = '';
    el.composeTime.textContent = '';
    renderSelection();
    renderPin();
    return;
  }
  const length = duration();
  const current = currentPositionText();
  const total = length === null ? 'unknown' : secondsText(length);
  el.readout.textContent = `${current} / ${total}`;
  el.readout.title = fps ? `Frame ${currentFrame()}` : '';
  const position = timelinePercent(displayedTime);
  el.playhead.style.setProperty('--position', `${position}%`);
  el.videoMapPlayhead.style.setProperty('--position', `${position}%`);
  el.scrubber.setAttribute('aria-valuenow', String(Math.round(position)));
  el.scrubber.setAttribute('aria-valuetext', current);
  renderSelection();
  renderPin();
}

function setDisplayedTime(time) {
  if (!Number.isFinite(time)) return;
  displayedTime = Math.max(0, time);
  updateTimeline();
}

function seekFrame(frame) {
  if (!fps) return;
  rangePlayback = null;
  const target = Math.max(0, Math.min(lastFrame(), frame));
  const middle = frameMid(target, fps);
  manualSeek = true;
  el.video.pause();
  el.video.currentTime = middle;
  setDisplayedTime(middle);
}

function seekTime(time) {
  rangePlayback = null;
  const length = duration();
  const target = Math.max(0, length === null ? time : Math.min(length, time));
  manualSeek = true;
  el.video.pause();
  el.video.currentTime = target;
  setDisplayedTime(target);
}

function seekComment(comment) {
  selectedId = comment.id;
  if (review?.cover) {
    renderComments();
    const list = isOpenComment(comment) ? el.list : el.doneList;
    list.querySelector?.(`[data-comment-id="${comment.id}"]`)?.scrollIntoView?.({block: 'nearest'});
    return;
  }
  if (fps && comment.start_frame !== null) seekFrame(comment.pin?.frame ?? comment.start_frame);
  else seekTime(comment.pin?.time_s ?? comment.start_s);
  renderComments();
}

function pinMode() {
  return Boolean(review && !replyNavigationBlocked(true) && !activeWrites && !cutBusy
    && (editState || !el.compose.hidden));
}

function activePictureRect() {
  if (review?.cover) {
    return pictureRect(el.coverImage.getBoundingClientRect(),
      el.coverImage.naturalWidth, el.coverImage.naturalHeight);
  }
  return pictureRect(el.video.getBoundingClientRect(),
    el.video.videoWidth, el.video.videoHeight);
}

function pinWrapRect() {
  const media = review?.cover ? el.coverImage : el.video;
  return (media.closest?.('.video-wrap') ?? el.pinLayer?.parentElement ?? media).getBoundingClientRect();
}

function positionPinMarker(left, top) {
  if (pinPosition.left !== left) {
    el.pinMarker.style.setProperty('--pin-left', left);
    pinPosition.left = left;
  }
  if (pinPosition.top !== top) {
    el.pinMarker.style.setProperty('--pin-top', top);
    pinPosition.top = top;
  }
}

function renderPin() {
  renderCaptionAccess();
  const draft = editState ? editState.pin : composePin;
  const pinHint = review?.cover
    ? 'Tap the cover to pin a spot (optional).'
    : 'Tap the picture to pin a spot (optional).';
  const composeText = composePin ? pinText(composePin) : pinHint;
  if (el.composePinText.textContent !== composeText) el.composePinText.textContent = composeText;
  if (el.composePinRemove.hidden !== !composePin) el.composePinRemove.hidden = !composePin;
  if (editState?.pinText) {
    const editText = draft ? pinText(draft) : pinHint;
    if (editState.pinText.textContent !== editText) editState.pinText.textContent = editText;
    if (editState.pinRemove.hidden !== !draft) editState.pinRemove.hidden = !draft;
  }
  if (review?.cover) {
    const blocked = notesLocked() || switchingVersion || Boolean(review.media_changed);
    const numbers = coverPinNumbers(review.comments);
    const canMeasure = typeof el.coverImage.getBoundingClientRect === 'function';
    const rect = canMeasure ? activePictureRect() : null;
    const wrap = canMeasure ? pinWrapRect() : null;
    if (el.coverPins) {
      el.coverPins.replaceChildren();
      let placed = 0;
      if (!blocked && rect && wrap) {
        for (const comment of sortComments(openComments())) {
          const number = numbers.get(comment.id);
          if (!number || editState?.id === comment.id) continue;
          const centre = pinPoint(rect, comment.pin);
          const marker = makeButton(
            String(number),
            `cover-pin-marker${comment.ask ? ' ask' : ''}${selectedId === comment.id ? ' selected' : ''}`,
            () => seekComment(comment),
          );
          marker.dataset.commentId = comment.id;
          marker.setAttribute('aria-label', comment.ask
            ? `Question ${number} from ${agentName()} pin`
            : `Note ${number} pin`);
          marker.setAttribute('aria-pressed', String(selectedId === comment.id));
          marker.style.setProperty('--pin-left', `${centre.left - wrap.left}px`);
          marker.style.setProperty('--pin-top', `${centre.top - wrap.top}px`);
          el.coverPins.append(marker);
          placed += 1;
        }
      }
      el.coverPins.hidden = placed === 0;
    }
    const isDraft = pinMode() && Boolean(draft);
    const visible = isDraft && !blocked;
    if (el.pinLayer.hidden !== !visible) el.pinLayer.hidden = !visible;
    if (!visible) return;
    const draftNumber = editState
      ? (numbers.get(editState.id) ?? (numbers.size + 1)) : (numbers.size + 1);
    el.pinMarker.classList?.add?.('cover-pin-draft');
    el.pinMarker.textContent = String(draftNumber);
    el.pinMarker.setAttribute('aria-label',
      `Draft note ${draftNumber} pin. Drag or use the arrow keys to move it.`);
    if (!rect || !wrap) return;
    const centre = pinPoint(rect, draft);
    positionPinMarker(`${centre.left - wrap.left}px`, `${centre.top - wrap.top}px`);
    return;
  }
  if (el.coverPins) {
    el.coverPins.hidden = true;
    el.coverPins.replaceChildren();
  }
  el.pinMarker.classList?.remove?.('cover-pin-draft');
  if (el.pinMarker.textContent) el.pinMarker.textContent = '';
  el.pinMarker.setAttribute('aria-label',
    'Pinned spot. Drag or use the arrow keys to move it.');
  const comment = editState?.comment ?? review?.comments.find((item) => item.id === selectedId);
  const isDraft = pinMode() && (editState ? editState.pinTouched : !el.compose.hidden);
  const pin = isDraft ? draft : (editState ? editState.pin : comment?.pin);
  const visible = pin && !notesLocked() && !switchingVersion && !review?.media_changed && el.video.paused
    && (isDraft || pinShown({...comment, pin}, fps, fps ? currentFrame() : null, displayedTime));
  if (el.pinLayer.hidden !== !visible) el.pinLayer.hidden = !visible;
  if (!visible) return;
  const rect = activePictureRect();
  const centre = pinPoint(rect, pin);
  const wrap = pinWrapRect();
  positionPinMarker(`${centre.left - wrap.left}px`, `${centre.top - wrap.top}px`);
}

function setDraftPin(pin) {
  if (!pinMode()) return;
  if (!review?.cover) el.video.pause();
  if (editState) {
    editState.pin = pin;
    editState.pinTouched = true;
    editState.errorNode.textContent = '';
  } else {
    composePin = pin;
    el.composeError.textContent = '';
  }
  renderPin();
}

function currentCaption() {
  if (offline || switchingVersion || review?.media_changed || !el.video.paused
    || captionsState.version !== selectedVersion || !captionsState.available) return null;
  return captionsState.phrases.find((phrase) => phrase.start <= displayedTime
    && displayedTime < phrase.end) ?? null;
}

function renderCaptionAccess() {
  if (!el.fixCaption) return;
  el.fixCaption.hidden = !currentCaption();
  el.fixCaption.disabled = replyNavigationBlocked() || activeWrites || cutBusy
    || !el.compose.hidden || Boolean(editState);
}

function closeCaptionFix(focus = true) {
  if (composeBusy) return;
  captionEdit = null;
  el.captionFix.hidden = true;
  if (focus) el.fixCaption.focus();
}

function openCaptionFix(phrase = currentCaption()) {
  if (!phrase || replyNavigationBlocked() || activeWrites || cutBusy
    || editState || !el.compose.hidden || !currentCaption()) return;
  captionEdit = {words: [], version: selectedVersion};
  el.captionFix.hidden = false;
  el.captionTo.value = '';
  el.captionTo.disabled = true;
  el.captionSave.disabled = true;
  el.captionEvery.checked = false;
  el.captionEveryLabel.hidden = true;
  el.captionError.textContent = '';
  el.captionWords.replaceChildren();
  let firstWord = null;
  for (const word of phrase.words) {
    const chip = makeButton(word.text, '', () => {
      if (composeBusy || word.editable === false) return;
      const words = captionRange(phrase.words, captionEdit.words, word);
      captionEdit.words = words;
      for (const [i, button] of el.captionWords.querySelectorAll('button').entries()) {
        button.setAttribute('aria-pressed', String(words.includes(phrase.words[i])));
      }
      el.captionTo.disabled = false;
      el.captionTo.value = words.map((item) => item.text).join(' ');
      el.captionEvery.checked = false;
      el.captionEveryLabel.hidden = words.length > 1 || word.repeats < 2;
      el.captionSave.disabled = false;
      el.captionTo.focus();
      el.captionTo.setSelectionRange(0, el.captionTo.value.length);
    });
    chip.setAttribute('aria-pressed', 'false');
    chip.disabled = word.editable === false;
    el.captionWords.append(chip);
    if (chip.disabled) {
      const reason = document.createElement('span');
      reason.id = `caption-word-${word.id}-reason`;
      reason.textContent = word.reason;
      chip.setAttribute('aria-describedby', reason.id);
      el.captionWords.append(reason);
    } else firstWord ??= chip;
  }
  (firstWord ?? el.captionCancel).focus();
}

async function saveCaptionFix() {
  if (!captionEdit?.words.length || replyNavigationBlocked() || activeWrites || cutBusy) return;
  const {words, version} = captionEdit;
  const word = words[0];
  const to = el.captionTo.value.trim();
  if (!to || [...to].length > 80 || /[\r\n\v\f\u0085\u2028\u2029]/u.test(to)) {
    el.captionError.textContent = 'Use 1 to 80 characters with no newlines.';
    return;
  }
  composeBusy = true;
  el.captionSave.disabled = true;
  el.captionCancel.disabled = true;
  el.captionTo.disabled = true;
  el.captionEvery.disabled = true;
  el.captionError.textContent = '';
  try {
    if (words.length > 1) {
      if (words.some((item) => item.one_off)) {
        throw new Error('Undo the single-word fix before correcting this phrase.');
      }
      const from = words.map((item) => item.heard).join(' ').replace(/^[.,!?;:]+|[.,!?;:]+$/gu, '');
      const request = spellingRequest('fix', 'caption', from, to);
      const end = words.at(-1).end;
      const at = displayedTime >= word.start && displayedTime < end
        ? displayedTime : (word.start + end) / 2;
      const position = fps ? {start_frame: Math.min(lastFrame(), frameAt(at, fps))} : {start_s: at};
      const created = await postNote({kind: 'fix', target: 'caption', request,
        text: requestText(request), ...position});
      if (created === null) {
        composeBusy = false;
        closeCaptionFix();
        return;
      }
    } else {
      await api(versionUrl('api/caption-fixes', version), {method: 'POST',
        body: {word: word.id, start: word.start, to,
          every_time: word.repeats > 1 && el.captionEvery.checked}});
    }
    await loadReview(version);
    composeBusy = false;
    closeCaptionFix();
    showToast('Caption fix saved. Send your notes when ready.');
  } catch (error) {
    el.captionError.textContent = errorMessage(error);
  } finally {
    composeBusy = false;
    el.captionSave.disabled = false;
    el.captionCancel.disabled = false;
    el.captionTo.disabled = false;
    el.captionEvery.disabled = false;
    renderCaptionAccess();
    renderVersions();
    renderSendBar();
  }
}

async function undoCaptionFix(id) {
  if (composeBusy || offline || switchingVersion) return;
  composeBusy = true;
  try {
    await api(versionUrl('api/caption-fixes', selectedVersion), {method: 'POST', body: {undo: id}});
    await loadReview(selectedVersion);
    showToast('Caption fix undone.');
  } catch (error) {
    showStatus(errorMessage(error));
  } finally {
    composeBusy = false;
    renderCaptionAccess();
    renderVersions();
    renderSendBar();
  }
}

function placePin(event) {
  if (ignorePinClick) { ignorePinClick = false; return; }
  if (review?.cover) {
    if (replyNavigationBlocked(true) || activeWrites || cutBusy) return;
    const rect = activePictureRect();
    const pin = pinAt(rect, event.clientX, event.clientY);
    if (!pin) return;
    if (pinMode()) setDraftPin(pin);
    else openCompose({pin});
    return;
  }
  if (!el.video.paused) { el.video.pause(); return; }
  const rect = activePictureRect();
  const pin = pinAt(rect, event.clientX, event.clientY);
  const caption = currentCaption() && captionAt(captionsState, displayedTime, rect,
    event.clientX, event.clientY, fps ? currentFrame() : null);
  if (caption && !pinMode()) { openCaptionFix(caption); return; }
  if (pinMode()) {
    if (pin) setDraftPin(pin);
  } else if (!pin) togglePlayback();
  else openCompose({pin});
}

function movePin(event) {
  if (pinDrag?.id !== event.pointerId || !pinMode()) return;
  const rect = activePictureRect();
  const x = Math.max(rect.left, Math.min(rect.left + rect.width, event.clientX));
  const y = Math.max(rect.top, Math.min(rect.top + rect.height, event.clientY));
  if (event.clientX !== pinDrag.x || event.clientY !== pinDrag.y) pinDrag.moved = true;
  if (pinDrag.moved) setDraftPin(pinAt(rect, x, y));
}

function playRange(span) {
  if (span.id) selectedId = span.id;
  if (fps && span.end_frame !== null) {
    const target = frameMid(span.start_frame, fps);
    const atStart = !el.video.seeking && Math.abs(el.video.currentTime - target) < 0.00001;
    seekFrame(span.start_frame);
    rangePlayback = {endFrame: span.end_frame, starting: true};
    if (atStart) startRangePlayback();
  } else if (span.end_s !== null && span.end_s !== undefined) {
    const target = span.start_s;
    const atStart = !el.video.seeking && Math.abs(el.video.currentTime - target) < 0.00001;
    seekTime(span.start_s);
    rangePlayback = {endTime: span.end_s, starting: true};
    if (atStart) startRangePlayback();
  } else return;
  renderComments();
}

function startRangePlayback() {
  if (!rangePlayback?.starting || rangePlayback.playRequested || el.video.seeking) return;
  const playback = rangePlayback;
  playback.playRequested = true;
  el.video.play().catch((error) => {
    if (rangePlayback !== playback) return;
    rangePlayback = null;
    showStatus(errorMessage(error));
  });
}

function checkRangeStop(time) {
  if (!rangePlayback || rangePlayback.starting) return;
  if (rangePlayback.endFrame !== undefined && frameAt(time, fps) >= rangePlayback.endFrame - 1) {
    seekFrame(rangePlayback.endFrame - 1);
  } else if (rangePlayback.endTime !== undefined && time >= rangePlayback.endTime) {
    seekTime(rangePlayback.endTime);
  }
}

function stepFrame(direction) {
  if (review?.cover) return;
  if (!el.video.paused) {
    el.video.pause();
  }
  if (fps) seekFrame(currentFrame() + direction);
  else seekTime(displayedTime + direction / 30);
}

function togglePlayback() {
  if (review?.cover) return;
  rangePlayback = null;
  if (el.video.paused) {
    el.video.play().catch((error) => showStatus(errorMessage(error)));
  } else {
    el.video.pause();
  }
}

function snapPausedFrame() {
  if (!fps || manualSeek) return;
  const middle = frameMid(currentFrame(), fps);
  if (Math.abs(el.video.currentTime - middle) > 0.00001) el.video.currentTime = middle;
  setDisplayedTime(middle);
}

function copyFallback(text) {
  el.copyFallbackText.value = text;
  if (!el.copyFallback.open) el.copyFallback.showModal();
  el.copyFallbackText.focus();
  el.copyFallbackText.select();
}

function showToast(message) {
  el.toast.textContent = message;
  el.toast.classList.add('visible');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.toast.classList.remove('visible'), 2500);
}

function copyText(text, count) {
  // Start the clipboard request within the click handler's user gesture.
  try {
    if (!navigator.clipboard?.writeText) {
      copyFallback(text);
      return;
    }
    navigator.clipboard.writeText(text).then(
      () => showToast(count == null ? 'Copied chapters' : count === 0 ? 'Copied feedback' :
        `Copied ${count} ${count === 1 ? 'comment' : 'comments'}`),
      () => copyFallback(text),
    );
  } catch {
    copyFallback(text);
  }
}

function fitVideo(video) {
  // Size the player to the video's own shape so a vertical video fills a phone.
  if (video?.style && video.videoWidth && video.videoHeight) {
    video.style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`;
  }
}

function fitPlayer() {
  if (review?.cover) return;
  if (window.innerWidth <= 960 && !phoneLayout?.matches) {
    el.video.style.removeProperty('max-height');
    return;
  }
  const video = el.video.getBoundingClientRect();
  const controls = (phoneLayout?.matches ? el.playPause
    : el.playPause.closest('.playback-controls')).getBoundingClientRect();
  const below = controls.bottom - video.bottom;
  const available = window.innerHeight - (video.top + window.scrollY) - below - 24;
  el.video.style.maxHeight = `${Math.max(180, Math.floor(available))}px`;
}

function renderHeader() {
  if (el.rangeNote) el.rangeNote.placeholder = `Add a note for ${agentName()}. Needed for Change this; optional for Cut and Keep.`;
  const media = review.media;
  const title = review.series?.project ? (review.series.title || projectTitle(media.name)) : media.name;
  el.name.textContent = parentReview?.project.title ?? title;
  if (el.reviewHeading) {
    el.reviewHeading.hidden = !review.cover || Boolean(parentReview);
    if (review.cover) el.reviewHeading.textContent = review.cover.for?.name ? `Review this cover for ${review.cover.for.name}` : 'Review this cover';
  }
  document.title = review.cover
    ? `Review this cover · ${title} · Yap Studio`
    : `${title} · Yap Studio review`;
  const length = duration();
  const facts = [length === null ? 'Unknown length' : secondsText(length)];
  if (review.series?.project) facts.unshift(`Version ${selectedVersion}`);
  el.facts.textContent = review.cover ? 'Cover' : facts.join(' · ');
  const note = review.series?.project ? seriesVersion(selectedVersion)?.note : null;
  if (el.versionNote) {
    el.versionNote.hidden = !note;
    el.versionNote.textContent = note ? `${agentName()}'s notes: ${note}` : '';
  }
  const home = homeUrl(review.home, location.hostname);
  if (el.homeLink) {
    el.homeLink.hidden = !home;
    if (home) el.homeLink.href = home;
    const label = home && home === review.home?.phone_url ? phoneLinkLabel(review.home.phone_via) : '';
    el.homeLink.textContent = 'Back to Yap Studio' + (label ? ` · ${label}` : '');
  }
  renderAllVideos();
  el.copy.disabled = openComments().length === 0;
  const phoneLink = $('phone-link');
  if (phoneLink) {
    phoneLink.hidden = !review.phone;
    if (review.phone) {
      phoneLink.href = review.phone.url;
      phoneLink.textContent = `Open on your phone: ${phoneLinkLabel(review.phone.via)}`;
    }
  }
  el.copyHint.textContent = el.copy.disabled ? 'Add a note to copy.' : '';
  el.copyHint.hidden = !el.copy.disabled;
  if (fps === null) {
    el.previousFrame.textContent = '← 1/30 s';
    el.previousFrame.setAttribute('aria-label', 'Back one thirtieth of a second');
    el.nextFrame.textContent = '1/30 s →';
    el.nextFrame.setAttribute('aria-label', 'Forward one thirtieth of a second');
    el.shortcutHint.textContent = 'Space play/pause · C comment · I/O mark range · X clear · ← → nudge 1/30 s · click the paused picture to pin a spot';
  } else {
    el.previousFrame.textContent = '← Frame';
    el.previousFrame.setAttribute('aria-label', 'Previous frame');
    el.nextFrame.textContent = 'Frame →';
    el.nextFrame.setAttribute('aria-label', 'Next frame');
    el.shortcutHint.textContent = 'Space play/pause · C comment · I/O mark range · X clear · ← → step one frame · click the paused picture to pin a spot';
  }
}

function seriesVersion(number) {
  return review?.series?.versions.find((item) => item.number === number);
}

function renderChecks(version) {
  if (!el.checks) return;
  const groups = version?.check_groups ?? [];
  el.checks.hidden = !groups.length;
  el.checksList.replaceChildren();
  if (!groups.length) return;
  const totals = [];
  for (const [severity, name] of [['fail', 'failure'], ['warn', 'warning']]) {
    const n = groups.reduce((sum, g) => sum + (g.severity === severity ? g.count : 0), 0);
    if (n) totals.push(`${n} ${name}${n === 1 ? '' : 's'}`);
  }
  el.checksTitle.textContent = totals.length ? `Final video · ${totals.join(', ')}` : 'Final video';
  for (const group of groups) {
    const label = group.severity === 'info' ? group.label
      : `${group.severity === 'fail' ? 'Failed · ' : ''}${group.label} × ${group.count}`;
    const time = group.time_s;
    const row = document.createElement('div');
    row.textContent = label;
    if (Number.isFinite(time)) {
      row.append(' ', makeButton(`First at ${secondsText(time)}`, '', () => seekTime(time)));
    }
    el.checksList.append(row);
  }
}

function renderVersions() {
  updateFindingControls();
  const series = review.series;
  renderChecks(seriesVersion(selectedVersion));
  const chapterText = series?.versions.find((item) => item.number === selectedVersion)?.youtube_chapters;
  if (el.youtubeChapters) {
    el.youtubeChapters.hidden = !chapterText;
    el.youtubeChapterText.textContent = chapterText ?? '';
    el.youtubeChapterCopy.onclick = () => copyText(chapterText);
  }
  el.versionBar.hidden = !series;
  if (!series) {
    renderVersionChain();
    return;
  }
  el.versionButtons.replaceChildren();
  for (const item of series.versions) {
    const label = item.report_subject === 'cut' ? 'Cut checks only' : reportStatusLabel(item.report_status);
    const button = makeButton(`Version ${item.number} · ${label}`,
      '', () => selectVersion(item.number));
    button.setAttribute('aria-pressed', String(item.number === selectedVersion));
    button.disabled = offline || switchingVersion || composeBusy || roundBusy || answerBusy || releaseBusy
      || tasteSaving.size > 0 || voiceFixSaving.size > 0
      || Boolean(editState?.busy);
    for (const text of versionBadges(item.number, series)) {
      const badge = document.createElement('span');
      badge.className = `version-badge ${text.toLowerCase()}`;
      badge.textContent = text;
      button.append(badge);
    }
    el.versionButtons.append(button);
  }
  el.versionActions.hidden = !series.project;
  const approved = selectedVersion === series.approved?.version;
  el.rollback.hidden = selectedVersion === series.current_version;
  const story = storyCutStep(series, selectedVersion, review.home);
  el.approve.hidden = approved || story.hideApprove;
  if (el.makeFinal) {
    el.makeFinal.hidden = !story.offerFinal;
    el.makeFinal.disabled = Boolean(story.requested);
    el.makeFinal.textContent = story.requested ? `${agentName()} is making the final` : 'Make the final video';
  }
  if (el.approveHint) el.approveHint.textContent = approved
    ? 'This version is approved. Your download is ready.' : story.hint;
  const blocked = offline || releaseBusy || switchingVersion || composeBusy || roundBusy
    || answerBusy || tasteSaving.size > 0 || voiceFixSaving.size > 0
    || Boolean(editState?.busy) || Boolean(review.media_changed);
  el.rollback.disabled = blocked;
  const selected = seriesVersion(selectedVersion);
  const unchecked = selected?.final && 'report_subject' in selected && !selected.report_status;
  el.approve.disabled = blocked || unchecked || selected?.report_status === 'fail';
  if (!approved && el.approveHint && (unchecked || selected?.report_status === 'fail')) {
    el.approveHint.textContent = unchecked ? 'This final has no matching checks.'
      : 'Fix the failed checks before approving this version.';
  }
  if (el.makeFinal && blocked) el.makeFinal.disabled = true;
  for (const [link, path] of [[el.downloadVideo, 'api/download'],
    [el.downloadReport, 'api/download/report']]) {
    link.hidden = !series.project || !approved;
    link.setAttribute('aria-disabled', String(offline));
    link.tabIndex = offline ? -1 : 0;
    if (approved && !offline) link.href = versionUrl(path, selectedVersion, token);
    else link.removeAttribute('href');
  }
  el.compareToggle.disabled = series.versions.length < 2 || switchingVersion;
  if (compareVersion === null || compareVersion === selectedVersion) {
    compareVersion = defaultCompareVersion(selectedVersion, series.versions);
    mapGeneration += 1;
  }
  el.compareVersion.replaceChildren();
  for (const item of series.versions.filter((item) => item.number !== selectedVersion)) {
    const option = document.createElement('option');
    option.value = String(item.number);
    option.textContent = `v${item.number}${item.number === series.newest ? ' · Latest' : ''}`;
    el.compareVersion.append(option);
  }
  el.compareVersion.value = String(compareVersion);
  history.replaceState(null, '', versionUrl(
    `${location.pathname}${location.search}${location.hash}`, selectedVersion));
  if (compareOpen) setCompareOpen(true);
  renderVersionChain();
}

function renderVersionChain() {
  if (!el.versionChanges || !el.versionChain) return;
  const series = review?.series;
  if (!series || series.versions.length < 2) {
    el.versionChanges.hidden = true;
    el.versionChain.replaceChildren();
    return;
  }
  if (selectedVersion !== null && selectedVersion !== undefined
    && !seenChainVersions.has(selectedVersion)) {
    seenChainVersions.add(selectedVersion);
    openedChainVersions.add(selectedVersion);
  }
  const chain = [...series.versions]
    .filter((item) => item.number <= selectedVersion)
    .sort((a, b) => a.number - b.number);
  el.versionChanges.hidden = false;
  el.versionChain.replaceChildren();
  const threads = series.threads ?? [];
  const findThread = (note) => threads.find(
    (thread) => thread.version === note.version && thread.id === note.id,
  );
  for (const item of chain) {
    const row = document.createElement('li');
    row.className = 'version-link';
    const parts = [`Version ${item.number}`];
    if (item.number === 1) {
      parts.push('first version');
    } else if (Array.isArray(item.changes)) {
      const count = item.changes.length;
      parts.push(`${count} ${count === 1 ? 'change' : 'changes'}`);
    }
    const noteCount = item.comment_count ?? 0;
    if (noteCount > 0) {
      parts.push(`${noteCount} ${noteCount === 1 ? 'note' : 'notes'}`);
    }
    const summaryText = parts.join(' · ');
    const hasUnavailable = item.number > 1 && item.changes === null;
    const changes = item.number > 1 && Array.isArray(item.changes) ? item.changes : [];
    if (!hasUnavailable && changes.length === 0) {
      const line = document.createElement('p');
      line.className = 'version-summary';
      line.textContent = summaryText;
      row.append(line);
      el.versionChain.append(row);
      continue;
    }
    const details = document.createElement('details');
    details.open = openedChainVersions.has(item.number);
    details.addEventListener('toggle', () => {
      if (details.isConnected === false) return;
      if (details.open) openedChainVersions.add(item.number);
      else openedChainVersions.delete(item.number);
    });
    const summary = document.createElement('summary');
    summary.textContent = summaryText;
    details.append(summary);
    if (hasUnavailable) {
      const unavailable = document.createElement('p');
      unavailable.className = 'muted change-unavailable';
      unavailable.textContent = 'Could not compare this version.';
      details.append(unavailable);
    } else {
      const list = document.createElement('ul');
      list.className = 'change-list';
      for (const change of changes) {
        const line = document.createElement('li');
        line.className = 'change-line';
        const text = document.createElement('span');
        text.className = 'change-text';
        text.textContent = change.text ?? '';
        line.append(text);
        if (change.kind === 'spelling' && item.number === selectedVersion
            && Number.isFinite(change.time_s)) {
          line.append(makeButton(`At ${change.time_s.toFixed(2)}s`, 'link-button change-time', () => {
            seekTime(change.time_s);
            el.players?.scrollIntoView?.({block: 'start'});
          }));
        }
        const notes = Array.isArray(change.notes) ? change.notes : [];
        if (notes.length > 0) {
          for (const note of notes) {
            const thread = findThread(note);
            const button = makeButton(
              `Your note: "${note.text ?? ''}"`,
              'link-button change-note',
              () => {
                if (!thread) return;
                const result = openThread(thread);
                el.players?.scrollIntoView?.({block: 'start'});
                return result;
              },
            );
            button.disabled = !thread;
            line.append(button);
          }
        } else if (showsNoNote(change.kind)) {
          const tag = document.createElement('span');
          tag.className = 'no-note';
          tag.textContent = 'no note';
          line.append(tag);
        }
        list.append(line);
      }
      details.append(list);
    }
    row.append(details);
    el.versionChain.append(row);
  }
}

async function releaseVersion(action) {
  if (offline || releaseBusy || switchingVersion || composeBusy || roundBusy
    || answerBusy || tasteSaving.size > 0 || voiceFixSaving.size > 0
    || editState?.busy || !review?.series?.project) return;
  const version = selectedVersion;
  const message = action === 'rollback'
    ? `Make v${version} current? The next notes build from v${version}.`
    : `Approve v${version}? This allows its video and check report to be downloaded.`;
  if (!confirm(message)) return;
  releaseBusy = true;
  renderVersions();
  renderSendBar();
  try {
    const result = await api(`api/${action}`, {method: 'POST', body: {version}});
    if (action === 'approve') {
      approvedVersion = version;
      loadVersion += 1;
      clearInterval(refreshTimer);
      clearPlayerDeadlines();
      playerGeneration += 1;
      playerRecoveryPending = false;
      review.series.approved = {version};
      const message = approvalConfirmation(seriesVersion(version), review.home, location.hostname);
      el.approvalTitle.textContent = message.title;
      el.approvalText.textContent = message.text;
      el.approvalHome.hidden = !message.url;
      if (message.url) el.approvalHome.href = message.url;
      el.approval.hidden = false;
      el.video.pause();
      el.approval.scrollIntoView({block: 'center'});
      if (review.project && version === review.series.newest) await openNextVideo();
      return;
    }
    await loadReview(version);
    if (action === 'rollback' && result.not_restored?.length) {
      showStatus(`Current version: v${version}. Not restored: ${result.not_restored.join(', ')}.`);
    }
  } catch (error) {
    showStatus(errorMessage(error));
  } finally {
    releaseBusy = false;
    renderVersions();
    renderSendBar();
  }
}

async function requestFinal() {
  if (offline || releaseBusy || voiceFixSaving.size > 0 || !review?.series?.project) return;
  releaseBusy = true;
  renderVersions();
  try {
    await api('api/final', {method: 'POST', body: {version: selectedVersion}});
    await loadReview(selectedVersion);
    showStatus('');
  } catch (error) {
    showStatus(errorMessage(error));
  } finally {
    releaseBusy = false;
    renderVersions();
  }
}

async function selectVersion(number) {
  if (offline || number === selectedVersion || switchingVersion || openingReplyEvidence
    || composeBusy || roundBusy || releaseBusy
    || answerBusy || tasteSaving.size > 0 || voiceFixSaving.size > 0 || askSaving.size > 0
    || editState?.busy) return;
  switchingVersion = true;
  renderPin();
  updateReplyEvidenceButtons();
  updateAskControls();
  replyEvidenceTime = null;
  mapGeneration += 1;
  el.video.pause();
  el.players.closest('main').inert = true;
  renderVersions();
  try {
    await loadReview(number);
  } catch { /* loadReview displays the error while retaining the selected version. */ }
  finally {
    switchingVersion = false;
    renderPin();
    el.players.closest('main').inert = false;
    renderVersions();
    renderThreads();
    renderSendBar();
    updateTasteControls();
    updateVoiceFixControls();
    updateAskControls();
  }
}

function setCompareOpen(open, number = compareVersion) {
  if (!review?.series || review.series.versions.length < 2) return;
  if (!open || number !== compareVersion) replyEvidenceTime = null;
  compareOpen = open;
  compareVersion = number;
  el.comparePanel.hidden = !open;
  el.players.classList.toggle('compare-open', open);
  el.compareToggle.setAttribute('aria-expanded', String(open));
  el.compareVersion.value = String(number);
  if (!open) {
    el.compareVideo.pause();
    mapGeneration += 1;
    clearTimeout(matchTimer);
    return;
  }
  const source = versionUrl('media', number, token);
  if (el.compareVideo.getAttribute('src') !== source) {
    el.compareVideo.pause();
    el.compareVideo.src = source;
    el.mapStatus.textContent = '';
    el.mapCandidates.replaceChildren();
    mapGeneration += 1;
  }
}

async function seekPlayer(player, time, navigationCurrent = null) {
  if (player.readyState < 1) {
    await new Promise((resolve, reject) => {
      const cleanup = () => {
        clearTimeout(timer);
        player.removeEventListener('loadedmetadata', ready);
        player.removeEventListener('error', failed);
      };
      const ready = () => { cleanup(); resolve(); };
      const failed = () => { cleanup(); reject(new Error('Could not load this version.')); };
      const timer = setTimeout(failed, 10000);
      player.addEventListener('loadedmetadata', ready, {once: true});
      player.addEventListener('error', failed, {once: true});
    });
  }
  if (navigationCurrent && !navigationCurrent()) return;
  player.pause();
  player.currentTime = Math.max(0, Math.min(time, player.duration || Infinity));
}

async function matchMoment(reverse = false) {
  if (!compareOpen || switchingVersion) return;
  const generation = ++mapGeneration;
  const from = reverse ? compareVersion : selectedVersion;
  const to = reverse ? selectedVersion : compareVersion;
  const source = reverse ? el.compareVideo : el.video;
  const destination = reverse ? el.video : el.compareVideo;
  const sourceFacts = seriesVersion(from);
  const targetFacts = seriesVersion(to);
  if (!sourceFacts || !targetFacts) return;
  const rate = sourceFacts.cfr ? parseFps(sourceFacts.fps) : null;
  const params = new URLSearchParams({from: String(from), to: String(to)});
  if (rate) params.set('frame', String(frameAt(source.currentTime, rate)));
  else params.set('time', String(source.currentTime));
  try {
    const mapped = await api(`api/map?${params}`);
    if (generation !== mapGeneration || !compareOpen) return;
    const targetRate = targetFacts.cfr ? parseFps(targetFacts.fps) : null;
    const last = targetRate && Number.isFinite(targetFacts.duration_s)
      ? frameCount(targetFacts.duration_s, targetRate) - 1 : Infinity;
    const position = targetRate && mapped.frame !== null
      ? frameMid(Math.min(mapped.frame, last), targetRate) : mapped.time_s;
    if (reverse) suppressMatchUntil = performance.now() + 350;
    await seekPlayer(destination, position);
    if (generation !== mapGeneration || !compareOpen) return;
    if (reverse) setDisplayedTime(destination.currentTime);
    el.mapStatus.textContent = mapStatusMessage(mapped.status, to);
    el.mapCandidates.replaceChildren();
    for (const candidate of mapped.candidates) {
      const button = makeButton(`v${to} · ${secondsText(candidate.start)} · ${candidate.segment}`,
        '', async () => {
          if (reverse) suppressMatchUntil = performance.now() + 350;
          const time = targetRate ? frameMid(frameAt(candidate.start, targetRate), targetRate)
            : candidate.start;
          try {
            await seekPlayer(destination, time);
            if (reverse) setDisplayedTime(destination.currentTime);
          } catch (error) { el.mapStatus.textContent = errorMessage(error); }
        });
      el.mapCandidates.append(button);
    }
  } catch (error) {
    if (generation === mapGeneration) el.mapStatus.textContent = errorMessage(error);
  }
}

function scheduleMatch() {
  if (!compareOpen || switchingVersion || openingReplyEvidence
    || performance.now() < suppressMatchUntil) return;
  // Keep the measured pair until the creator moves away from this evidence moment.
  if (replyEvidenceTime !== null && el.video.paused
    && Math.abs(el.video.currentTime - replyEvidenceTime) < 0.001) return;
  replyEvidenceTime = null;
  clearTimeout(matchTimer);
  matchTimer = setTimeout(() => matchMoment(), 150);
}

async function openThread(thread) {
  if (switchingVersion) return;
  setCompareOpen(true, thread.version);
  const facts = seriesVersion(thread.version);
  const rate = facts.cfr ? parseFps(facts.fps) : null;
  const frame = thread.pin?.frame ?? thread.start_frame;
  const time = rate && frame !== null
    ? frameMid(frame, rate) : thread.pin?.time_s ?? thread.start_s;
  try {
    await seekPlayer(el.compareVideo, time);
    await matchMoment(true);
  } catch (error) { el.mapStatus.textContent = errorMessage(error); }
}

function replyNavigationBlocked(queueable = false) {
  return (queueable ? notesLocked() : offline) || switchingVersion || openingReplyEvidence || composeBusy || roundBusy
    || releaseBusy || answerBusy || tasteSaving.size > 0 || voiceFixSaving.size > 0
    || Boolean(editState?.busy) || Boolean(review?.media_changed);
}

function updateReplyEvidenceButtons() {
  if (!review?.series?.threads?.length) return;
  const disabled = replyNavigationBlocked();
  for (const button of [...el.threadList.querySelectorAll('.reply-evidence'),
    ...el.threadDoneList.querySelectorAll('.reply-evidence')]) {
    button.disabled = disabled;
  }
}

async function openReplyEvidence(thread) {
  const reply = thread.reply;
  const moment = replyEvidence(reply)?.moment;
  if (replyNavigationBlocked() || !moment) return;
  const targetVersion = reply.version;
  // Start the reply's switch before blocking further version requests.
  const versionSelection = selectedVersion !== targetVersion ? selectVersion(targetVersion) : null;
  const navigation = loadVersion;
  let generation = null;
  const navigationCurrent = () => selectedVersion === targetVersion && navigation === loadVersion
    && (generation === null || generation === mapGeneration);
  openingReplyEvidence = true;
  clearTimeout(matchTimer);
  mapGeneration += 1;
  el.players.closest('main').inert = true;
  renderThreads();
  try {
    if (versionSelection) await versionSelection;
    // A failed or blocked switch keeps its status message and cannot use the old timeline.
    if (!navigationCurrent() || offline || review.media_changed) return;
    el.players.closest('main').inert = true;
    const oldFacts = seriesVersion(thread.version);
    const newFacts = seriesVersion(targetVersion);
    if (!oldFacts || !newFacts) throw new Error('Could not find the reply versions.');
    setCompareOpen(true, thread.version);
    clearTimeout(matchTimer);
    generation = ++mapGeneration;
    const oldRate = oldFacts.cfr ? parseFps(oldFacts.fps) : null;
    const newRate = newFacts.cfr ? parseFps(newFacts.fps) : null;
    const oldTime = oldRate && Number.isInteger(thread.start_frame)
      ? frameMid(thread.start_frame, oldRate) : thread.start_s;
    const newTime = newRate && Number.isInteger(moment.start_frame)
      ? frameMid(moment.start_frame, newRate) : moment.start_s;
    rangePlayback = null;
    manualSeek = true;
    el.video.pause();
    await seekPlayer(el.compareVideo, oldTime, navigationCurrent);
    if (!navigationCurrent() || offline || review.media_changed) return;
    await seekPlayer(el.video, newTime, navigationCurrent);
    if (!navigationCurrent() || offline || review.media_changed) return;
    replyEvidenceTime = el.video.currentTime;
    setDisplayedTime(el.video.currentTime);
    el.mapStatus.textContent = replyMomentText(reply, newFacts);
    el.mapCandidates.replaceChildren();
    showStatus('');
    el.players.scrollIntoView({block: 'start'});
  } catch (error) {
    if (navigationCurrent()) showStatus(errorMessage(error));
  } finally {
    openingReplyEvidence = false;
    el.players.closest('main').inert = false;
    renderThreads();
  }
}

function renderThreadDoneToggle() {
  const handledCount = (review.series?.threads ?? []).filter((thread) => thread.done).length;
  el.threadDoneToggle.hidden = handledCount === 0;
  el.threadDoneToggle.textContent = `${showHandledThreads ? 'Hide' : 'Show'} ${handledCount} handled`;
  el.threadDoneToggle.setAttribute('aria-expanded', String(showHandledThreads));
  el.threadDoneList.hidden = !showHandledThreads || handledCount === 0;
}

function renderThreads() {
  const threads = review.series?.threads ?? [];
  const active = threads.filter((thread) => !thread.done);
  const handled = threads.filter((thread) => thread.done);
  el.earlierThreads.hidden = threads.length === 0;
  el.threadEmpty.hidden = threads.length === 0 || active.length > 0;
  el.threadEmpty.textContent = 'All earlier notes handled.';
  renderThreadDoneToggle();
  el.threadList.replaceChildren();
  el.threadDoneList.replaceChildren();
  for (const thread of [...active, ...handled]) {
    const facts = seriesVersion(thread.version);
    const rate = facts.cfr ? parseFps(facts.fps) : null;
    const row = document.createElement('li');
    if (thread.done) row.className = 'done';
    const button = makeButton('', 'thread-row', () => openThread(thread));
    const fields = [
      ['timestamp', `v${thread.version} · ${spanText(thread, rate)}`],
      ['thread-tag', `${thread.kind === 'keep' ? 'Keep' : 'Fix'}${thread.target ? `: ${targetName(thread.target)}` : ''}`],
      ['thread-text', thread.text],
      [`state-pill ${thread.state}`, threadStateLabel(thread.state)],
    ];
    if (thread.request) fields.push(['request-text', requestText(thread.request)]);
    for (const [className, text] of fields) {
      const span = document.createElement('span');
      span.className = className;
      span.textContent = text;
      button.append(span);
    }
    row.append(button);
    if (thread.pin) {
      const spot = document.createElement('p');
      spot.className = 'pin-text';
      spot.textContent = pinText(thread.pin);
      button.append(spot);
    }
    if (thread.reply) {
      const reply = thread.reply;
      const block = document.createElement('div');
      block.className = 'thread-reply';
      for (const [className, text] of [
        ['reply-heading', replyHeading(reply)], ['reply-text', reply.text],
        ['reply-detail', changeText(reply)], ['reply-detail', keepCheckText(reply)],
      ]) {
        if (text === null) continue;
        const line = document.createElement('p');
        line.className = className;
        line.textContent = text;
        block.append(line);
      }
      const momentText = replyMomentText(reply, seriesVersion(reply.version));
      if (momentText !== null) {
        const evidenceButton = makeButton(momentText, 'reply-evidence', () => openReplyEvidence(thread));
        evidenceButton.disabled = replyNavigationBlocked();
        block.append(evidenceButton);
      }
      row.append(block);
    }
    appendQuestions(row, thread.version, thread.id);
    if (thread.done) {
      const done = document.createElement('p');
      done.className = 'send-state done';
      done.textContent = doneText(thread.done);
      row.append(done);
    }
    (thread.done ? el.threadDoneList : el.threadList).append(row);
  }
}

function renderPrevious() {
  const previous = review.previous;
  el.previousBanner.hidden = previous === null;
  if (previous === null) return;
  el.previousMessage.textContent = `This file changed since it was reviewed. ${previous.count} ${previous.count === 1 ? 'comment was' : 'comments were'} left on the earlier version.`;
  el.previousText.textContent = previous.text;
}

function makeButton(text, className, handler) {
  const button = document.createElement('button');
  button.type = 'button';
  button.textContent = text;
  if (className) button.className = className;
  button.addEventListener('click', (event) => {
    event.stopPropagation();
    return handler();
  });
  return button;
}

function updateTasteControls() {
  if (!review?.series?.taste) return;
  for (const card of [...el.tasteList.querySelectorAll('.taste-card'),
    ...el.tasteDecidedList.querySelectorAll('.taste-card')]) {
    const busy = tasteSaving.has(card.dataset.proposal);
    const blocked = busy || offline || switchingVersion || Boolean(review?.media_changed);
    card.setAttribute('aria-busy', String(busy));
    const textarea = card.querySelector('textarea');
    for (const control of card.querySelectorAll('button, textarea')) {
      control.disabled = blocked || (control.dataset.wording === 'true' && !textarea.value.trim());
    }
  }
}

async function goToTasteSource(source) {
  if (offline || review.media_changed || tasteSaving.size > 0 || voiceFixSaving.size > 0) return;
  if (selectedVersion !== source.version) await selectVersion(source.version);
  if (selectedVersion !== source.version || review.media_changed) return;
  if (fps) seekFrame(source.frame);
  else if (source.time_s !== null) seekTime(source.time_s);
}

function renderTaste() {
  const taste = review?.series?.taste;
  el.tasteList.replaceChildren();
  el.tasteDecidedList.replaceChildren();
  el.tasteEmpty.hidden = true;
  el.tasteDecided.hidden = true;
  el.taste.hidden = !review?.series?.project || !taste;
  if (el.taste.hidden) return;
  const items = taste.proposals ?? [];
  // Hide an empty inbox; show no waiting rules only when proposals exist and none is pending.
  el.taste.hidden = !items.length && !taste.error;
  el.tasteCount.textContent = String(pendingCount(items));
  el.tasteError.hidden = taste?.available !== false;
  el.tasteError.textContent = taste?.available === false
    ? taste.error?.message ?? 'The taste rules could not be read.' : '';
  if (el.taste.hidden || taste.available === false) return;
  const {pending, decided} = splitProposals(items);
  el.tasteEmpty.hidden = pending.length !== 0;
  el.tasteDecided.hidden = decided.length === 0;
  el.tasteDecidedCount.textContent = String(decided.length);
  el.tasteDecided.open = tasteDecidedOpen;
  for (const item of [...pending, ...decided]) {
    const card = document.createElement('li');
    card.className = 'taste-card';
    card.dataset.state = item.state;
    card.dataset.proposal = item.id;
    const sentence = document.createElement('p');
    sentence.className = 'taste-sentence';
    sentence.textContent = sentenceText(item);
    card.append(sentence);
    if (item.edited) {
      const original = document.createElement('p');
      original.className = 'taste-wording muted';
      original.textContent = `Your wording. Proposed: ${item.sentence}`;
      card.append(original);
    }
    const meta = document.createElement('p');
    meta.className = 'taste-meta muted';
    meta.textContent = metaText(item);
    const heading = document.createElement('strong');
    heading.className = 'taste-notes-heading';
    heading.textContent = 'From your notes';
    const sources = document.createElement('ul');
    sources.className = 'taste-sources';
    for (const source of sourceRows(item, review.series.versions)) {
      const row = document.createElement('li');
      row.className = 'taste-source';
      const label = document.createElement('p');
      label.className = 'muted';
      label.textContent = source.location ? `${source.label}. ${source.location}` : source.label;
      const quote = document.createElement('p');
      quote.textContent = source.quote;
      row.append(label, quote);
      if (source.canGo) row.append(makeButton('Go to', '', () => goToTasteSource(source)));
      sources.append(row);
    }
    card.append(meta, heading, sources);
    const state = stateText(item);
    if (state) {
      const saved = document.createElement('p');
      saved.className = 'taste-state';
      saved.textContent = state;
      card.append(saved);
    }
    const errorNode = document.createElement('p');
    errorNode.className = 'form-error';
    errorNode.setAttribute('role', 'alert');
    errorNode.textContent = tasteErrors.get(item.id) ?? '';
    card.append(errorNode);
    const actions = document.createElement('div');
    actions.className = 'taste-actions';
    if (tasteDrafts.has(item.id) && item.state === 'pending') {
      const textarea = document.createElement('textarea');
      textarea.rows = 3;
      textarea.maxLength = 280;
      textarea.value = tasteDrafts.get(item.id);
      textarea.setAttribute('aria-label', 'Rule wording');
      textarea.addEventListener('input', () => {
        tasteDrafts.set(item.id, textarea.value);
        updateTasteControls();
      });
      const approve = makeButton('Approve this wording', 'primary', () =>
        saveTasteDecision(item, 'approve', textarea.value));
      approve.dataset.wording = 'true';
      const cancel = makeButton('Cancel', '', () => {
        tasteDrafts.delete(item.id);
        tasteErrors.delete(item.id);
        renderTaste();
      });
      actions.append(approve, cancel);
      card.append(textarea);
    } else {
      for (const {action, label} of tasteActions(item)) {
        const button = makeButton(label, action === 'approve' ? 'primary' : '', () => {
          if (action === 'edit') {
            tasteDrafts.set(item.id, item.sentence);
            renderTaste();
            el.tasteList.querySelector(`[data-proposal="${item.id}"] textarea`)?.focus();
          } else void saveTasteDecision(item, action);
        });
        actions.append(button);
      }
    }
    if (actions.childElementCount) card.append(actions);
    (item.state === 'pending' ? el.tasteList : el.tasteDecidedList).append(card);
  }
  updateTasteControls();
}

async function saveTasteDecision(item, action, sentence) {
  if (offline || review.media_changed || switchingVersion || tasteSaving.has(item.id)
    || voiceFixSaving.size > 0) return;
  tasteSaving.add(item.id);
  tasteErrors.delete(item.id);
  loadVersion += 1;
  updateTasteControls();
  renderVersions();
  updateReplyEvidenceButtons();
  renderSendBar();
  try {
    const result = await api('api/taste', {method: 'POST', body: decisionBody(item, action, sentence)});
    review.series.taste = result.taste;
    tasteDrafts.delete(item.id);
  } catch (error) {
    tasteErrors.set(item.id, errorMessage(error));
  } finally {
    tasteSaving.delete(item.id);
    renderTaste();
    renderVersions();
    updateReplyEvidenceButtons();
    renderSendBar();
  }
}

function updateVoiceFixControls() {
  if (!review?.series?.voice_fixes?.length) return;
  for (const card of el.voiceFixList.querySelectorAll('.voice-fix-card')) {
    const busy = voiceFixSaving.has(card.dataset.fix);
    card.setAttribute('aria-busy', String(busy));
    for (const button of card.querySelectorAll('button')) {
      button.disabled = busy || offline || switchingVersion || Boolean(review?.media_changed);
    }
  }
}

function renderVoiceFixes() {
  const items = review?.series?.voice_fixes ?? [];
  const error = review?.series?.voice_fixes_error?.message ?? '';
  el.voiceFixes.hidden = !review?.series?.project || (!items.length && !error);
  el.voiceFixError.hidden = !error;
  el.voiceFixError.textContent = error;
  const signature = JSON.stringify([items, error, selectedVersion]);
  // Keep the players alive when another part of the review changes during a listen.
  if (signature === voiceFixRendered) {
    updateVoiceFixControls();
    return;
  }
  voiceFixRendered = signature;
  el.voiceFixList.replaceChildren();
  for (const item of items) {
    const card = document.createElement('li');
    card.className = 'taste-card voice-fix-card';
    card.dataset.fix = item.id;
    const sentence = document.createElement('p');
    sentence.className = 'taste-sentence';
    sentence.textContent = voiceSentence(item);
    const source = document.createElement('p');
    source.textContent = voiceSource(item);
    const players = document.createElement('div');
    players.className = 'voice-fix-audio';
    for (const [name, path] of [['Before', item.before_url], ['After', item.after_url]]) {
      const label = document.createElement('label');
      label.textContent = name;
      const audio = document.createElement('audio');
      audio.controls = true;
      audio.preload = 'none';
      audio.src = voiceClipUrl(versionUrl(path, selectedVersion), token);
      audio.setAttribute('aria-label', `${name}, voice fix ${item.id}${item.time ? ` at ${item.time}` : ''}`);
      label.append(audio);
      players.append(label);
    }
    const checks = document.createElement('ul');
    checks.className = 'voice-fix-checks';
    for (const line of item.checks) {
      const entry = document.createElement('li');
      entry.textContent = line;
      checks.append(entry);
    }
    const cost = document.createElement('p');
    cost.textContent = voiceCost(item);
    card.append(sentence, source, players, checks, cost);
    if (item.cost_note) {
      const note = document.createElement('p');
      note.className = 'muted';
      note.textContent = item.cost_note;
      card.append(note);
    }
    const saved = document.createElement('p');
    saved.className = 'taste-state';
    saved.setAttribute('role', 'status');
    saved.textContent = voiceState(item);
    const errorNode = document.createElement('p');
    errorNode.className = 'form-error';
    errorNode.setAttribute('role', 'alert');
    errorNode.textContent = voiceFixErrors.get(item.id) ?? '';
    const actions = document.createElement('div');
    actions.className = 'taste-actions';
    for (const {action, label} of voiceActions(item)) {
      const button = makeButton(label, action === 'approve' ? 'primary' : '',
        () => saveVoiceFixDecision(item, action));
      button.setAttribute('aria-label', `${label}, voice fix ${item.id}${item.time ? ` at ${item.time}` : ''}`);
      actions.append(button);
    }
    card.append(saved, errorNode, actions);
    el.voiceFixList.append(card);
  }
  updateVoiceFixControls();
}

async function saveVoiceFixDecision(item, action) {
  if (offline || review.media_changed || switchingVersion || voiceFixSaving.size > 0
    || tasteSaving.size > 0 || releaseBusy || roundBusy) return;
  const current = review.series.voice_fixes?.find((fix) => fix.id === item.id);
  if (!current || current.generation !== item.generation) return;
  const hadFocus = el.voiceFixList.contains(document.activeElement);
  voiceFixSaving.add(item.id);
  voiceFixErrors.delete(item.id);
  updateVoiceFixControls();
  renderVersions();
  updateReplyEvidenceButtons();
  renderSendBar();
  try {
    const result = await api(versionUrl('api/voice-fixes', selectedVersion),
      {method: 'POST', body: voiceDecisionBody(item, action)});
    review.series.voice_fixes = result.voice_fixes;
  } catch (error) {
    voiceFixErrors.set(item.id, errorMessage(error));
  } finally {
    voiceFixSaving.delete(item.id);
    voiceFixRendered = null;
    renderVoiceFixes();
    renderVersions();
    updateReplyEvidenceButtons();
    renderSendBar();
    if (hadFocus) {
      const card = [...el.voiceFixList.querySelectorAll('.voice-fix-card')]
        .find((node) => node.dataset.fix === item.id);
      card?.querySelectorAll('button')[0]?.focus();
    }
  }
}

function renderRemoved() {
  updateFindingControls();
  el.removed.hidden = !review?.series?.project;
  const ranges = removed.version === selectedVersion ? (removed.ranges ?? []) : [];
  el.removedCount.textContent = String(ranges.length);
  el.removedList.replaceChildren();
  const visible = visibleRemovedRanges(ranges, el.showPauses.checked);
  el.removedEmpty.hidden = visible.length !== 0;
  el.removedEmpty.textContent = ranges.length ? 'Show pauses to see removed pauses.'
    : 'No removed parts to show.';
  for (const range of visible) {
    const row = document.createElement('li');
    row.className = 'removed-row';
    const heading = document.createElement('div');
    heading.className = 'removed-heading';
    const time = document.createElement('span');
    time.className = 'timestamp';
    time.textContent = fps ? frameTimeText(range.at_frame, fps) : secondsText(range.at_s);
    const kind = document.createElement('span');
    kind.textContent = removedKindName(range.kind);
    heading.append(time, kind);
    const text = document.createElement('p');
    text.className = 'removed-text';
    text.textContent = range.text ?? 'Removed audio';
    const actions = document.createElement('div');
    actions.className = 'removed-actions';
    const go = makeButton('Go to', '', () => fps ? seekFrame(range.at_frame) : seekTime(range.at_s));
    go.disabled = review.media_changed;
    const requested = rangeRequested(range, review.comments);
    const ask = makeButton(requested ? 'Requested' : 'Ask for it back', '', () => restoreRange(range));
    ask.disabled = requested || review.media_changed
      || restorePending.has(`${selectedVersion}:${range.id}`);
    actions.append(go, ask);
    row.append(heading, text, actions);
    el.removedList.append(row);
  }
}

function findingKey(finding) {
  return `${selectedVersion}:${review.media.sha256}:${finding.id}`;
}

function isFindingAdded(finding) {
  const id = addedFindings.get(findingKey(finding));
  return (id !== undefined && review.comments.some((comment) => comment.id === id))
    || findingAdded(finding, review.comments, review.media.duration_s);
}

function findingsBlocked() {
  return !review || offline || switchingVersion || openingReplyEvidence || composeBusy
    || roundBusy || releaseBusy || answerBusy || Boolean(editState?.busy)
    || activeWrites > 0 || restorePending.size > 0 || Boolean(review.media_changed);
}

function updateFindingControls() {
  const blocked = findingsBlocked();
  for (const {button, finding, add} of findingControls) {
    const added = Boolean(add && isFindingAdded(finding));
    if (add) button.textContent = added ? 'Added' : 'Add as my note';
    button.disabled = blocked || added;
  }
}

function seekFinding(finding) {
  if (findingsBlocked()) return;
  if (fps) seekFrame(finding.start_frame);
  else seekTime(finding.start_s);
}

function findingLabel(kind) {
  if (kind === 'join_listen') return 'Listen to this join';
  if (kind === 'behind_hidden') return 'Hidden behind speaker';
  if (kind === 'caption_contrast') return 'Hard to read';
  return kind === 'layer_check' ? 'Layer check' : findingKindLabel(kind);
}

function renderFindings() {
  const findings = review?.findings;
  el.findings.hidden = !findings?.available;
  const message = findings?.error ? "The agent's notes could not be read."
    : !findings?.available && findings?.stale?.length
      ? "The agent's notes are for an earlier render of this version." : '';
  el.findingsStatus.textContent = message;
  el.findingsStatus.hidden = !message;
  const items = findings?.available ? findings.items : [];
  el.findingsCount.textContent = String(items.length);
  el.findingsList.replaceChildren();
  findingControls = findingControls.filter(({add}) => add === undefined);
  for (const finding of items) {
    const row = document.createElement('li');
    row.className = 'finding-row';
    const heading = document.createElement('div');
    heading.className = 'finding-heading';
    const time = document.createElement('span');
    time.className = 'timestamp';
    time.textContent = spanText(finding, fps);
    const kind = document.createElement('span');
    kind.textContent = findingLabel(finding.kind);
    const severity = document.createElement('span');
    severity.textContent = `Severity: ${finding.severity}`;
    const source = document.createElement('span');
    source.textContent = findingSourceLabel(finding);
    heading.append(time, kind, severity, source);
    if (finding.kind === 'layer_check') {
      const pass = document.createElement('span');
      pass.textContent = finding.pass;
      heading.append(pass);
    }
    const reason = document.createElement('p');
    reason.className = 'finding-text';
    reason.textContent = finding.reason;
    const fix = document.createElement('p');
    fix.className = 'finding-fix';
    fix.textContent = `Suggested fix: ${finding.fix}`;
    row.append(heading, reason, fix);
    const evidenceText = findingEvidenceText(finding.evidence);
    if (evidenceText) {
      const evidence = document.createElement('p');
      evidence.className = 'finding-evidence';
      evidence.textContent = evidenceText;
      row.append(evidence);
    }
    const actions = document.createElement('div');
    actions.className = 'finding-actions';
    const listen = finding.kind === 'join_listen';
    const go = makeButton(listen ? 'Listen' : 'Go to', '', () => {
      if (findingsBlocked()) return;
      if (listen) playRange({...finding, id: null});
      else seekFinding(finding);
    });
    const add = makeButton('Add as my note', '', () => addFinding(finding));
    findingControls.push({button: go, finding, add: false}, {button: add, finding, add: true});
    actions.append(go, add);
    row.append(actions);
    el.findingsList.append(row);
  }
  const skipped = (findings?.layer_checks ?? []).flatMap((layer) =>
    (layer.skipped ?? []).map((check) => `${layer.path}: ${check.pass} (${check.reason})`));
  if (skipped.length) {
    if (!layerChecksSummary) {
      layerChecksSummary = document.createElement('p');
      layerChecksSummary.className = 'finding-evidence';
      // Engineering detail stays inside the closed findings fold.
      el.findings.append(layerChecksSummary);
    }
    layerChecksSummary.textContent = `Some layer checks did not run: ${skipped.join('; ')}.`;
  } else {
    layerChecksSummary?.remove();
    layerChecksSummary = null;
  }
  const layerStale = findings?.layer_stale ?? [];
  if (layerStale.length) {
    if (!layerStaleSummary) {
      layerStaleSummary = document.createElement('p');
      layerStaleSummary.className = 'finding-evidence';
      el.findings.append(layerStaleSummary);
    }
    layerStaleSummary.textContent = `Layer check receipts do not match this render: ${layerStale.join(', ')}.`;
  } else {
    layerStaleSummary?.remove();
    layerStaleSummary = null;
  }
  updateFindingControls();
}

async function addFinding(finding) {
  if (findingsBlocked() || isFindingAdded(finding)) return;
  const version = selectedVersion;
  const key = findingKey(finding);
  const body = findingNoteBody(finding, review.media.cfr, review.media.duration_s);
  composeBusy = true;
  updateComposeSubmit();
  renderVersions();
  renderSendBar();
  try {
    const created = await api(versionUrl('api/comments', version), {method: 'POST', body});
    addedFindings.set(key, created.id);
    // Keep the saved draft visible even if the subsequent refresh cannot reconnect.
    review.comments.push(created);
    selectedId = created.id;
    renderHeader();
    renderComments();
    renderMarkers();
    renderFindings();
    await loadReview(version);
  } catch (error) {
    showStatus(errorMessage(error));
  } finally {
    composeBusy = false;
    updateComposeSubmit();
    renderVersions();
    renderSendBar();
  }
}

async function restoreRange(range) {
  const version = selectedVersion;
  const key = `${version}:${range.id}`;
  if (restorePending.has(key) || rangeRequested(range, review.comments)) return;
  restorePending.add(key);
  renderRemoved();
  try {
    await api(versionUrl('api/restore', version), {method: 'POST', body: {range: range.id}});
    if (version === selectedVersion) await loadReview(version);
  } catch (error) {
    showStatus(errorMessage(error));
  } finally {
    restorePending.delete(key);
    renderRemoved();
  }
}

function appendQuestions(row, version, id) {
  for (const question of questionsForComment(review.series?.questions, version, id)) {
    const card = document.createElement('section');
    card.className = 'question-card';
    card.setAttribute('aria-label', 'Question');
    card.addEventListener('click', (event) => event.stopPropagation());
    const label = document.createElement('strong');
    label.textContent = 'Question';
    const text = document.createElement('p');
    text.textContent = question.question;
    card.append(label, text);
    if (question.state === 'answered') {
      const saved = document.createElement('p');
      saved.className = 'question-answered';
      saved.textContent = 'Answered; this goes with your next notes.';
      card.append(saved);
    } else {
      const key = `${question.batch}:${question.comment_version}:${id}`;
      const choices = document.createElement('div');
      choices.className = 'question-options';
      const textarea = document.createElement('textarea');
      textarea.rows = 2;
      textarea.maxLength = 2000;
      textarea.value = questionDrafts.get(key) ?? '';
      textarea.setAttribute('aria-label', 'Your answer');
      textarea.placeholder = 'Your answer';
      const errorNode = document.createElement('p');
      errorNode.className = 'form-error';
      errorNode.setAttribute('role', 'alert');
      const submit = makeButton('Answer', 'primary', () =>
        saveAnswer(question, textarea.value, null, card, errorNode, key));
      submit.disabled = answerBusy || review.media_changed || !textarea.value.trim();
      textarea.disabled = answerBusy || review.media_changed;
      textarea.addEventListener('input', () => {
        questionDrafts.set(key, textarea.value);
        submit.disabled = answerBusy || review.media_changed || !textarea.value.trim();
      });
      for (const option of question.options) {
        const button = makeButton(option.label, '', () =>
          saveAnswer(question, null, option.value, card, errorNode, key));
        button.disabled = answerBusy || review.media_changed;
        choices.append(button);
      }
      const actions = document.createElement('div');
      actions.className = 'form-actions';
      actions.append(submit);
      card.append(choices, textarea, errorNode, actions);
    }
    row.append(card);
  }
}

async function saveAnswer(question, answer, option, card, errorNode, key) {
  if (answerBusy || roundBusy || switchingVersion) return;
  answerBusy = true;
  const controls = [...card.querySelectorAll('button, textarea')]
    .map((control) => ({control, disabled: control.disabled}));
  controls.forEach(({control}) => { control.disabled = true; });
  renderSendBar();
  renderVersions();
  let saved = false;
  try {
    await api(versionUrl('api/questions/answer', selectedVersion),
      {method: 'POST', body: questionAnswerBody(question, answer, option)});
    questionDrafts.delete(key);
    saved = true;
    await loadReview();
  } catch (error) {
    errorNode.textContent = errorMessage(error);
  } finally {
    answerBusy = false;
    controls.forEach(({control, disabled}) => { control.disabled = disabled; });
    if (saved) {
      renderComments();
      renderThreads();
    }
    renderSendBar();
    renderVersions();
  }
}

function unsentFixCount() {
  const sent = new Set((review?.decision?.notes_sent?.comments ?? [])
    .map((item) => `${item.id} ${item.revision}`));
  return (review?.comments ?? []).filter((item) => noteSendable(item) && item.kind === 'fix'
    && !sent.has(`${item.id} ${item.updated_at}`)).length;
}

function draftOpen() {
  return !el.compose.hidden || Boolean(editState);
}

function renderDecision() {
  const decision = review?.decision;
  el.fileDecision.hidden = !decision;
  if (!decision) return;
  const cover = Boolean(review.cover);
  if ($('stay-label')) $('stay-label').hidden = !reviewListToken && !parentReview;
  const approved = Boolean(decision.approved);
  const scrapped = Boolean(decision.scrapped);
  el.fileDecision.classList.toggle('approved', approved);
  el.fileDecision.classList.toggle('scrapped', scrapped);
  const blocked = offline || decisionBusy || Boolean(review.media_changed) || composeBusy
    || draftOpen();
  el.fileApprove.hidden = approved || scrapped;
  el.fileApprove.disabled = blocked;
  if (coverMixer && !coverMixer.ready()) el.fileApprove.disabled = true;
  el.fileApprove.textContent = cover ? 'Approve this cover' : 'Approve this video';
  el.fileScrap.hidden = scrapped;
  el.fileScrap.disabled = blocked;
  el.fileScrap.textContent = cover ? 'Scrap this cover' : 'Scrap';
  el.fileUndo.hidden = !approved;
  el.fileUndo.disabled = blocked;
  el.fileUndo.textContent = cover ? 'Undo cover approval' : 'Undo approval';
  el.fileUnscrap.hidden = !scrapped;
  el.fileUnscrap.disabled = blocked;
  el.fileUnscrap.textContent = cover ? 'Undo cover scrap' : 'Undo scrap';
  el.fileSend.disabled = blocked || unsentFixCount() === 0;
  if (nextVideoTimer === null) el.fileDecisionStatus.textContent = fileDecisionText(decision, cover);
  const choice = decision.approved?.cover_choice;
  if (choice) {
    el.fileDecisionStatus.textContent = `Approved: ${choice.look_label} with “${choice.lines.join(' / ')}”`;
  }
}

function readListToken() {
  const handed = listTokenFrom(location.hash);
  if (handed) {
    // Keep the list token out of a link copied from the address bar.
    try { history.replaceState(null, '', location.pathname + location.search); } catch { /* Kept in memory. */ }
  }
  try {
    if (handed) sessionStorage.setItem('yap-review-list', handed);
    return handed ?? sessionStorage.getItem('yap-review-list');
  } catch {
    return handed;
  }
}

function currentVideoNumber() {
  const match = String(location.pathname ?? '').match(/\/v\/([1-9][0-9]*)\/$/);
  return match ? Number(match[1]) : null;
}

function allVideosUrl() {
  const current = currentVideoNumber();
  if (!reviewListToken || current === null) return null;
  return `../../?t=${encodeURIComponent(reviewListToken)}#from=${current}`;
}

function renderAllVideos() {
  if (!el.allVideos) return;
  const href = allVideosUrl();
  el.allVideos.hidden = !href;
  el.allVideos.textContent = parentReview ? 'All projects' : review?.cover ? 'Back to list' : 'All videos';
  if (href) el.allVideos.href = href;
  else el.allVideos.removeAttribute?.('href');
}

function saveDraftForReturn() {
  if (!review) return;
  const editing = el.compose.hidden && Boolean(editState);
  if (el.compose.hidden && !editing) return;
  const text = editing ? editState.textarea.value : el.composeText.value;
  if (!text.trim()) return;
  const draft = {
    sha256: review.media.sha256,
    version: selectedVersion,
    mode: editing ? 'edit' : 'compose',
    text,
    kind: editing ? editState.comment.kind : composeKind,
    target: editing ? (editState.comment.target ?? null) : composeTarget,
    pin: editing ? (editState.pin ?? null) : composePin,
    selection: review.cover ? null : selection,
    spelling: editing
      ? {from: editState.spelling.wrong.value, to: editState.spelling.right.value}
      : {from: el.spellingFrom.value, to: el.spellingTo.value},
    ...(review.cover ? {} : fps ? {frame: currentFrame()} : {time: displayedTime}),
    ...(editing ? {commentId: editState.id, pinTouched: Boolean(editState.pinTouched)} : {}),
  };
  try { sessionStorage.setItem(draftKey, JSON.stringify(draft)); } catch { /* Best effort without storage. */ }
}

function restoreDraft() {
  if (!review || notesLocked() || review.media_changed) return;
  let saved = null;
  try {
    saved = sessionStorage.getItem(draftKey);
    if (saved !== null) sessionStorage.removeItem(draftKey);
  } catch {
    return;
  }
  if (!saved || !saved.trim() || draftOpen()) return;
  // Earlier sessions stored plain text only; keep restoring it as a compose note.
  if (!saved.trimStart().startsWith('{')) {
    openCompose({focus: false});
    if (el.compose.hidden) return;
    el.composeText.value = saved;
    updateComposeSubmit();
    return;
  }
  let draft;
  try { draft = JSON.parse(saved); } catch { return; }
  if (!draft || typeof draft !== 'object' || Array.isArray(draft)) return;
  if (draft.sha256 !== review.media.sha256 || draft.version !== selectedVersion) return;
  if (typeof draft.text !== 'string' || !draft.text.trim()) return;
  if (draft.mode !== 'compose' && draft.mode !== 'edit') return;
  const restorePin = (raw) => {
    if (!raw || typeof raw !== 'object') return null;
    if (!Number.isFinite(raw.x) || !Number.isFinite(raw.y)
      || raw.x < 0 || raw.x > 1 || raw.y < 0 || raw.y > 1) return null;
    const next = {x: raw.x, y: raw.y};
    if (Number.isInteger(raw.frame) && raw.frame >= 0) next.frame = raw.frame;
    if (Number.isFinite(raw.time_s) && raw.time_s >= 0) next.time_s = raw.time_s;
    return next;
  };
  const restoreSelection = (raw) => {
    if (review.cover || !raw || typeof raw !== 'object') return null;
    const next = {};
    if (fps) {
      const max = lastFrame();
      if (Number.isInteger(raw.inFrame) && raw.inFrame >= 0) next.inFrame = Math.min(max, raw.inFrame);
      if (Number.isInteger(raw.outFrame) && raw.outFrame >= 0) next.outFrame = Math.min(max, raw.outFrame);
    } else {
      const max = duration() ?? Infinity;
      if (Number.isFinite(raw.inTime) && raw.inTime >= 0) next.inTime = Math.min(max, raw.inTime);
      if (Number.isFinite(raw.outTime) && raw.outTime >= 0) next.outTime = Math.min(max, raw.outTime);
    }
    return Object.keys(next).length ? next : null;
  };
  const restorePlayhead = () => {
    if (review.cover) return;
    if (fps) {
      if (!Number.isInteger(draft.frame) || draft.frame < 0) return;
      seekFrame(draft.frame);
    } else {
      if (!Number.isFinite(draft.time) || draft.time < 0) return;
      seekTime(draft.time);
    }
    if (!playerMetadataLoaded) playerResumeTime = displayedTime;
  };
  const pin = restorePin(draft.pin);
  const restoredSelection = restoreSelection(draft.selection);
  if (draft.mode === 'edit') {
    const comment = typeof draft.commentId === 'string'
      ? review.comments.find((item) => item.id === draft.commentId) : null;
    const locked = !comment || Boolean(comment.done)
      || ['sending', 'sent'].includes(comment.send?.state) || comment.request?.type === 'caption_fix';
    const row = locked ? null : el.list.querySelector(`[data-comment-id="${comment.id}"]`);
    if (row) {
      openEdit(comment, row);
      if (!editState) return;
      editState.textarea.value = draft.text;
      editState.textarea.setSelectionRange?.(draft.text.length, draft.text.length);
      if (typeof draft.spelling?.from === 'string') editState.spelling.wrong.value = draft.spelling.from;
      if (typeof draft.spelling?.to === 'string') editState.spelling.right.value = draft.spelling.to;
      const required = Boolean(editState.spelling.wrong.value.trim() || editState.spelling.right.value.trim());
      editState.spelling.wrong.required = required;
      editState.spelling.right.required = required;
      if ('pin' in draft) editState.pin = pin;
      editState.pinTouched = Boolean(draft.pinTouched);
      if ('selection' in draft) selection = comment.request?.type === 'cut' ? null : restoredSelection;
      restorePlayhead();
      renderSelection();
      renderPin();
      return;
    }
  }
  // Compose drafts, and edits whose comment vanished or locked, keep the typed context in compose.
  openCompose({focus: false});
  if (el.compose.hidden) return;
  setComposeKind(draft.kind === 'keep' ? 'keep' : 'fix');
  setComposeTarget(typeof draft.target === 'string' && Object.hasOwn(TARGET_NAMES, draft.target)
    ? draft.target : null);
  composePin = pin;
  selection = restoredSelection;
  el.spellingFrom.value = typeof draft.spelling?.from === 'string' ? draft.spelling.from : '';
  el.spellingTo.value = typeof draft.spelling?.to === 'string' ? draft.spelling.to : '';
  el.composeText.value = draft.text;
  restorePlayhead();
  updateComposeSpelling();
  renderSelection();
  renderPin();
  updateComposeSubmit();
}

function hasDraft() {
  const hook = currentStep === 'Hook' && $('text-hook-text');
  return draftOpen() || (hook && hook.value !== hook.defaultValue)
    || Boolean($('hook-note')?.value?.trim() || el.rangeNote?.value?.trim());
}

function firstStep(project) {
  return Object.keys(project.steps).find((key) => project.steps[key].state === 'open') ?? null;
}

function collapseSingle(fresh) {
  const {decision, cover} = fresh;
  if (!decision || decision.unsent_fixes || draftOpen()
      || !(decision.approved || decision.scrapped || decision.notes_sent?.fixes)) return;
  const nav = $('project-steps');
  const line = document.createElement('div');
  line.className = 'project-step done';
  const label = document.createElement('span');
  label.textContent = `${cover ? 'Cover' : 'Video'}: ${fileDecisionText(decision, Boolean(cover))}`;
  line.append(label, makeButton('Change', '', () => {
    nav.hidden = true;
    $('workspace').hidden = false;
    renderPin();
  }));
  nav.replaceChildren(line);
  nav.hidden = false;
  $('workspace').hidden = true;
}

function renderProject() {
  const {project, text_hook: plan, decision} = parentReview;
  const nav = $('project-steps');
  const editor = $('hook-editor');
  const covers = $('project-covers');
  nav.hidden = false;
  nav.replaceChildren();
  for (const [name, step] of Object.entries(project.steps)) {
    const row = document.createElement('div');
    const done = step.state !== 'open';
    row.className = done ? 'project-step done' : 'project-step';
    const label = document.createElement('span');
    label.textContent = done ? `${name}: ${step.label}` : name === 'Hook' ? 'Text hook' : name;
    row.append(label);
    if (name === currentStep) row.setAttribute('aria-current', 'step');
    else {
      const button = makeButton(done ? 'Change' : 'Review', '', () => showStep(name));
      button.setAttribute('aria-label', `${button.textContent} ${name}`);
      row.append(button);
    }
    nav.append(row);
  }
  el.name.textContent = project.title;
  el.reviewHeading.hidden = true;
  $('workspace').hidden = !currentStep || currentStep === 'Hook';
  editor.hidden = currentStep !== 'Hook';
  covers.hidden = currentStep !== 'Cover';
  if ($('workspace').hidden) el.video.pause();
  $('project-progress').textContent = currentStep ? '' : 'All done here.';
  if (!editor.hidden) {
    const saved = decision.text_hook;
    const displayed = saved?.state === 'approved'
      ? {...plan, chosen: saved.text, source: saved.source} : plan;
    renderTextHook(editor, displayed, saveHook, offline || parentReview.media_changed, true);
  } else editor.replaceChildren();
  covers.replaceChildren();
  if (!covers.hidden) {
    const frame = document.createElement('img');
    frame.src = versionUrl('api/thumbnail', null, pageToken);
    frame.width = 112;
    frame.height = 63;
    frame.alt = 'Frame from the video';
    const title = document.createElement('h2');
    title.textContent = `Cover for ${project.title}`;
    covers.append(frame, title);
    project.options.forEach((option, index) => {
      const button = makeButton(`Option ${index + 1}`, '', () => showStep('Cover', index));
      button.setAttribute('aria-pressed', String(option.token === token));
      const thumb = document.createElement('img');
      thumb.alt = '';
      thumb.width = 54;
      thumb.height = 96;
      thumb.src = versionUrl(`../${option.number}/api/thumbnail`, null, option.token);
      button.prepend(thumb);
      covers.append(button);
    });
  }
}

async function showStep(step, index = (parentReview.project.steps.Cover?.option ?? 1) - 1) {
  if (hasDraft() || decisionBusy || activeWrites || composeBusy) {
    showStatus('Finish your note or current action first.');
    return;
  }
  cancelNextVideo();
  const generation = ++loadVersion;
  const option = step === 'Cover' ? parentReview.project.options[index] : null;
  const prefix = option ? `../${option.number}/` : '';
  const nextToken = option?.token ?? pageToken;
  try {
    const fresh = option ? await request(prefix + 'api/review', {}, nextToken) : parentReview;
    if (generation !== loadVersion || hasDraft() || activeWrites || decisionBusy || composeBusy) return;
    currentStep = step;
    $('stay-here').checked = false;
    mediaPrefix = prefix;
    token = nextToken;
    if (review !== fresh) {
      el.video.pause();
      await loadReview(fresh.series?.current ?? null, fresh);
    }
    renderProject();
    $('project-steps').scrollIntoView({block: 'start'});
  } catch (error) {
    showStatus(errorMessage(error));
  }
}

async function saveHook(body) {
  if (decisionBusy || offline || draftOpen()) throw new Error('Finish the current action first.');
  cancelNextVideo();
  decisionBusy = true;
  try {
    parentReview = await api('api/text-hook', {method: 'POST',
      body: {...body, plan_sha256: parentReview.project.plan_sha256}});
    $('hook-note').value = '';
    $('text-hook-text').defaultValue = $('text-hook-text').value;
  } finally {
    decisionBusy = false;
  }
  if (parentReview.decision.unsent_fixes) {
    await showStep('Video');
    showStatus('Send your video notes to continue.');
  } else await openNextVideo(parentReview);
}

function cancelNextVideo() {
  nextVideoRequest += 1;
  if (nextVideoTimer === null) return;
  clearTimeout(nextVideoTimer);
  nextVideoTimer = null;
  if (review?.decision) {
    el.fileDecisionStatus.textContent = fileDecisionText(review.decision, Boolean(review.cover));
  }
}

async function openNextVideo(updated = null) {
  if (hasDraft() || $('stay-here')?.checked || (updated ?? review)?.decision?.unsent_fixes) return;
  const current = currentVideoNumber();
  if (parentReview) {
    const pending = ++nextVideoRequest;
    const fresh = updated ?? await request('api/review', {}, pageToken);
    if (pending !== nextVideoRequest || hasDraft() || $('stay-here')?.checked || offline) return;
    if (!fresh.project) return;
    parentReview = fresh;
    const next = firstStep(fresh.project);
    await showStep(next);
    if (next || currentStep !== null || hasDraft()) return;
  }
  if (!reviewListToken || current === null) return;
  const requestId = ++nextVideoRequest;
  let listing;
  try {
    const response = await fetch('../../api/list', {headers: {'X-Yap-Token': reviewListToken}});
    if (!response.ok) return;
    listing = await response.json();
  } catch {
    return;
  }
  // Undo, or a note opened while the list loaded, keeps the reviewer here.
  if (requestId !== nextVideoRequest || hasDraft() || $('stay-here')?.checked) return;
  const next = nextUndecided(listing.videos.filter((item) => !item.cover_for), current);
  const target = `../../${next ? next.url : listing.list}`;
  const opening = next ? `Opening ${next.name}…` : `${allDecidedText(listing.videos)} Opening the list…`;
  const cover = Boolean(review.cover);
  if (parentReview) $('project-progress').textContent = next ? opening : 'All done here. Opening the list…';
  el.fileDecisionStatus.textContent = `${fileDecisionText(review.decision, cover)} ${opening}`;
  nextVideoTimer = setTimeout(() => {
    nextVideoTimer = null;
    if (requestId !== nextVideoRequest || hasDraft() || $('stay-here')?.checked) {
      el.fileDecisionStatus.textContent = fileDecisionText(review.decision, cover);
      return;
    }
    location.assign(target);
  }, NEXT_VIDEO_DELAY_MS);
}

async function decideFile(action) {
  if (!review?.decision || decisionBusy || offline || review.media_changed || draftOpen()) return;
  if (action === 'approve' && coverMixer && !coverMixer.ready()) return;
  cancelNextVideo();
  decisionBusy = true;
  coverMixer?.freeze(true);
  renderDecision();
  let decided = false;
  try {
    const path = action === 'send' ? 'api/rounds'
      : action === 'scrap' || action === 'unscrap' ? 'api/scrap' : 'api/approve';
    const undo = action === 'undo' || action === 'unscrap';
    const body = action === 'approve' && coverMixer ? {cover_choice: coverMixer.choice()} : {};
    const result = await api(path, undo ? {method: 'DELETE'} : {method: 'POST', body});
    review.decision = result.decision;
    if (review.cover?.parts) review.cover.parts.chosen = result.decision.approved?.cover_choice ?? null;
    if (result.decision.approved?.cover_choice) {
      await coverMixer?.show(result.decision.approved.cover_choice);
    }
    decided = !undo;
    showStatus('');
  } catch (error) {
    showStatus(errorMessage(error));
  } finally {
    decisionBusy = false;
    coverMixer?.freeze(offline);
    renderDecision();
  }
  try {
    if (parentReview && (!decided || $('stay-here').checked)) {
      const fresh = await request('api/review', {}, pageToken);
      if (fresh.project && !hasDraft() && currentStep !== 'Hook') {
        parentReview = fresh;
        renderProject();
      }
    } else if (decided) await openNextVideo();
  } catch (error) {
    showStatus(errorMessage(error));
  }
}

function renderSendBar() {
  renderDecision();
  updateReplyEvidenceButtons();
  updateFindingControls();
  const series = review?.series;
  el.sendBar.hidden = !series?.project;
  if (!series?.project) return;
  el.draftCount.textContent = draftNotesText(review.comments, series.questions);
  const sendBlocked = hasAskConflict();
  el.sendNotes.disabled = offline || releaseBusy || roundBusy || answerBusy || composeBusy
    || Boolean(editState) || switchingVersion || tasteSaving.size > 0 || voiceFixSaving.size > 0
    || askSaving.size > 0 || sendBlocked || review.media_changed
    || (!(review.comments ?? []).some((item) => noteSendable(item) && item.send?.state === 'draft')
      && !series.questions?.some((item) => item.state === 'answered'))
    || series.rounds.some((item) => item.version === selectedVersion && item.status === 'sending');
  if (el.sendBlocked) {
    el.sendBlocked.hidden = !sendBlocked;
    el.sendBlocked.textContent = sendBlocked ? 'Settle the answer from another device first.' : '';
  }
  el.roundList.replaceChildren();
  for (const round of series.rounds) {
    const row = document.createElement('div');
    row.className = `round-row ${round.status}`;
    const text = document.createElement('span');
    text.textContent = `${round.version === selectedVersion ? '' : `Version ${round.version}: `}${roundStatusText(round)}`;
    row.append(text);
    if (round.status === 'failed') {
      const retry = makeButton('Try again', '', () => submitRound(round));
      retry.disabled = offline || releaseBusy || roundBusy || answerBusy || switchingVersion
        || composeBusy || Boolean(editState)
        || (review.media_changed && round.version === selectedVersion);
      row.append(retry);
    }
    el.roundList.append(row);
  }
  const next = sendNextText(series, review.home);
  if (el.sendNext) {
    el.sendNext.hidden = !next;
    if (next) {
      el.sendNext.className = `send-next ${next.state}`;
      el.sendNext.textContent = next.text;
    }
  }
}

async function submitRound(round = null) {
  if (offline || releaseBusy || roundBusy || answerBusy || composeBusy || editState || switchingVersion
    || askSaving.size > 0 || (!round && hasAskConflict()) || !review?.series?.project) return;
  roundBusy = true;
  renderSendBar();
  renderVersions();
  const version = round?.version ?? selectedVersion;
  const route = round ? `api/rounds/${encodeURIComponent(round.id)}/retry` : 'api/rounds';
  try {
    await api(versionUrl(route, version), {method: 'POST', body: {}});
    await loadReview();
    if (review.project && version === review.series.newest) await openNextVideo();
  } catch (error) {
    showStatus(errorMessage(error));
  } finally {
    roundBusy = false;
    renderSendBar();
    renderVersions();
  }
}

function commentOnMapItem(item) {
  if (!review || replyNavigationBlocked() || activeWrites || cutBusy) return;
  seekTime(item.start);
  if (!el.compose.hidden || editState) return;
  clearSelection();
  composePin = null;
  openCompose();
  setComposeTarget(item.target);
  el.composeText.value = `"${item.label}" `;
  updateComposeSubmit();
  el.composeText.focus();
}

function renderVideoMap(lanes = [], status = '') {
  el.videoMapLanes.replaceChildren();
  const count = lanes.reduce((total, lane) => total + lane.items.length, 0);
  el.videoMapToggle.textContent = status || `Video map · ${count} ${count === 1 ? 'item' : 'items'}`;
  for (const [index, lane] of lanes.entries()) {
    const row = document.createElement('div');
    row.className = 'video-map-row';
    row.dataset.lane = String(index);
    row.dataset.optionalEmpty = String(lane.items.length === 0
      && !['Story', 'Captions'].includes(lane.name));
    const name = document.createElement('span');
    name.className = 'video-map-name';
    name.textContent = lane.name;
    const track = document.createElement('div');
    track.className = 'video-map-track';
    track.setAttribute('role', 'group');
    track.setAttribute('aria-label', lane.name);
    const ranges = assignLanes(lane.items);
    const rows = ranges.reduce((count, item) => Math.max(count, item.lane + 1), 1);
    track.style.setProperty('--rows', String(rows));
    if (!ranges.length) {
      const empty = document.createElement('span');
      empty.className = 'video-map-empty';
      empty.textContent = 'No items';
      track.append(empty);
    }
    for (const item of ranges) {
      const {left, width} = mapBlockPosition(item, duration());
      const block = makeButton('', 'video-map-block', () => commentOnMapItem(item));
      const label = document.createElement('span');
      label.className = 'video-map-label';
      label.textContent = item.label;
      const time = document.createElement('span');
      time.className = 'video-map-time';
      time.textContent = secondsText(item.start);
      block.append(time, label);
      if (item.start === item.end) block.classList.add('video-map-point');
      const description = `${lane.name}: ${item.label}, ${secondsText(item.start)} to ${secondsText(item.end)}. Comment on ${targetName(item.target)}.`;
      block.setAttribute('aria-label', description);
      block.title = description;
      block.style.setProperty('--start', `${left}%`);
      block.style.setProperty('--width', `${width}%`);
      block.style.setProperty('--row', String(item.lane));
      track.append(block);
    }
    row.append(name, track);
    el.videoMapLanes.append(row);
  }
}

function renderMarkers() {
  el.markers.replaceChildren();
  el.ranges.replaceChildren();
  el.findingMarkers.replaceChildren();
  findingControls = findingControls.filter(({add}) => add !== undefined);
  el.scrubber.style.setProperty('--finding-height', '0px');
  const length = duration();
  if (length === null) {
    el.scrubber.style.setProperty('--lane-height', '0px');
    return;
  }
  const shown = sortComments(showDone ? review.comments : openComments());
  for (const comment of shown) {
    if (comment.end_frame !== null || comment.end_s !== null) continue;
    const time = fps && comment.start_frame !== null
      ? frameMid(comment.start_frame, fps) : comment.start_s;
    const folded = !isOpenComment(comment);
    const kindClass = comment.ask ? 'ask' : comment.kind;
    const marker = makeButton('', `marker ${kindClass}${folded ? ' done' : ''}`,
      () => seekComment(comment));
    marker.setAttribute('aria-label', comment.ask
      ? `${spanText(comment, fps)} Question from ${agentName()}: ${comment.text}`
      : `${spanText(comment, fps)} ${comment.kind}: ${comment.text}`);
    marker.title = comment.ask
      ? `${spanText(comment, fps)} · From ${agentName()}`
      : `${spanText(comment, fps)} · ${comment.kind}`;
    marker.style.setProperty('--position', `${Math.max(0, Math.min(100, time / length * 100))}%`);
    marker.addEventListener('pointerdown', (event) => event.stopPropagation());
    el.markers.append(marker);
  }
  const ranges = shown.filter((comment) =>
    comment.end_frame !== null || comment.end_s !== null).map((comment) => ({
    comment,
    start: fps && comment.start_frame !== null
      ? frameStart(comment.start_frame, fps) : comment.start_s,
    end: fps && comment.end_frame !== null
      ? frameStart(comment.end_frame, fps) : comment.end_s,
  }));
  const placed = assignLanes(ranges);
  const count = placed.reduce((highest, range) => Math.max(highest, range.lane + 1), 0);
  el.scrubber.style.setProperty('--lane-height', `${count * 15}px`);
  for (const range of placed) {
    const {comment} = range;
    const folded = !isOpenComment(comment);
    const kindClass = comment.ask ? 'ask' : comment.kind;
    const bar = makeButton('', `range-bar ${kindClass}${folded ? ' done' : ''}`,
      () => seekComment(comment));
    bar.setAttribute('aria-label', comment.ask
      ? `${spanText(comment, fps)} Question from ${agentName()}: ${comment.text}`
      : `${spanText(comment, fps)} ${comment.kind}: ${comment.text}`);
    bar.title = comment.ask
      ? `${spanText(comment, fps)} · From ${agentName()}`
      : `${spanText(comment, fps)} · ${comment.kind}`;
    bar.style.setProperty('--start', `${timelinePercent(range.start)}%`);
    bar.style.setProperty('--end', `${timelinePercent(range.end)}%`);
    bar.style.setProperty('--lane-top', `${range.lane * 15}px`);
    bar.addEventListener('pointerdown', (event) => event.stopPropagation());
    el.ranges.append(bar);
  }
  const findings = review.findings?.available ? review.findings.items : [];
  const findingRanges = [];
  for (const finding of findings) {
    const label = `${findingSourceLabel(finding)} finding · ${spanText(finding, fps)} · ${findingLabel(finding.kind)} · ${finding.severity}: ${finding.reason}`;
    const ranged = fps ? finding.end_frame !== null : finding.end_s !== null;
    const marker = makeButton('', ranged ? 'range-bar finding-range' : 'marker finding-marker',
      () => seekFinding(finding));
    marker.setAttribute('aria-label', label);
    marker.title = label;
    marker.addEventListener('pointerdown', (event) => event.stopPropagation());
    if (ranged) {
      findingRanges.push({marker,
        start: fps ? frameStart(finding.start_frame, fps) : finding.start_s,
        end: fps ? frameStart(finding.end_frame, fps) : finding.end_s});
    } else {
      const time = fps ? frameMid(finding.start_frame, fps) : finding.start_s;
      marker.style.setProperty('--position', `${timelinePercent(time)}%`);
      el.findingMarkers.append(marker);
    }
    findingControls.push({button: marker, finding});
  }
  const findingLanes = assignLanes(findingRanges);
  const findingLaneCount = findingLanes.reduce((highest, range) => Math.max(highest, range.lane + 1), 0);
  const pointHeight = findings.length > findingRanges.length ? 44 : 0;
  el.scrubber.style.setProperty('--finding-point-height', `${pointHeight}px`);
  el.scrubber.style.setProperty('--finding-height', `${pointHeight + findingLaneCount * 44}px`);
  for (const {marker, start, end, lane} of findingLanes) {
    marker.style.setProperty('--start', `${timelinePercent(start)}%`);
    marker.style.setProperty('--end', `${timelinePercent(end)}%`);
    marker.style.setProperty('--lane-top', `${lane * 44}px`);
    el.findingMarkers.append(marker);
  }
  updateFindingControls();
}

async function changeComment(id, fields) {
  try {
    await api(versionUrl(`api/comments/${encodeURIComponent(id)}`, selectedVersion),
      {method: 'PATCH', body: fields});
    await loadReview();
  } catch (error) {
    showStatus(errorMessage(error));
  }
}

async function deleteComment(id) {
  if (!confirm('Delete this comment?')) return;
  try {
    await api(versionUrl(`api/comments/${encodeURIComponent(id)}`, selectedVersion), {method: 'DELETE'});
    if (selectedId === id) selectedId = null;
    await loadReview();
  } catch (error) {
    showStatus(errorMessage(error));
  }
}

function cancelEdit() {
  editState = null;
  clearSelection();
  renderComments();
  renderSendBar();
  renderPin();
}

async function saveEdit() {
  if (!editState || editState.busy) return;
  const state = editState;
  const {id, comment, textarea, spelling, errorNode} = state;
  if (!textarea.value.trim()) {
    errorNode.textContent = 'Comment text is required.';
    return;
  }
  try {
    const fields = {text: textarea.value, request: editedRequest(comment,
      spelling.wrong.value, spelling.right.value)};
    if (comment.request?.type === 'spelling' && fields.text === requestText(comment.request)) {
      if (!fields.request) throw new Error('Write a comment or keep the spelling correction.');
      fields.text = requestText(fields.request);
    }
    if (review.cover) {
      Object.assign(fields, fps ? {start_frame: 0, end_frame: null} : {start_s: 0, end_s: null});
      if (state.pinTouched) fields.pin = pinBody(state.pin, fps, 0, 0);
    } else {
      const cut = comment.request?.type === 'cut';
      const movedPoint = state.pinTouched && state.pin && !completeSelection() && !cut;
      if (fps) Object.assign(fields, (cut ? null : completeSelection())
        ?? {start_frame: movedPoint ? currentFrame() : comment.start_frame,
          end_frame: cut ? comment.end_frame : null});
      else Object.assign(fields, (cut ? null : completeSelection())
        ?? {start_s: movedPoint ? displayedTime : comment.start_s, end_s: cut ? comment.end_s : null});
      const pinFrame = state.pinTouched ? (fps ? currentFrame() : null) : state.pin?.frame;
      const pinTime = state.pinTouched ? displayedTime : state.pin?.time_s;
      if (state.pin && !pinInSpan(fields, fps, pinFrame, pinTime)) {
        errorNode.textContent = 'Move to a frame inside the range, or remove the pin.';
        return;
      }
      if (state.pinTouched) {
        fields.pin = pinBody(state.pin, fps, fps ? currentFrame() : null, displayedTime);
      }
    }
    state.busy = true;
    updateReplyEvidenceButtons();
    updateFindingControls();
    await api(versionUrl(`api/comments/${encodeURIComponent(id)}`, selectedVersion),
      {method: 'PATCH', body: fields});
    editState = null;
    clearSelection();
    await loadReview();
  } catch (error) {
    errorNode.textContent = errorMessage(error);
    showStatus(errorMessage(error));
  } finally {
    state.busy = false;
    updateReplyEvidenceButtons();
    updateFindingControls();
  }
}

function mountEdit(row, state) {
  row.querySelector('.comment-text').hidden = true;
  row.querySelector('.comment-actions').hidden = true;
  row.querySelector('.kind-button').disabled = true;
  const targetSelect = row.querySelector('.target-select');
  if (targetSelect) targetSelect.disabled = true;
  const request = row.querySelector('.request-text');
  if (request) request.hidden = true;
  const box = document.createElement('div');
  box.className = 'edit-box';
  const actions = document.createElement('div');
  actions.className = 'form-actions';
  actions.append(makeButton('Cancel', '', cancelEdit), makeButton('Save', 'primary', saveEdit));
  box.append(state.spelling.box, state.pinRow, state.textarea, state.errorNode, actions);
  row.append(box);
}

function openEdit(comment, row) {
  if (editState?.id === comment.id) {
    editState.textarea.focus();
    return;
  }
  if (editState) cancelEdit();
  if (!el.compose.hidden) closeCompose();
  if (!review.cover) el.video.pause();
  const target = el.list.querySelector(`[data-comment-id="${comment.id}"]`) || row;
  const textarea = document.createElement('textarea');
  textarea.value = comment.text;
  textarea.rows = 4;
  textarea.maxLength = 5000;
  textarea.setAttribute('aria-label', 'Edit comment text');
  const errorNode = document.createElement('p');
  errorNode.className = 'form-error';
  errorNode.setAttribute('role', 'alert');
  const box = document.createElement('fieldset');
  box.className = 'spelling-fields';
  box.hidden = !spellingAvailable(comment.kind, comment.target);
  const legend = document.createElement('legend');
  legend.textContent = 'Correct spelling';
  box.append(legend);
  const inputs = ['Shown as', 'Should be'].map((labelText, index) => {
    const label = document.createElement('label');
    const input = document.createElement('input');
    input.type = 'text';
    input.maxLength = 80;
    input.id = `edit-spelling-${index}-${comment.id}`;
    input.value = comment.request?.[index === 0 ? 'from' : 'to'] ?? '';
    label.htmlFor = input.id;
    label.textContent = labelText;
    box.append(label, input);
    return input;
  });
  const spelling = {box, wrong: inputs[0], right: inputs[1]};
  const updateRequired = () => {
    const required = Boolean(spelling.wrong.value.trim() || spelling.right.value.trim());
    for (const input of inputs) input.required = required;
  };
  for (const input of inputs) input.addEventListener('input', updateRequired);
  updateRequired();
  const pinRow = document.createElement('div');
  pinRow.className = 'compose-pin';
  const pinLine = document.createElement('p');
  pinLine.className = 'pin-line';
  const pinRemove = makeButton('Remove pin', '', () => setDraftPin(null));
  pinRow.append(pinLine, pinRemove);
  cancelNextVideo();
  editState = {id: comment.id, comment, textarea, spelling, errorNode, busy: false,
    pin: comment.pin ?? null, pinTouched: false, pinRow, pinText: pinLine, pinRemove};
  selectedId = comment.id;
  if (!review.cover && comment.pin) {
    if (fps) seekFrame(comment.pin.frame);
    else seekTime(comment.pin.time_s);
  }
  selection = review.cover || comment.request?.type === 'cut' ? null : fps
    ? (comment.end_frame === null ? null
      : {inFrame: comment.start_frame, outFrame: comment.end_frame - 1})
    : (comment.end_s === null ? null
      : {inTime: comment.start_s, outTime: comment.end_s});
  renderSelection();
  mountEdit(target, editState);
  renderSendBar();
  renderPin();
  textarea.focus();
  textarea.setSelectionRange(textarea.value.length, textarea.value.length);
}

function askClipUrl(commentId, side) {
  return versionUrl(
    `api/ask-clip?comment=${encodeURIComponent(commentId)}&side=${encodeURIComponent(side)}`,
    selectedVersion,
    token,
  );
}

function askAnswerDisabled(comment) {
  const sendLocked = ['sending', 'sent'].includes(comment.send?.state);
  return Boolean(review?.media_changed) || switchingVersion || sendLocked
    || notesLocked() || askSaving.has(comment.id);
}

function updateAskControls() {
  if (!review) return;
  const byId = new Map((review.comments ?? []).map((item) => [item.id, item]));
  for (const row of [...(el.list.querySelectorAll?.('.comment.ask') ?? []),
    ...(el.doneList.querySelectorAll?.('.comment.ask') ?? [])]) {
    const comment = byId.get(row.dataset.commentId);
    if (!comment?.ask) continue;
    const disabled = askAnswerDisabled(comment);
    for (const button of row.querySelectorAll?.('.question-options button, .ask-change, .ask-conflict-use') ?? []) {
      button.disabled = disabled;
    }
    for (const button of row.querySelectorAll?.('.ask-conflict-keep') ?? []) {
      button.disabled = askSaving.has(comment.id);
    }
  }
}

function commentUrl(id) {
  return new URL(mediaPrefix + versionUrl(`api/comments/${encodeURIComponent(id)}`, selectedVersion), location.href).href;
}

function applyAskConflict(commentId, body, error) {
  if (review && error.comment && error.comment.id === commentId) {
    const index = review.comments.findIndex((item) => item.id === commentId);
    if (index !== -1) {
      const existing = review.comments[index];
      review.comments[index] = existing.send && !error.comment.send
        ? {...error.comment, send: existing.send}
        : error.comment;
    }
  }
  askConflicts.set(commentId, {
    body,
    error: errorMessage(error),
    conflict: true,
  });
  renderMarkers();
  renderComments();
  renderSendBar();
}

async function removeAskConflictItems(commentId) {
  askConflicts.delete(commentId);
  if (!outbox) return;
  const url = commentUrl(commentId);
  const existing = await outbox.all().catch(() => []);
  for (const entry of existing) {
    if (entry.conflict && entry.answer_for === commentId
      && entry.url === url && entry.token === token) {
      await outbox.remove(entry.id).catch(() => {});
    }
  }
}

async function clearAskConflict(commentId) {
  if (!review || askSaving.has(commentId)) return;
  askSaving.add(commentId);
  updateAskControls();
  renderSendBar();
  try {
    await removeAskConflictItems(commentId);
    if (outbox) await loadPendingNotes();
    else {
      renderMarkers();
      renderComments();
    }
  } finally {
    askSaving.delete(commentId);
    updateAskControls();
    renderSendBar();
  }
}

function newAskRequestId() {
  return offlineKit?.newClientId?.()
    ?? Array.from(crypto.getRandomValues(new Uint8Array(16)),
      (byte) => byte.toString(16).padStart(2, '0')).join('');
}

async function answerAsk(comment, choice, {clearConflicts = false} = {}) {
  if (!review || !comment?.ask || askAnswerDisabled(comment)) return;
  const path = versionUrl(`api/comments/${encodeURIComponent(comment.id)}`, selectedVersion);
  askSaving.add(comment.id);
  updateAskControls();
  renderSendBar();
  try {
    if (clearConflicts) await removeAskConflictItems(comment.id);
    const fresh = review.comments.find((item) => item.id === comment.id) ?? comment;
    const loadedRev = Number.isInteger(fresh?.ask?.rev) && fresh.ask.rev >= 0 ? fresh.ask.rev : 0;
    const answer = choice === null ? null : {choice, by: review.reviewer || 'Reviewer'};
    if (!outbox) {
      const body = {answer, base: loadedRev, request_id: newAskRequestId()};
      try {
        await api(path, {method: 'PATCH', body});
      } catch (error) {
        if (error?.status === 409 && error?.code === 'answer_conflict') {
          applyAskConflict(fresh.id, body, error);
          return;
        }
        throw error;
      }
      askConflicts.delete(fresh.id);
      await loadReview();
      return;
    }
    const url = commentUrl(fresh.id);
    const existing = await outbox.all().catch(() => []);
    const waitingForAsk = existing
      .filter((entry) => !entry.error && entry.answer_for === fresh.id
        && entry.url === url && entry.token === token)
      .sort((a, b) => a.created - b.created);
    const lastWaiting = waitingForAsk.at(-1);
    const base = Number.isInteger(lastWaiting?.body?.base) && lastWaiting.body.base >= 0
      ? lastWaiting.body.base + 1
      : loadedRev;
    const id = offlineKit.newClientId();
    const body = {answer, base, request_id: id};
    const maxCreated = existing.reduce((max, entry) => Math.max(max, Number(entry.created) || 0), 0);
    const item = {id, method: 'PATCH', url, token, answer_for: fresh.id,
      body, created: Math.max(Date.now(), maxCreated + 1), error: null};
    const kept = await outbox.put(item).then(() => true, () => false);
    if (!kept) {
      if (!offline) {
        try {
          await api(path, {method: 'PATCH', body});
        } catch (error) {
          if (error?.status === 409 && error?.code === 'answer_conflict') {
            applyAskConflict(fresh.id, body, error);
            return;
          }
          throw error;
        }
        askConflicts.delete(fresh.id);
        await loadReview();
        return;
      }
      throw new Error('This device has no room to keep the answer offline. Try again when connected.');
    }
    if (offline) {
      await loadPendingNotes();
      showToast('Answer saved on this device. It syncs when the review server is back.');
      return;
    }
    if (flushOutbox) {
      // keepSyncing returns an already-running sync, so flush again if this item still waits.
      await flushOutbox();
      const stillQueued = (await outbox.all().catch(() => [])).find((entry) => entry.id === id);
      if (stillQueued && !stillQueued.error && !offline) await flushOutbox();
    }
    const remaining = (await outbox.all().catch(() => [])).find((entry) => entry.id === id);
    await loadPendingNotes();
    if (remaining && !remaining.error) {
      showToast('Answer saved on this device. It syncs when the review server is back.');
      return;
    }
    await loadReview();
  } catch (error) {
    showStatus(errorMessage(error));
  } finally {
    askSaving.delete(comment.id);
    updateAskControls();
    renderSendBar();
  }
}

function buildAskRow(row, comment, top) {
  const {done, ask} = comment;
  const answered = Boolean(ask.answer);
  const sendLocked = ['sending', 'sent'].includes(comment.send?.state);
  const disabled = askAnswerDisabled(comment);
  const pendingAnswer = pendingAnswers.get(comment.id) ?? null;
  const conflict = askConflictFor(comment);

  const card = document.createElement('section');
  card.className = 'question-card';
  card.setAttribute('aria-label', `Question from ${agentName()}`);
  const from = document.createElement('strong');
  from.className = 'ask-from';
  from.textContent = `From ${agentName()}`;
  const question = document.createElement('p');
  question.className = 'comment-text ask-question';
  question.textContent = comment.text;
  card.append(from, question);

  const sides = [['before', 'Before'], ['after', 'After']].filter(([side]) => Boolean(ask[side]));
  if (sides.length) {
    const clipBox = document.createElement('div');
    clipBox.className = 'ask-clip';
    const stored = askClipSides.get(comment.id);
    let activeSide = sides.some(([side]) => side === stored) ? stored : sides[0][0];
    askClipSides.set(comment.id, activeSide);
    const clipVideo = document.createElement('video');
    clipVideo.className = 'ask-clip-video';
    clipVideo.controls = true;
    clipVideo.playsInline = true;
    clipVideo.setAttribute('playsinline', '');
    clipVideo.preload = 'auto';
    const toggle = document.createElement('div');
    toggle.className = 'ask-clip-toggle';
    toggle.setAttribute('role', 'group');
    toggle.setAttribute('aria-label', 'Compare clip');
    const sideButtons = [];
    const setSide = (side) => {
      activeSide = side;
      askClipSides.set(comment.id, side);
      clipVideo.pause?.();
      clipVideo.src = askClipUrl(comment.id, side);
      clipVideo.setAttribute('aria-label', `${side === 'before' ? 'Before' : 'After'} clip`);
      for (const [key, button] of sideButtons) {
        button.setAttribute('aria-pressed', String(key === side));
      }
    };
    for (const [side, labelText] of sides) {
      const button = makeButton(labelText, '', () => {
        if (activeSide !== side) setSide(side);
      });
      button.dataset.side = side;
      button.setAttribute('aria-pressed', String(side === activeSide));
      sideButtons.push([side, button]);
      toggle.append(button);
    }
    clipVideo.src = askClipUrl(comment.id, activeSide);
    clipVideo.setAttribute('aria-label', `${activeSide === 'before' ? 'Before' : 'After'} clip`);
    clipVideo.addEventListener('click', (event) => event.stopPropagation());
    clipVideo.addEventListener('play', () => {
      if (!review?.cover && !el.video.paused) el.video.pause();
    });
    clipBox.append(toggle, clipVideo);
    card.append(clipBox);
  }

  if (conflict) {
    const conflictLine = document.createElement('p');
    conflictLine.className = 'send-state failed ask-conflict';
    conflictLine.textContent = `${conflict.error} Change it?`;
    card.append(conflictLine);
    const conflictActions = document.createElement('div');
    conflictActions.className = 'ask-answer-actions ask-conflict-actions';
    const myChoice = conflict.body?.answer?.choice ?? null;
    const useLabel = myChoice === null ? 'Clear answer' : `Change to: ${myChoice}`;
    const useMine = makeButton(useLabel, 'ask-conflict-use',
      () => answerAsk(comment, myChoice, {clearConflicts: true}));
    useMine.disabled = disabled;
    const keepTheirs = makeButton('Keep theirs', 'ask-conflict-keep',
      () => clearAskConflict(comment.id));
    keepTheirs.disabled = askSaving.has(comment.id);
    conflictActions.append(useMine, keepTheirs);
    card.append(conflictActions);
  } else if (answered) {
    const answerLine = document.createElement('p');
    answerLine.className = 'ask-answer';
    answerLine.textContent = askAnswerText(ask);
    card.append(answerLine);
    if (!sendLocked) {
      const answerActions = document.createElement('div');
      answerActions.className = 'ask-answer-actions';
      const change = makeButton('Change answer', 'ask-change', () => answerAsk(comment, null));
      change.disabled = disabled;
      answerActions.append(change);
      card.append(answerActions);
    }
  } else {
    const choices = document.createElement('div');
    choices.className = 'question-options';
    for (const option of ask.options) {
      const button = makeButton(option, '', () => answerAsk(comment, option));
      button.disabled = disabled;
      choices.append(button);
    }
    card.append(choices);
  }

  if (pendingAnswer && !conflict) {
    const pendingLine = document.createElement('p');
    pendingLine.className = `send-state ${pendingAnswer.error ? 'failed' : 'pending'}`;
    pendingLine.textContent = pendingAnswer.error
      ? `Answer not saved: ${pendingAnswer.error}`
      : pendingAnswer.body?.answer?.choice
        ? `Answer waiting on this device: ${pendingAnswer.body.answer.choice}`
        : 'Answer change waiting on this device';
    card.append(pendingLine);
    if (pendingAnswer.error) {
      const pendingActions = document.createElement('div');
      pendingActions.className = 'ask-answer-actions';
      pendingActions.append(
        makeButton('Retry', '', async () => {
          await outbox.put({...pendingAnswer, error: null});
          await flushOutbox?.();
        }),
        makeButton('Discard', '', async () => {
          await outbox.remove(pendingAnswer.id);
          await loadPendingNotes();
        }),
      );
      card.append(pendingActions);
    }
  }

  const actions = document.createElement('div');
  actions.className = 'comment-actions';
  if (!review.cover && (comment.end_frame !== null || comment.end_s !== null)) {
    const play = makeButton('Play range', '', () => playRange(comment));
    play.setAttribute('aria-label', 'Play this range');
    actions.append(play);
  }
  actions.append(done ? makeButton('Reopen', '', () => changeComment(comment.id, {done: null}))
    : makeButton('Done', '', () => changeComment(comment.id,
      {done: {by: review.reviewer || 'Reviewer'}})));

  row.append(top);
  if (comment.pin) {
    const spot = document.createElement('p');
    spot.className = 'pin-text';
    spot.textContent = pinText(comment.pin);
    row.append(spot);
  }
  row.append(card);
  if (done || (answered && comment.send && (!conflict || sendLocked))) {
    const sendState = document.createElement('p');
    sendState.className = `send-state ${done ? 'done' : comment.send.state}`;
    sendState.textContent = done ? doneText(done) : sendStateLabel(comment.send);
    row.append(sendState);
  }
  row.append(actions);
}

function renderComments() {
  if (!review) return;
  const comments = sortComments(review.comments);
  const editFocus = editState && [editState.textarea, editState.spelling.wrong,
    editState.spelling.right].includes(document.activeElement) ? document.activeElement : null;
  if (editState && !comments.some((comment) => comment.id === editState.id && !comment.done
    && !comment.ask && !['sending', 'sent'].includes(comment.send?.state))) {
    editState = null;
    clearSelection();
  }
  const foldedCount = comments.filter((comment) => !isOpenComment(comment)).length;
  el.doneToggle.hidden = foldedCount === 0;
  el.doneToggle.textContent = showDone ? `Hide ${foldedCount} done` : `Show ${foldedCount} done`;
  el.doneToggle.setAttribute('aria-expanded', String(showDone));
  el.doneList.hidden = !showDone || foldedCount === 0;
  el.list.replaceChildren();
  el.doneList.replaceChildren();
  const coverPins = review.cover ? coverPinNumbers(review.comments) : null;
  for (const comment of comments) {
    const {done} = comment;
    const conflict = Boolean(askConflictFor(comment));
    const folded = !isOpenComment(comment);
    const locked = ['sending', 'sent'].includes(comment.send?.state) || Boolean(done);
    const row = document.createElement('li');
    row.className = `comment${comment.ask ? ' ask' : ''}${done ? ' done' : ''}${comment.ask?.answer && !conflict ? ' answered' : ''}${conflict ? ' conflict' : ''}${selectedId === comment.id ? ' selected' : ''}`;
    row.dataset.commentId = comment.id;
    const top = document.createElement('div');
    top.className = 'comment-top';
    let lead;
    if (review.cover) {
      const number = coverPins.get(comment.id);
      if (number !== undefined) {
        lead = makeButton(String(number), `cover-pin-badge${comment.ask ? ' ask' : ''}`, () => seekComment(comment));
        lead.setAttribute('aria-label', comment.ask
          ? `Question ${number} from ${agentName()} pin`
          : `Note ${number} pin`);
      } else {
        lead = makeButton(comment.pin ? 'Pinned' : 'General',
          `cover-pin-badge general${comment.ask ? ' ask' : ''}`,
          () => seekComment(comment));
      }
    } else {
      lead = makeButton(spanText(comment, fps), 'timestamp', () => seekComment(comment));
    }
    if (comment.ask) {
      top.append(lead);
      buildAskRow(row, comment, top);
      row.addEventListener('click', (event) => {
        if (!event.target.closest('button, textarea, input, select, label, video')) seekComment(comment);
      });
      (folded ? el.doneList : el.list).append(row);
      continue;
    }
    const kind = makeButton(comment.kind === 'keep' ? 'Keep' : 'Fix',
      `kind-button ${comment.kind}`,
      () => changeComment(comment.id, {kind: comment.kind === 'keep' ? 'fix' : 'keep'}));
    kind.setAttribute('aria-label', `Switch ${comment.kind} to ${comment.kind === 'keep' ? 'fix' : 'keep'}`);
    kind.disabled = locked || comment.request?.type === 'caption_fix';
    top.append(lead, kind);
    const target = document.createElement('select');
    target.className = 'target-select';
    target.setAttribute('aria-label', `About for comment ${comment.id}`);
    for (const value of [null, ...Object.keys(TARGET_NAMES)]) {
      const option = document.createElement('option');
      option.value = value ?? '';
      option.textContent = targetName(value);
      target.append(option);
    }
    target.value = comment.target ?? '';
    target.disabled = locked || comment.request?.type === 'caption_fix';
    target.addEventListener('change', () => changeComment(comment.id, {target: target.value || null}));
    target.addEventListener('click', (event) => event.stopPropagation());
    const content = document.createElement('p');
    content.className = 'comment-text';
    content.textContent = comment.text;
    const actions = document.createElement('div');
    actions.className = 'comment-actions';
    if (!review.cover && (comment.end_frame !== null || comment.end_s !== null)) {
      const play = makeButton('Play range', '', () => playRange(comment));
      play.setAttribute('aria-label', 'Play this range');
      actions.append(play);
    }
    if (!locked && comment.request?.type === 'caption_fix') {
      actions.append(makeButton('Undo caption fix', '', () => undoCaptionFix(comment.id)));
    } else if (!locked) {
      actions.append(makeButton('Edit', '', () => openEdit(comment, row)),
        makeButton('Delete', '', () => deleteComment(comment.id)));
      if (['restore', 'cut'].includes(comment.request?.type)) {
        actions.append(makeButton('Clear request', '', () => changeComment(comment.id, {request: null})));
      }
    }
    // A sent note is often the one that gets handled, so Done ignores the send lock.
    actions.append(done ? makeButton('Reopen', '', () => changeComment(comment.id, {done: null}))
      : makeButton('Done', '', () => changeComment(comment.id,
        {done: {by: review.reviewer || 'Reviewer'}})));
    const sendState = document.createElement('p');
    sendState.className = `send-state ${done ? 'done' : comment.send?.state ?? 'draft'}`;
    sendState.textContent = done ? doneText(done) : sendStateLabel(comment.send);
    row.append(top, target, sendState, content, actions);
    if (comment.pin) {
      const spot = document.createElement('p');
      spot.className = 'pin-text';
      spot.textContent = pinText(comment.pin);
      row.insertBefore(spot, content);
    }
    if (comment.request && comment.request.type !== 'caption_fix'
        && comment.text !== requestText(comment.request)) {
      const spelling = document.createElement('p');
      spelling.className = `request-text ${comment.request.type}-text`;
      spelling.textContent = requestText(comment.request);
      row.insertBefore(spelling, content);
    }
    appendQuestions(row, selectedVersion, comment.id);
    row.addEventListener('click', (event) => {
      if (!event.target.closest('button, textarea, input, select, label, video')) seekComment(comment);
    });
    (folded ? el.doneList : el.list).append(row);
    if (editState?.id === comment.id) mountEdit(row, editState);
  }
  renderPendingNotes();
  if (editFocus && editState) editFocus.focus();
  renderPin();
  renderDecision();
}

const videoOnlyControls = [
  el.video, el.playPause, el.playbackSpeed, el.previousFrame, el.nextFrame,
  el.markStart, el.markEnd, el.scrubber, el.readout, el.shortcutHint, el.composeTime,
];

function renderCover() {
  document.body?.classList?.add?.('cover-review');
  for (const control of videoOnlyControls) if (control) control.hidden = true;
  el.video.removeAttribute?.('src');
  if (el.playerPanel) el.playerPanel.setAttribute('aria-label', 'Cover preview');
  if (el.coverFrame) el.coverFrame.hidden = false;
  el.coverImage.hidden = false;
  el.coverImage.src = mediaPrefix + versionUrl('media', selectedVersion, token);
  el.coverImage.alt = `Cover: ${review.media.name}`;
  coverMixer?.dispose();
  coverMixer = null;
  const partsRoot = $('cover-parts');
  if (partsRoot) partsRoot.hidden = true;
  if (review.cover.parts && !offline) {
    coverMixer = mountCoverParts({parts: review.cover.parts, root: partsRoot,
      image: el.coverImage, token, prefix: mediaPrefix, isBlocked: draftOpen,
      onChange: () => { renderDecision(); renderPin(); }});
    coverMixer.freeze(decisionBusy);
  }
  const mockups = coverMixer ? [] : review.cover.mockups;
  const feed = coverMixer || mockups.length > 0 || offline ? [] : (review.cover.feed ?? []);
  el.coverFeed.hidden = mockups.length === 0 && feed.length === 0;
  el.coverMockups.replaceChildren();
  for (const mockup of mockups) {
    const link = document.createElement('a');
    link.href = mediaPrefix + versionUrl(mockup.url, selectedVersion, token);
    link.target = '_blank';
    link.rel = 'noopener';
    link.setAttribute('aria-label', `${mockup.label}, open full size`);
    const image = document.createElement('img');
    image.src = link.href;
    image.alt = mockup.label;
    image.loading = 'lazy';
    const label = document.createElement('span');
    label.textContent = mockup.label;
    link.append(image, label);
    el.coverMockups.append(link);
  }
  for (const [index, item] of feed.entries()) {
    const figure = document.createElement('figure');
    const frame = document.createElement('div');
    frame.className = 'cover-parts-feed';
    const background = document.createElement('img');
    background.src = mediaPrefix + versionUrl(item.url, selectedVersion, token);
    background.alt = `Discover ${index + 1} feed`;
    background.loading = 'lazy';
    background.width = item.width;
    background.height = item.height;
    const overlay = document.createElement('img');
    overlay.className = 'cover-parts-tile';
    overlay.src = el.coverImage.src;
    overlay.alt = 'Cover in feed';
    overlay.loading = 'lazy';
    Object.assign(overlay.style, tilePercent(item));
    const caption = document.createElement('figcaption');
    caption.textContent = `Discover ${index + 1}`;
    frame.append(background, overlay);
    figure.append(frame, caption);
    el.coverMockups.append(figure);
  }
}

function leaveCover() {
  coverMixer?.dispose();
  coverMixer = null;
  if ($('cover-parts')) $('cover-parts').hidden = true;
  document.body?.classList?.remove?.('cover-review');
  for (const control of videoOnlyControls) if (control) control.hidden = false;
  if (el.playerPanel) el.playerPanel.setAttribute('aria-label', 'Video player');
  if (el.coverFrame) el.coverFrame.hidden = true;
  el.coverImage.hidden = true;
  el.coverImage.removeAttribute('src');
  if (el.coverPins) {
    el.coverPins.hidden = true;
    el.coverPins.replaceChildren();
  }
  el.coverFeed.hidden = true;
  el.coverMockups.replaceChildren();
}

function renderReview(fresh, preserveStatus = false) {
  const freshFps = fresh.media.cfr ? parseFps(fresh.media.fps) : null;
  if (fresh.media.cfr && !freshFps) throw new Error('The video frame rate could not be read.');
  const changed = review === null || fresh.media.sha256 !== review.media.sha256;
  if (fresh.series?.current !== selectedVersion || !fresh.series?.project) {
    wordsState = {available: false, version: null, words: []};
    captionsState = {available: false, version: null, phrases: []};
    closeCaptionFix(false);
    rangeWordsCache = null;
    cutError = '';
    // An unsent note belongs to the version it was written on.
    if (el.rangeNote) el.rangeNote.value = '';
  }
  review = fresh;
  selectedVersion = fresh.series?.current ?? null;
  if (approvedVersion !== null && approvedVersion !== selectedVersion) {
    approvedVersion = null;
    el.approval.hidden = true;
  }
  fps = freshFps;
  if (changed) {
    selection = null;
    if (el.rangeNote) el.rangeNote.value = '';
    rangePlayback = null;
    selectedId = null;
    editState = null;
    composePin = null;
    pinDrag = null;
    askClipSides.clear();
    askConflicts.clear();
    el.pinLayer.hidden = true;
    el.compose.hidden = true;
    el.composeText.value = '';
    displayedTime = 0;
    if (fresh.cover) {
      clearPlayerDeadlines();
      renderCover();
    } else {
      leaveCover();
      beginPlayerLoad();
      el.video.src = versionUrl('media', selectedVersion, token);
    }
  }
  if (!preserveStatus || fresh.media_changed) showStatus('');
  renderHeader();
  renderPrevious();
  renderMarkers();
  renderComments();
  renderVersions();
  renderThreads();
  renderSendBar();
  renderRemoved();
  renderTaste();
  renderVoiceFixes();
  renderFindings();
  if (el.brief) {
    if (fresh.brief) renderBrief(el.brief, fresh.brief, fresh.series?.id);
    else {
      el.brief.hidden = true;
      el.brief.replaceChildren?.();
      if (el.brief.dataset) delete el.brief.dataset.briefRevision;
    }
  }
  if (el.textHook) {
    if (fresh.series && fresh.text_hook) renderTextHook(el.textHook, fresh.text_hook, async (body) => {
      if (offline || switchingVersion || composeBusy || roundBusy || releaseBusy || answerBusy) {
        throw new Error('Finish the current action, then choose the text at the top.');
      }
      composeBusy = true;
      renderVersions();
      renderSendBar();
      try {
        const created = await api(versionUrl('api/comments', selectedVersion), {method: 'POST', body});
        review.comments.push(created);
        review.text_hook = {...review.text_hook, chosen: body.text_hook.text, source: body.text_hook.source};
        renderComments();
        await loadReview(selectedVersion);
        showToast('Text at the top saved. Send your notes when ready.');
      } finally {
        composeBusy = false;
        renderVersions();
        renderSendBar();
      }
    }, offline || Boolean(fresh.media_changed)
      || fresh.series?.current !== fresh.series?.newest);
    else el.textHook.hidden = true;
  }
  el.newComment.disabled = notesLocked() || Boolean(review.media_changed);
  void loadPendingNotes();
  schedulePoll();
  updateTimeline();
}

async function loadReview(version = selectedVersion, loaded = null) {
  const generation = ++loadVersion;
  const voiceFixes = review?.series?.voice_fixes;
  try {
    const fresh = loaded ?? await api(versionUrl('api/review', version));
    if (generation !== loadVersion) return;
    const initial = fresh.project && !parentReview;
    if (fresh.project) parentReview = fresh;
    const single = !review && fresh.project === null;
    if (fresh.series?.current === selectedVersion && voiceFixes !== review?.series?.voice_fixes) {
      fresh.series.voice_fixes = review.series.voice_fixes;
    }
    renderReview(fresh);
    if (single) collapseSingle(fresh);
    if (initial) {
      const step = firstStep(fresh.project);
      if (step === 'Cover') return showStep(step);
      currentStep = step;
      renderProject();
    }
    el.videoMap.hidden = !fresh.series?.project;
    if (el.videoMap.hidden) return;
    renderVideoMap([], 'Video map loading');
    const [removedResult, wordsResult, result, captionsResult] = await Promise.allSettled([
      api(versionUrl('api/removed', fresh.series.current)),
      api(versionUrl('api/words', fresh.series.current)),
      api(versionUrl('api/video-map', fresh.series.current)),
      api(versionUrl('api/captions', fresh.series.current)),
    ]);
    if (generation !== loadVersion) return;
    removed = removedResult.status === 'fulfilled' ? removedResult.value
      : {available: false, ranges: []};
    wordsState = wordsResult.status === 'fulfilled' && Array.isArray(wordsResult.value.words)
      ? wordsResult.value : {available: false, version: fresh.series.current, words: []};
    captionsState = captionsResult.status === 'fulfilled'
      && Array.isArray(captionsResult.value.phrases) ? captionsResult.value
      : {available: false, version: fresh.series.current, phrases: []};
    renderCaptionAccess();
    rangeWordsCache = null;
    renderRemoved();
    renderRangePanel();
    if (removedResult.status === 'rejected') showStatus(errorMessage(removedResult.reason));
    const lanes = result.status === 'fulfilled' && Array.isArray(result.value.lanes)
      ? result.value.lanes : null;
    renderVideoMap(lanes ?? [], lanes === null ? 'Video map unavailable' : '');
  } catch (error) {
    showStatus(errorMessage(error));
    throw error;
  }
}

function tasteWordingFocused() {
  return document.activeElement?.tagName === 'TEXTAREA'
    && Boolean(document.activeElement.closest('.taste-card'));
}

async function refreshReview() {
  if (approvedVersion !== null) return;
  if ((!offline && document.visibilityState !== 'visible') || composeBusy
    || editState?.busy || answerBusy || tasteSaving.size > 0 || voiceFixSaving.size > 0
    || askSaving.size > 0
    || refreshPending || switchingVersion
    || tasteWordingFocused() || document.activeElement?.closest('.text-hook-panel')
    || (!offline && document.activeElement?.closest('.question-card'))) return;
  refreshPending = true;
  const version = loadVersion;
  const voiceFixes = review?.series?.voice_fixes;
  const reconnecting = offline;
  try {
    const fresh = await api(versionUrl('api/review', selectedVersion));
    if (version !== loadVersion || (!reconnecting && document.visibilityState !== 'visible')
      || voiceFixes !== review?.series?.voice_fixes
      || composeBusy || answerBusy || tasteSaving.size > 0 || voiceFixSaving.size > 0
      || askSaving.size > 0 || editState?.busy
      || tasteWordingFocused() || document.activeElement?.closest('.text-hook-panel')
      || (!offline && document.activeElement?.closest('.question-card'))) return;
    if (refreshStatusError) showStatus('');
    // A saved copy from the offline worker leaves the page offline; only a live answer reconnects.
    const reconnected = reconnecting && !offline;
    if (!reconnected && review && fresh.text === review.text
      && fresh.media_changed === review.media_changed
      && JSON.stringify(fresh.comments) === JSON.stringify(review.comments)
      && JSON.stringify(fresh.previous) === JSON.stringify(review.previous)
      && JSON.stringify(fresh.findings) === JSON.stringify(review.findings)
      && JSON.stringify(fresh.series) === JSON.stringify(review.series)
      && JSON.stringify(fresh.home) === JSON.stringify(review.home)
      && JSON.stringify(fresh.text_hook) === JSON.stringify(review.text_hook)
      && JSON.stringify(fresh.brief) === JSON.stringify(review.brief)
      && JSON.stringify(fresh.decision) === JSON.stringify(review.decision)) return;
    renderReview(fresh, !reconnected);
    if (reconnected && fresh.series?.project) await loadReview(selectedVersion);
  } catch (error) {
    if (version === loadVersion && document.visibilityState === 'visible'
      && !composeBusy && !editState?.busy) {
      showStatus(errorMessage(error));
      refreshStatusError = !review?.media_changed;
    }
  } finally {
    refreshPending = false;
  }
}

function setComposeKind(kind) {
  composeKind = kind;
  el.composeFix.setAttribute('aria-pressed', String(kind === 'fix'));
  el.composeKeep.setAttribute('aria-pressed', String(kind === 'keep'));
  updateComposeSpelling();
}

function setComposeTarget(target) {
  composeTarget = target;
  for (const chip of composeTargetButtons) {
    chip.button.setAttribute('aria-pressed', String(chip.target === target));
  }
  updateComposeSpelling();
}

function updateComposeSpelling() {
  const available = spellingAvailable(composeKind, composeTarget);
  el.composeSpelling.hidden = !available;
  const required = available && Boolean(el.spellingFrom.value.trim() || el.spellingTo.value.trim());
  for (const input of [el.spellingFrom, el.spellingTo]) {
    input.disabled = !available;
    input.required = required;
  }
  updateComposeSubmit();
}

function updateComposeSubmit() {
  const spelling = spellingAvailable(composeKind, composeTarget)
    && el.spellingFrom.value.trim() && el.spellingTo.value.trim();
  el.composeSubmit.disabled = notesLocked() || composeBusy || (!el.composeText.value.trim() && !spelling);
  renderRangePanel();
}

function openCompose({pin = null, focus = true} = {}) {
  if (!review || replyNavigationBlocked(true) || activeWrites || cutBusy) return;
  cancelNextVideo();
  closeCaptionFix(false);
  if (!el.compose.hidden) {
    if (focus) el.composeText.focus();
    return;
  }
  if (editState) cancelEdit();
  if (!review.cover) el.video.pause();
  composePin = pin;
  el.compose.hidden = false;
  renderDecision();
  el.composeText.value = '';
  el.composeError.textContent = '';
  el.spellingFrom.value = '';
  el.spellingTo.value = '';
  setComposeKind('fix');
  setComposeTarget(null);
  updateTimeline();
  updateComposeSubmit();
  if (focus) el.composeText.focus();
}

function closeCompose() {
  el.compose.hidden = true;
  renderDecision();
  composePin = null;
  el.composeError.textContent = '';
  el.composeText.value = '';
  updateComposeSubmit();
  el.newComment.focus();
  renderPin();
}

function notesUrl() {
  return new URL(mediaPrefix + versionUrl('api/comments', selectedVersion), location.href).href;
}

/**
 * Save a new note, or keep it in this device's outbox when the server is unreachable.
 * Returns the saved comment, or null when the note waits in the outbox.
 */
async function postNote(fields) {
  if (!outbox) return api(versionUrl('api/comments', selectedVersion), {method: 'POST', body: fields});
  const id = offlineKit.newClientId();
  // Keep the note on this device first, so a connection lost mid-send cannot lose it.
  // A full device still lets an online note through; it just cannot wait offline.
  const kept = await outbox.put({id, url: notesUrl(), token, body: fields, created: Date.now(),
    error: null}).then(() => true, () => false);
  const forget = () => (kept ? outbox.remove(id).catch(() => {}) : null);
  if (!offline) {
    try {
      const created = await api(versionUrl('api/comments', selectedVersion),
        {method: 'POST', body: {...fields, client_id: id},
          signal: AbortSignal.timeout?.(offlineKit.SEND_WAIT_MS)});
      await forget();
      return created;
    } catch (error) {
      // A refusal is the server's answer; only a lost or stalled connection leaves it waiting.
      if (error?.status !== undefined || !kept) {
        await forget();
        throw error;
      }
    }
  }
  if (!kept) throw new Error('This device has no room to keep the note offline. Copy it, then try again when connected.');
  await loadPendingNotes();
  showToast('Saved on this device. It syncs when the review server is back.');
  return null;
}

async function loadPendingNotes() {
  if (!outbox) return;
  const url = review ? notesUrl() : null;
  const nextNotes = [];
  const nextAnswers = new Map();
  try {
    const items = (await outbox.all()).sort((a, b) => a.created - b.created);
    for (const item of items) {
      if (item.token !== token) continue;
      if (item.answer_for) {
        if (review && item.url === commentUrl(item.answer_for)) {
          nextAnswers.set(item.answer_for, item);
        }
      } else if ((item.method ?? 'POST') === 'POST' && item.url === url) {
        nextNotes.push(item);
      }
    }
  } catch {
    nextNotes.length = 0;
    nextAnswers.clear();
  }
  const answersChanged = nextAnswers.size !== pendingAnswers.size
    || [...nextAnswers.entries()].some(([id, item]) => {
      const prev = pendingAnswers.get(id);
      return !prev || prev.id !== item.id || prev.error !== item.error
        || Boolean(prev.conflict) !== Boolean(item.conflict);
    });
  pendingNotes = nextNotes;
  pendingAnswers = nextAnswers;
  if (answersChanged && review) {
    renderMarkers();
    renderComments();
    renderSendBar();
  } else renderPendingNotes();
}

function renderOpenCount() {
  const count = openComments().length + pendingNotes.length;
  el.count.textContent = String(count);
  el.empty.hidden = count !== 0;
  el.empty.textContent = count === 0 && review.comments.length ? 'All notes handled.'
    : (review.cover ? coverEmptyText : emptyText);
}

function renderPendingNotes() {
  if (!outbox) {
    if (review) renderOpenCount();
    return;
  }
  for (const row of el.list.querySelectorAll('.comment.pending')) row.remove();
  if (!review) return;
  renderOpenCount();
  for (const item of pendingNotes) {
    const comment = offlineKit.pendingComment(item);
    const row = document.createElement('li');
    row.className = 'comment pending';
    row.dataset.commentId = item.id;
    const top = document.createElement('div');
    top.className = 'comment-top';
    const kind = document.createElement('span');
    kind.className = `kind-button ${comment.kind === 'keep' ? 'keep' : 'fix'}`;
    kind.textContent = comment.kind === 'keep' ? 'Keep' : 'Fix';
    const lead = review.cover
      ? makeButton(comment.pin ? 'Pinned' : 'General', 'cover-pin-badge general', () => seekComment(comment))
      : makeButton(spanText(comment, fps), 'timestamp', () => seekComment(comment));
    top.append(lead, kind);
    const state = document.createElement('p');
    state.className = `send-state ${item.error ? 'failed' : 'pending'}`;
    state.textContent = item.error ? `Not saved: ${item.error}`
      : 'Waiting on this device; saves when the review server is back';
    const content = document.createElement('p');
    content.className = 'comment-text';
    content.textContent = comment.text;
    const actions = document.createElement('div');
    actions.className = 'comment-actions';
    if (item.error) {
      actions.append(makeButton('Retry', '', async () => {
        await outbox.put({...item, error: null});
        await flushOutbox?.();
      }));
    }
    actions.append(makeButton('Discard', '', async () => {
      if (!confirm('Discard this note? It has not reached the review server.')) return;
      await outbox.remove(item.id);
      await loadPendingNotes();
    }));
    row.append(top, state, content, actions);
    el.list.append(row);
  }
}

async function setupOffline() {
  try {
    offlineKit = await import('./offline.mjs');
    outbox = await offlineKit.openOutbox();
  } catch {
    outbox = null;
  }
  if (!outbox) return;
  el.offlineQueue.hidden = false;
  el.newComment.disabled = notesLocked() || !review || Boolean(review?.media_changed);
  updateComposeSubmit();
  updateAskControls();
  flushOutbox = offlineKit.keepSyncing(outbox, async (result) => {
    const prevConflicts = new Set([...pendingAnswers.values()]
      .filter((item) => item.conflict).map((item) => item.id));
    await loadPendingNotes();
    const newConflict = [...pendingAnswers.values()]
      .some((item) => item.conflict && !prevConflicts.has(item.id));
    if (result.sent > 0 || newConflict) await loadReview().catch(() => {});
  });
  await offlineKit.refreshWorker().catch(() => false);
  // The address changes when a version is chosen, so read it when it is needed.
  const page = () => mediaPrefix ? versionUrl(mediaPrefix, null, token)
    : `${location.pathname}${location.search}`;
  offlineKit.mountOfflineTools(el.offlineTools, {pages: () => [{page: page(), show() {}}], entries: async () => {
    if (!review) throw new Error('Wait for the review to load, then press Download again.');
    return [{page: page(), token, ...offlineKit.offlineUrls(mediaPrefix, token, review)}];
  }});
}

async function submitCompose() {
  if (notesLocked() || composeBusy || !review) return;
  const fields = {kind: composeKind, target: composeTarget,
    text: (coverMixer?.prefix() ?? '') + el.composeText.value};
  try {
    const request = spellingRequest(composeKind, composeTarget,
      el.spellingFrom.value, el.spellingTo.value);
    if (request !== null) fields.request = request;
    if (!el.composeText.value.trim()) {
      if (!request) return;
      fields.text = requestText(request);
    }
  } catch (error) {
    el.composeError.textContent = errorMessage(error);
    return;
  }
  const marked = completeSelection();
  if (review.cover) Object.assign(fields, fps ? {start_frame: 0} : {start_s: 0});
  else if (fps) Object.assign(fields, marked ?? {start_frame: currentFrame()});
  else Object.assign(fields, marked ?? {start_s: displayedTime});
  if (composePin) {
    if (review.cover) {
      fields.pin = pinBody(composePin, fps, 0, 0);
    } else {
      if (!pinInSpan(fields, fps, fps ? currentFrame() : null, displayedTime)) {
        el.composeError.textContent = 'Move to a frame inside the range, or remove the pin.';
        return;
      }
      fields.pin = pinBody(composePin, fps, fps ? currentFrame() : null, displayedTime);
    }
  }
  composeBusy = true;
  updateComposeSubmit();
  renderSendBar();
  try {
    const created = await postNote(fields);
    closeCompose();
    clearSelection();
    if (created === null) return;
    selectedId = created.id;
    await loadReview();
  } catch (error) {
    el.composeError.textContent = errorMessage(error);
    showStatus(errorMessage(error));
  } finally {
    composeBusy = false;
    updateComposeSubmit();
    renderVersions();
    renderSendBar();
  }
}

function scrubFraction(fraction) {
  const length = duration();
  if (length === null) return;
  const time = Math.max(0, Math.min(1, fraction)) * length;
  if (fps) seekFrame(Math.min(lastFrame(), frameAt(time, fps)));
  else seekTime(time);
}

function pointerFraction(event) {
  const rect = el.scrubber.getBoundingClientRect();
  return Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
}

function markAtPointer(edge, event, clampEdge = false) {
  const length = duration();
  if (length === null) return;
  cutError = '';
  const time = pointerFraction(event) * length;
  selection ||= {};
  if (fps) {
    let frame = Math.min(lastFrame(), frameAt(time, fps));
    if (clampEdge && edge === 'in') frame = Math.min(frame, selection.outFrame);
    if (clampEdge && edge === 'out') frame = Math.max(frame, selection.inFrame);
    selection[edge === 'in' ? 'inFrame' : 'outFrame'] = frame;
  } else {
    let point = time;
    if (clampEdge && edge === 'in') point = Math.min(point, selection.outTime);
    if (clampEdge && edge === 'out') point = Math.max(point, selection.inTime);
    selection[edge === 'in' ? 'inTime' : 'outTime'] = point;
  }
  renderSelection();
}

function nudgeSelectionEdge(edge, direction) {
  canonicalizeSelection();
  if (!completeSelection()) return;
  if (fps) {
    const name = edge === 'in' ? 'inFrame' : 'outFrame';
    const other = edge === 'in' ? selection.outFrame : selection.inFrame;
    const moved = Math.max(0, Math.min(lastFrame(), selection[name] + direction));
    selection[name] = edge === 'in' ? Math.min(moved, other) : Math.max(moved, other);
    seekFrame(selection[name]);
  } else {
    const name = edge === 'in' ? 'inTime' : 'outTime';
    const other = edge === 'in' ? selection.outTime : selection.inTime;
    const moved = Math.max(0, Math.min(duration() ?? Infinity, selection[name] + direction / 30));
    selection[name] = edge === 'in' ? Math.min(moved, other) : Math.max(moved, other);
    seekTime(selection[name]);
  }
  renderSelection();
}

function updatePointerDrag(event) {
  if (!dragPointer || dragPointer.id !== event.pointerId) return;
  if (dragPointer.kind === 'scrub') {
    queueScrub(event);
  } else if (dragPointer.kind === 'select') {
    markAtPointer('out', event);
  } else {
    const edge = dragPointer.kind === 'edge-start' ? 'in' : 'out';
    markAtPointer(edge, event, true);
    if (fps) seekFrame(selection[edge === 'in' ? 'inFrame' : 'outFrame']);
    else seekTime(selection[edge === 'in' ? 'inTime' : 'outTime']);
  }
}

function queueScrub(event) {
  dragFraction = pointerFraction(event);
  if (dragFrame !== null) return;
  dragFrame = requestAnimationFrame(() => {
    dragFrame = null;
    scrubFraction(dragFraction);
  });
}

function finishScrub(event) {
  if (dragPointer?.id !== event.pointerId) return;
  updatePointerDrag(event);
  if (dragPointer.kind === 'select') {
    canonicalizeSelection();
    renderSelection();
  }
  if (el.scrubber.hasPointerCapture(event.pointerId)) el.scrubber.releasePointerCapture(event.pointerId);
  dragPointer = null;
}

function handleKey(event) {
  if ($('workspace')?.hidden) return;
  if (captionEdit) {
    if (event.code === 'Escape') { event.preventDefault(); closeCaptionFix(); }
    else if (event.code === 'Enter' && event.target === el.captionTo) {
      event.preventDefault();
      saveCaptionFix();
    }
    return;
  }
  if (event.target instanceof Element && event.target.closest('.taste-card')) return;
  if (event.metaKey || event.ctrlKey) return;
  if (event.code === 'Escape' && (!el.compose.hidden || editState)) {
    event.preventDefault();
    if (editState) cancelEdit();
    else closeCompose();
    return;
  }
  const typing = event.target instanceof Element
    && event.target.closest('textarea, input, select, [contenteditable="true"]');
  if (typing) {
    if (event.altKey && (event.code === 'KeyI' || event.code === 'KeyO')
      && (event.target === el.composeText || event.target === editState?.textarea)) {
      event.preventDefault();
      markSelection(event.code === 'KeyI' ? 'in' : 'out');
    } else if (event.altKey && (event.code === 'ArrowLeft' || event.code === 'ArrowRight')) {
      event.preventDefault();
      stepFrame(event.code === 'ArrowLeft' ? -1 : 1);
    } else if (event.altKey && event.code === 'KeyL' && event.target === el.composeText) {
      event.preventDefault();
      setComposeKind(composeKind === 'fix' ? 'keep' : 'fix');
    } else if (event.code === 'Enter' || event.code === 'NumpadEnter') {
      if (event.shiftKey) return;
      event.preventDefault();
      if (editState) saveEdit();
      else if (!el.compose.hidden) submitCompose();
    }
    return;
  }
  if (!el.compose.hidden || editState) return;
  if (event.altKey) return;
  if (event.code === 'Space') {
    if (event.target instanceof Element
      && event.target.closest('button, a, [role="button"], .ask-clip')) return;
    event.preventDefault();
    togglePlayback();
  } else if (event.code === 'KeyC') {
    event.preventDefault();
    openCompose();
  } else if (event.code === 'KeyI' || event.code === 'KeyO') {
    event.preventDefault();
    markSelection(event.code === 'KeyI' ? 'in' : 'out');
  } else if (event.code === 'KeyX') {
    event.preventDefault();
    clearSelection();
  } else if (event.code === 'ArrowLeft' || event.code === 'ArrowRight') {
    event.preventDefault();
    stepFrame(event.code === 'ArrowLeft' ? -1 : 1);
  }
}

function wireEvents() {
  try {
    const saved = sessionStorage.getItem('yap-review-speed');
    if ([...el.playbackSpeed.options].some((option) => option.value === saved)) {
      el.playbackSpeed.value = saved;
    }
  } catch { /* Playback still works without storage. */ }
  const applyPlaybackSpeed = () => {
    el.video.defaultPlaybackRate = Number(el.playbackSpeed.value);
    el.video.playbackRate = el.video.defaultPlaybackRate;
  };
  applyPlaybackSpeed();
  el.playbackSpeed.addEventListener('change', () => {
    applyPlaybackSpeed();
    try { sessionStorage.setItem('yap-review-speed', el.playbackSpeed.value); } catch { /* Kept for this video. */ }
  });
  try { showDone = sessionStorage.getItem(showDoneKey) === '1'; } catch { /* Starts hidden. */ }
  el.doneToggle.addEventListener('click', () => {
    showDone = !showDone;
    try { sessionStorage.setItem(showDoneKey, showDone ? '1' : '0'); } catch { /* Kept for this view. */ }
    renderComments();
    renderMarkers();
  });
  el.threadDoneToggle.addEventListener('click', () => {
    showHandledThreads = !showHandledThreads;
    renderThreadDoneToggle();
  });
  el.videoMap.setAttribute('data-expanded', 'false');
  el.videoMapToggle.setAttribute('aria-expanded', 'false');
  el.videoMapToggle.addEventListener('click', () => {
    const expanded = el.videoMap.getAttribute('data-expanded') !== 'true';
    el.videoMap.setAttribute('data-expanded', String(expanded));
    el.videoMapToggle.setAttribute('aria-expanded', String(expanded));
  });
  el.video.addEventListener('timeupdate', () => {
    if (!('requestVideoFrameCallback' in el.video)) {
      setDisplayedTime(el.video.currentTime);
      checkRangeStop(el.video.currentTime);
    }
  });
  el.video.addEventListener('seeked', () => {
    manualSeek = false;
    if (!('requestVideoFrameCallback' in el.video)) setDisplayedTime(el.video.currentTime);
    startRangePlayback();
    scheduleMatch();
  });
  el.video.addEventListener('pause', () => {
    el.playPause.textContent = 'Play';
    // EOF can arrive before the last frame callback on a busy main thread.
    checkRangeStop(el.video.currentTime);
    if (!rangePlayback?.starting) rangePlayback = null;
    snapPausedFrame();
    scheduleMatch();
    renderPin();
  });
  el.video.addEventListener('play', () => {
    manualSeek = false;
    replyEvidenceTime = null;
    if (rangePlayback) rangePlayback.starting = false;
    el.playPause.textContent = 'Pause';
    renderPin();
  });
  el.video.addEventListener('loadedmetadata', () => {
    playerMetadataLoaded = true;
    clearTimeout(metadataTimer);
    if (playerResumeTime !== null) {
      el.video.currentTime = Math.min(playerResumeTime, duration() ?? playerResumeTime);
      playerResumeTime = null;
    }
    fitVideo(el.video);
    renderHeader();
    renderMarkers();
    updateTimeline();
  });
  el.video.addEventListener('loadeddata', () => {
    clearPlayerDeadlines();
    playerGeneration += 1;
    playerRecoveryPending = false;
    playerMessage = '';
    renderPlayerRecovery();
  });
  el.video.addEventListener('error', () => recoverPlayer('error'));
  el.playerRetry.addEventListener('click', () => retryPlayer());
  el.offlinePlayerRetry.addEventListener('click', () => retryPlayer());
  if ('requestVideoFrameCallback' in el.video) {
    const framePresented = (_now, metadata) => {
      setDisplayedTime(metadata.mediaTime);
      checkRangeStop(metadata.mediaTime);
      el.video.requestVideoFrameCallback(framePresented);
    };
    el.video.requestVideoFrameCallback(framePresented);
  }
  el.video.addEventListener('click', placePin);
  el.coverImage?.addEventListener('click', placePin);
  el.coverImage?.addEventListener('pointerdown', () => { ignorePinClick = false; });
  el.coverImage?.addEventListener('load', renderPin);
  el.fixCaption?.addEventListener('click', () => openCaptionFix());
  el.captionCancel?.addEventListener('click', () => closeCaptionFix());
  el.captionSave?.addEventListener('click', saveCaptionFix);
  el.video.addEventListener('pointerdown', () => { ignorePinClick = false; });
  el.composePinRemove.addEventListener('click', () => setDraftPin(null));
  el.pinMarker.addEventListener('click', (event) => {
    event.stopPropagation();
    ignorePinClick = false;
  });
  el.pinMarker.addEventListener('pointerdown', (event) => {
    event.stopPropagation();
    if (!pinMode() || event.button !== 0) return;
    event.preventDefault();
    pinDrag = {id: event.pointerId, x: event.clientX, y: event.clientY, moved: false};
    el.pinMarker.setPointerCapture(event.pointerId);
  });
  el.pinMarker.addEventListener('pointermove', movePin);
  el.pinMarker.addEventListener('pointerup', (event) => {
    event.stopPropagation();
    if (pinDrag?.id !== event.pointerId) return;
    movePin(event);
    ignorePinClick = pinDrag.moved;
    pinDrag = null;
    if (el.pinMarker.hasPointerCapture(event.pointerId)) el.pinMarker.releasePointerCapture(event.pointerId);
  });
  for (const type of ['pointercancel', 'lostpointercapture']) {
    el.pinMarker.addEventListener(type, () => { pinDrag = null; });
  }
  el.pinMarker.addEventListener('keydown', (event) => {
    const move = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]}[event.code];
    if (!move) return;
    event.preventDefault();
    event.stopPropagation();
    const pin = editState ? editState.pin : composePin;
    if (!pinMode() || !pin) return;
    const step = event.shiftKey ? 0.05 : 0.01;
    const clamp = (value) => Math.round(Math.max(0, Math.min(1, value)) * 10000) / 10000;
    setDraftPin({x: clamp(pin.x + move[0] * step), y: clamp(pin.y + move[1] * step)});
  });
  if (typeof ResizeObserver !== 'undefined') {
    const observer = new ResizeObserver(() => { fitPlayer(); renderPin(); });
    observer.observe(document.querySelector('.shell'));
    observer.observe(el.video);
    if (el.coverImage) observer.observe(el.coverImage);
    if (el.coverFrame) observer.observe(el.coverFrame);
  } else window.addEventListener('resize', renderPin);
  window.addEventListener('resize', fitPlayer);
  el.video.addEventListener('emptied', () => { el.pinLayer.hidden = true; });
  el.compareToggle.addEventListener('click', () => setCompareOpen(!compareOpen));
  el.compareVersion.addEventListener('change', () => {
    setCompareOpen(true, Number(el.compareVersion.value));
    scheduleMatch();
  });
  el.matchMoment.addEventListener('click', () => matchMoment());
  el.matchReverse.addEventListener('click', () => matchMoment(true));
  el.compareVideo.addEventListener('resize', () => fitVideo(el.compareVideo));
  el.compareVideo.addEventListener('error', () => {
    el.mapStatus.textContent = 'Could not play this version. Check that its media has not changed.';
  });
  el.playPause.addEventListener('click', togglePlayback);
  el.previousFrame.addEventListener('click', () => stepFrame(-1));
  el.nextFrame.addEventListener('click', () => stepFrame(1));
  el.newComment.addEventListener('click', () => openCompose());
  el.markStart.addEventListener('click', () => markSelection('in'));
  el.markEnd.addEventListener('click', () => markSelection('out'));
  el.rangePlay.addEventListener('click', () => {
    const marked = selectedRange();
    if (marked && !notesLocked() && !review.media_changed) playRange(marked);
  });
  el.rangeCut.addEventListener('click', cutSelection);
  el.rangeChange?.addEventListener('click', () => commentOnRange('fix'));
  el.rangeKeep?.addEventListener('click', () => commentOnRange('keep'));
  el.findings?.addEventListener?.('toggle', () => document.body?.classList?.toggle('show-flags', Boolean(el.findings.open)));
  el.composeFix.addEventListener('click', () => setComposeKind('fix'));
  el.composeKeep.addEventListener('click', () => setComposeKind('keep'));
  for (const chip of composeTargetButtons) {
    chip.button.addEventListener('click', () =>
      setComposeTarget(composeTarget === chip.target ? null : chip.target));
  }
  el.composeText.addEventListener('input', updateComposeSubmit);
  el.spellingFrom.addEventListener('input', updateComposeSpelling);
  el.spellingTo.addEventListener('input', updateComposeSpelling);
  el.composeSubmit.addEventListener('click', submitCompose);
  el.composeCancel.addEventListener('click', closeCompose);
  el.composeClearRange.addEventListener('click', clearSelection);
  el.selectionClear.addEventListener('click', clearSelection);
  el.allVideos?.addEventListener('click', (event) => {
    if (parentReview && hasDraft()) {
      event.preventDefault();
      showStatus('Finish your note before leaving this project.');
    } else saveDraftForReturn();
  });
  el.copy.addEventListener('click', () => {
    if (openComments().length) copyText(review.text, openComments().length);
  });
  el.previousCopy.addEventListener('click', () => {
    if (review?.previous) copyText(review.previous.text, review.previous.count);
  });
  el.previousView.addEventListener('click', () => {
    el.previousText.hidden = !el.previousText.hidden;
    el.previousView.textContent = el.previousText.hidden ? 'View' : 'Hide';
    el.previousView.setAttribute('aria-expanded', String(!el.previousText.hidden));
  });
  el.copyFallbackClose.addEventListener('click', () => el.copyFallback.close());
  el.scrubber.addEventListener('pointerdown', (event) => {
    if (event.button !== 0 || event.target.closest('.marker, .range-bar')) return;
    event.preventDefault();
    const handle = event.target.closest('.selection-handle');
    const kind = handle === el.selectionStart ? 'edge-start'
      : handle === el.selectionEnd ? 'edge-end' : event.shiftKey ? 'select' : 'scrub';
    if (handle) canonicalizeSelection();
    dragPointer = {id: event.pointerId, kind};
    el.scrubber.setPointerCapture(event.pointerId);
    if (kind === 'select') {
      selection = null;
      markAtPointer('in', event);
      markAtPointer('out', event);
    } else updatePointerDrag(event);
  });
  el.scrubber.addEventListener('pointermove', (event) => {
    updatePointerDrag(event);
  });
  el.scrubber.addEventListener('pointerup', finishScrub);
  el.scrubber.addEventListener('pointercancel', (event) => {
    if (dragPointer?.id === event.pointerId) {
      if (dragPointer.kind === 'select') canonicalizeSelection();
      dragPointer = null;
      renderSelection();
    }
  });
  for (const [handle, edge] of [[el.selectionStart, 'in'], [el.selectionEnd, 'out']]) {
    handle.addEventListener('keydown', (event) => {
      if (event.code !== 'ArrowLeft' && event.code !== 'ArrowRight') return;
      event.preventDefault();
      event.stopPropagation();
      nudgeSelectionEdge(edge, event.code === 'ArrowLeft' ? -1 : 1);
    });
  }
  el.scrubber.addEventListener('keydown', (event) => {
    if (event.code === 'Home') { event.preventDefault(); fps ? seekFrame(0) : seekTime(0); }
    if (event.code === 'End') {
      event.preventDefault();
      if (duration() !== null) fps ? seekFrame(lastFrame()) : seekTime(duration());
    }
  });
  document.addEventListener('keydown', handleKey);
  el.sendNotes.addEventListener('click', () => submitRound());
  el.rollback.addEventListener('click', () => releaseVersion('rollback'));
  el.approve.addEventListener('click', () => releaseVersion('approve'));
  el.fileApprove.addEventListener('click', () => decideFile('approve'));
  el.fileScrap.addEventListener('click', () => decideFile('scrap'));
  el.fileUndo.addEventListener('click', () => decideFile('undo'));
  el.fileUnscrap.addEventListener('click', () => decideFile('unscrap'));
  el.fileSend.addEventListener('click', () => decideFile('send'));
  el.makeFinal?.addEventListener('click', requestFinal);
  for (const link of [el.downloadVideo, el.downloadReport]) {
    link.addEventListener('click', (event) => { if (offline) event.preventDefault(); });
  }
  el.showPauses.addEventListener('change', renderRemoved);
  el.tasteDecided.addEventListener('toggle', () => {
    tasteDecidedOpen = el.tasteDecided.open;
  });
  window.addEventListener('focus', refreshReview);
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible') refreshReview();
  });
}

async function start() {
  if (!token) {
    el.name.textContent = 'Open this page from the link yap-studio printed.';
    showStatus('Open this page from the link yap-studio printed.');
    return;
  }
  reviewListToken = readListToken();
  renderAllVideos();
  wireEvents();
  try {
    await loadReview();
  } catch { /* loadReview already displayed the API error. */ }
  restoreDraft();
  await setupOffline();
  restoreDraft();
}

start();
