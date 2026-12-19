"use strict";

const byId = (id) => document.getElementById(id);
const scene = byId("scene");
const sceneContext = scene.getContext("2d");
const referencePreview = byId("reference-preview");
const thumbnailBounds = new WeakMap();
const headwear = new URLSearchParams(location.search).get("mode") === "headwear";
const state = {
  demos: [], frames: [], frame: 0, name: "Animation", demoId: null, sheet: null, baseKey: null,
  reference: null, marks: new Map(), bladeMarks: new Map(), strokes: new Map(),
  tracked: null, trackPreview: false, trackerAvailable: false, tracking: false, trackRevision: 0, loadRevision: 0,
  tool: "grip", view: "composite", zoom: "fit", brush: 4, activeStroke: null, playback: null,
  showGuides: true, panMode: false, pan: null, undo: [], redo: [],
  adjustment: null, learnedHeadAvailable: false,
  armAvailable: false, neutral: null, arm: null, useArm: false, fitting: false, armRevision: 0,
};
const toolHints = {
  grip: headwear ? "Click where the headwear should attach." : "Click the hand where the equipment should attach.",
  direction: "Click where the blade tip should land in this frame.",
  "reference-grip": headwear ? "Click the matching attachment point on the headwear PNG." :
    "Click the handle’s grip point on the equipment PNG.",
  "reference-tip": "Click the blade tip on the equipment PNG.",
  hide: "Drag where the body should cover the equipment.",
  reveal: "Drag to restore equipment hidden by a stroke.",
};
const referenceTool = () => state.tool.startsWith("reference-");
const currentFrame = () => state.frames[state.frame];
const setStatus = (message, error = false) => {
  byId("status").textContent = message;
  byId("status").classList.toggle("error", error);
};
const canvasFor = (width, height) => {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  return canvas;
};
const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const direction = (grip, tip) => ({
  angle: Math.atan2(tip[1] - grip[1], tip[0] - grip[0]),
  length: distance(grip, tip),
});
const angleDelta = (a, b) => Math.atan2(Math.sin(b - a), Math.cos(b - a));
const entries = (map) => [...map.entries()].sort((a, b) => a[0] - b[0]);

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error("Could not load a PNG image."));
    image.src = url;
  });
}
function dataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error("Could not read the file."));
    reader.readAsDataURL(file);
  });
}
async function fromFile(file) {
  const url = await dataUrl(file);
  if (!url.startsWith("data:image/png;base64,")) throw new Error("Select PNG files.");
  const image = await loadImage(url);
  if (Math.min(image.width, image.height) < 2 || Math.max(image.width, image.height) > 512) {
    throw new Error("PNG dimensions must be between 2 and 512 pixels.");
  }
  return {url, image, name: file.name};
}
async function fingerprint(buffer) {
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", buffer));
  return [...hash].map((byte) => byte.toString(16).padStart(2, "0")).join("");
}
async function importSheet(file, fields) {
  if (!file || file.size === 0 || file.size > 32 * 1024 * 1024) throw new Error("Choose a PNG sheet up to 32 MB.");
  const [url, bytes] = await Promise.all([dataUrl(file), file.arrayBuffer()]);
  if (!url.startsWith("data:image/png;base64,")) throw new Error("Choose a PNG spritesheet.");
  const image = await loadImage(url);
  const {width, height} = image;
  const frameWidth = Number(fields.get("frameWidth"));
  const frameHeight = Number(fields.get("frameHeight"));
  const duration = Number(fields.get("duration"));
  const firstCell = Number(fields.get("firstCell"));
  if (width > 4096 || height > 4096 || ![frameWidth, frameHeight].every((side) =>
    Number.isInteger(side) && side >= 2 && side <= 512) || width % frameWidth || height % frameHeight) {
    throw new Error("Use an unpadded PNG grid up to 4096 × 4096 with whole 2–512 px cells.");
  }
  if (!Number.isInteger(duration) || duration < 16 || duration > 60000) throw new Error("Enter a frame time from 16 to 60000 ms.");
  const columns = width / frameWidth;
  const cells = columns * (height / frameHeight);
  const count = fields.get("count") ? Number(fields.get("count")) : cells - firstCell + 1;
  if (!Number.isInteger(firstCell) || firstCell < 1 || !Number.isInteger(count) ||
      count < 1 || count > 120 || firstCell + count - 1 > cells) {
    throw new Error("Select up to 120 consecutive cells within the spritesheet.");
  }
  const frames = await Promise.all(Array.from({length: count}, async (_, index) => {
    const cell = firstCell - 1 + index;
    const x = (cell % columns) * frameWidth;
    const y = Math.floor(cell / columns) * frameHeight;
    const canvas = canvasFor(frameWidth, frameHeight);
    canvas.getContext("2d").drawImage(image, x, y, frameWidth, frameHeight, 0, 0, frameWidth, frameHeight);
    const url = canvas.toDataURL("image/png");
    return {image: await loadImage(url), url, name: `cell-${String(cell + 1).padStart(3, "0")}`};
  }));
  const baseKey = `${await fingerprint(bytes)}/${frameWidth}/${frameHeight}/${firstCell}/${count}`;
  return {frames, sheet: {width, height, frameWidth, frameHeight, firstCell, duration}, baseKey};
}
async function request(path, payload) {
  const options = payload === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload),
  };
  const response = await fetch(path, options);
  if (!response.ok) {
    const result = await response.json().catch(() => ({}));
    throw new Error(result.error || "The local server could not complete the request.");
  }
  return response;
}
function stopPlayback() {
  if (state.playback !== null) clearInterval(state.playback);
  state.playback = null;
  byId("play").textContent = "Play";
}
function invalidateTrack() {
  state.tracked = null;
  state.trackPreview = false;
  state.trackRevision++;
}
function editSnapshot() {
  const edits = structuredClone({
    marks: state.marks, bladeMarks: state.bladeMarks, strokes: state.strokes,
    referenceGrip: state.reference?.grip, referenceTip: state.reference?.tip,
  });
  // Fitting replaces the entire track. Share it and the neutral image across edits.
  return {...edits, neutral: state.neutral, arm: state.arm, useArm: state.useArm};
}
function rememberEdit() {
  state.undo.push(editSnapshot());
  if (state.undo.length > 40) state.undo.shift();
  state.redo.length = 0;
}
function stepHistory(redo) {
  const from = redo ? state.redo : state.undo;
  const to = redo ? state.undo : state.redo;
  const previous = from.pop();
  if (!previous) return false;
  to.push(editSnapshot());
  if (JSON.stringify(entries(state.marks)) !== JSON.stringify(entries(previous.marks))) invalidateTrack();
  state.marks = previous.marks;
  state.bladeMarks = previous.bladeMarks;
  state.strokes = previous.strokes;
  state.armRevision++;
  state.neutral = previous.neutral;
  state.arm = previous.arm;
  state.useArm = previous.useArm;
  if (state.useArm) state.trackPreview = false;
  if (state.reference) {
    state.reference.grip = previous.referenceGrip ?? null;
    state.reference.tip = previous.referenceTip ?? null;
  }
  refresh();
  setStatus(redo ? "Edit redone." : "Edit undone.");
  return true;
}
function replaceFrames(frames, name, demoId, {sheet = null, baseKey = null} = {}) {
  stopPlayback();
  invalidateTrack();
  state.neutral = null;
  state.armRevision++;
  state.arm = null;
  state.useArm = false;
  state.frames = frames;
  state.name = name;
  state.demoId = demoId;
  state.sheet = sheet;
  state.baseKey = baseKey;
  state.frame = 0;
  state.marks = new Map();
  state.bladeMarks = new Map();
  state.strokes = new Map();
  state.tool = "grip";
  state.view = "composite";
  state.zoom = "fit";
  state.activeStroke = null;
  state.pan = null;
  state.adjustment = null;
  state.panMode = false;
  state.showGuides = true;
  state.undo = [];
  state.redo = [];
  makeTimeline();
}

async function loadDemo(id, showReview = false) {
  const demo = state.demos.find((item) => item.id === id);
  if (!demo) return;
  const revision = ++state.loadRevision;
  setStatus("Loading example…");
  const frames = await Promise.all(demo.frames.map(async (frame) => ({
    ...frame, image: await loadImage(frame.url),
  })));
  const referenceImage = await loadImage(demo.reference.url);
  if (revision !== state.loadRevision) return;
  replaceFrames(frames, demo.name, id);
  state.reference = {...demo.reference, image: referenceImage};
  frames.forEach((frame, i) => { if (frame.grip) state.marks.set(i, frame.grip); });
  state.frame = Math.max(0, frames.findIndex((frame) => frame.name === "start-to-mid-2"));
  setStatus(state.marks.size ? "Example loaded with grip marks and blade guides. Click a frame to edit." :
    "Unmarked clip loaded. Mark the grip on a frame to start.");
  refresh();
  scrollToFrame();
  if (showReview && demo.review) await openReview();
}

async function openReview() {
  const demo = state.demos.find((item) => item.id === state.demoId);
  if (!demo?.review || state.reference?.url !== demo.reference.url) return;
  const revision = state.loadRevision;
  const project = await (await request(demo.review.marks)).json();
  if (state.demoId !== demo.id || revision !== state.loadRevision || state.reference?.url !== demo.reference.url) return;
  stopPlayback();
  restoreMarks(project);
  state.tool = "grip";
  state.panMode = true;
  state.view = "composite";
  state.showGuides = false;
  setStatus("Finished review loaded. Use Target to compare with the separately rendered sword.");
  refresh();
}

function enclosing(points, frame) {
  const last = points.length - 1;
  if (last < 0) return null;
  if (frame <= points[0][0]) return [0, 0, 0];
  if (frame >= points[last][0]) return [last, last, 0];
  const right = points.findIndex(([index]) => index > frame);
  const left = right - 1;
  return [left, right, (frame - points[left][0]) / (points[right][0] - points[left][0])];
}
function interpolateGrip(frame) {
  const points = entries(state.marks);
  const segment = enclosing(points, frame);
  if (!segment) return null;
  const [left, right, ratio] = segment;
  if (left === right) return points[left][1];
  const [i, a] = points[left];
  const [j, b] = points[right];
  const span = j - i;
  const slope = (from, to, axis) => (points[to][1][axis] - points[from][1][axis]) /
    (points[to][0] - points[from][0]);
  return a.map((value, axis) => {
    const middle = slope(left, right, axis);
    const start = left === 0 ? middle : (slope(left - 1, left, axis) + middle) / 2;
    const finish = right === points.length - 1 ? middle : (slope(right, right + 1, axis) + middle) / 2;
    const squared = ratio * ratio;
    const cubed = squared * ratio;
    return (2 * cubed - 3 * squared + 1) * value + (cubed - 2 * squared + ratio) * span * start +
      (-2 * cubed + 3 * squared) * b[axis] + (cubed - squared) * span * finish;
  });
}
function gripAt(index) {
  if (state.marks.has(index)) return state.marks.get(index);
  if (state.useArm) {
    // A bad elbow fit can displace an entire stretch of the swing. Preserve
    // the artist's short marked segments while still fitting wrist rotation.
    if (bracketedGrip(index)) return interpolateGrip(index);
    const delta = armCorrection(index, state.marks, (pose, mark) => mark.map((x, i) => x - pose.point[i]));
    return state.arm[index].point.map((x, i) => x + delta[i]);
  }
  const tracked = state.tracked?.[index];
  // For a missed or disputed track, keep the marked-keyframe interpolation.
  return state.trackPreview && tracked?.point && !tracked.needs_review ? tracked.point : interpolateGrip(index);
}
function sourceGuide() {
  const ref = state.reference;
  if (headwear && ref?.grip) return {angle: 0, length: 1};
  if (!ref?.grip || !ref?.tip) return null;
  const guide = direction(ref.grip, ref.tip);
  return guide.length >= 1 ? guide : null;
}
function guideAt(index) {
  const source = sourceGuide();
  if (!source) return null;
  if (state.useArm) {
    const pose = state.arm[index];
    const [turn, stretch] = armCorrection(index, state.bladeMarks, (p, mark) =>
      [angleDelta(p.angle, mark.angle), Math.log(mark.length / p.length)], true);
    return {angle: pose.angle + turn, length: pose.length * Math.exp(stretch), width: pose.width};
  }
  const fallback = {angle: source.angle, length: 1, width: 1};
  const base = (!headwear && state.frames[index]?.guide) || fallback;
  const marks = entries(state.bladeMarks);
  const segment = enclosing(marks, index);
  if (!segment) return base;
  const [left, right, ratio] = segment;
  const adjust = ([frame, value]) => {
    const guide = (!headwear && state.frames[frame]?.guide) || fallback;
    return {angle: angleDelta(guide.angle, value.angle), length: value.length / guide.length};
  };
  const a = adjust(marks[left]);
  const b = adjust(marks[right]);
  return {
    angle: base.angle + a.angle + ratio * angleDelta(a.angle, b.angle),
    length: base.length * (a.length * (1 - ratio) + b.length * ratio),
    width: base.width,
  };
}

function beginAdjustment() {
  const grip = gripAt(state.frame);
  const guide = guideAt(state.frame);
  if (!grip || !guide) return;
  stopPlayback();
  state.adjustment = {origin: grip, grip: [...grip], guide: {...guide}, originalGuide: guide};
  state.tool = "grip";
  state.panMode = false;
  state.view = "composite";
  state.showGuides = false;
  byId("shift-other-grips").checked = false;
  setZoom(state.zoom === "fit" ? "2" : state.zoom);
  scene.focus({preventScroll: true});
}

const fitMoves = {
  left: [-1, 0], right: [1, 0], up: [0, -1], down: [0, 1],
};
function adjustFit(action, steps = 1) {
  const draft = state.adjustment;
  if (!draft) return;
  if (fitMoves[action]) {
    const [dx, dy] = fitMoves[action];
    const image = currentFrame().image;
    const point = [draft.grip[0] + dx * steps, draft.grip[1] + dy * steps];
    if (matchesPoint(point, image.width, image.height)) draft.grip = point;
  } else if (action === "turn-left" || action === "turn-right") {
    draft.guide.angle += (action === "turn-left" ? -1 : 1) * Math.PI / 180;
  } else {
    const factor = action === "shorter" ? 1 / 1.02 : 1.02;
    draft.guide.length = Math.max(1 / sourceGuide().length, draft.guide.length * factor);
  }
  drawScene();
}

function finishAdjustment(apply) {
  const draft = state.adjustment;
  if (!draft) return;
  if (apply) {
    const marks = new Map(state.marks);
    if (byId("shift-other-grips").checked) {
      const shift = draft.grip.map((point, axis) => point - draft.origin[axis]);
      for (const [index, point] of marks) {
        marks.set(index, point.map((value, axis) => value + shift[axis]));
      }
    }
    marks.set(state.frame, draft.grip);
    const image = currentFrame().image;
    if ([...marks.values()].some((point) => !matchesPoint(point, image.width, image.height))) {
      setStatus("This shift moves a grip outside the canvas. Reduce the shift or apply it to this frame only.", true);
      return;
    }
    rememberEdit();
    state.marks = marks;
    const {angle, length} = draft.guide;
    if (angle !== draft.originalGuide.angle || length !== draft.originalGuide.length) {
      state.bladeMarks.set(state.frame, {angle, length});
    }
    invalidateTrack();
  }
  state.adjustment = null;
  setStatus(apply ? "Overlay adjustment saved." : "Overlay adjustment cancelled.");
  refresh();
  byId("adjust-fit").focus({preventScroll: true});
}

function paintMask(context, stroke) {
  if (!stroke.points.length) return;
  context.globalCompositeOperation = stroke.erase ? "destination-out" : "source-over";
  context.lineWidth = stroke.width;
  context.lineCap = "round";
  context.lineJoin = "round";
  context.strokeStyle = "#fff";
  context.fillStyle = "#fff";
  context.beginPath();
  const first = stroke.points[0];
  if (stroke.points.length === 1) {
    context.arc(first[0], first[1], stroke.width / 2, 0, Math.PI * 2);
    context.fill();
    return;
  }
  context.moveTo(...first);
  stroke.points.slice(1).forEach((point) => context.lineTo(...point));
  context.stroke();
}
function equipmentFor(index, placement = null) {
  const frame = state.frames[index];
  const output = canvasFor(frame.image.width, frame.image.height);
  const grip = placement?.grip ?? gripAt(index);
  const source = sourceGuide();
  const target = placement?.guide ?? guideAt(index);
  if (!grip || !source || !target) return output;
  const context = output.getContext("2d");
  context.imageSmoothingEnabled = Math.max(output.width, output.height) > 128;
  context.imageSmoothingQuality = "high";
  context.save();
  if (headwear && Math.abs(target.angle) < 1e-8) {
    context.translate(...grip.map((point, axis) => Math.round(point - state.reference.grip[axis])));
  } else {
    context.translate(...grip);
    context.rotate(target.angle);
    if (!headwear) context.scale(target.length, target.width);
    context.rotate(-source.angle);
    context.translate(-state.reference.grip[0], -state.reference.grip[1]);
  }
  context.drawImage(state.reference.image, 0, 0);
  context.restore();
  const strokes = [...(state.strokes.get(index) || [])];
  if (state.activeStroke?.frame === index) strokes.push(state.activeStroke);
  if (strokes.length) {
    const mask = canvasFor(output.width, output.height);
    const maskContext = mask.getContext("2d");
    strokes.forEach((stroke) => paintMask(maskContext, stroke));
    context.globalCompositeOperation = "destination-out";
    context.drawImage(mask, 0, 0);
  }
  return output;
}
function drawMark(context, grip, tip, color) {
  if (!grip) return;
  const radius = Math.max(scene.width, scene.height) / 96;
  context.save();
  context.lineWidth = radius * 0.6;
  context.strokeStyle = color;
  if (tip) {
    context.setLineDash([radius * 1.4, radius]);
    context.beginPath();
    context.moveTo(...grip);
    context.lineTo(...tip);
    context.stroke();
    context.setLineDash([]);
    context.beginPath();
    context.arc(...tip, radius * 1.25, 0, Math.PI * 2);
    context.stroke();
  }
  context.beginPath();
  context.arc(...grip, radius * 2.45, 0, Math.PI * 2);
  context.stroke();
  context.restore();
}
function drawScene() {
  const frame = currentFrame();
  const reference = referenceTool();
  const image = reference ? state.reference?.image : frame?.image;
  if (!image) {
    sceneContext.clearRect(0, 0, scene.width, scene.height);
    return;
  }
  const nativeScale = state.zoom === "fit" ? null : Number(state.zoom);
  scene.parentElement.style.width = nativeScale ? `${image.width * nativeScale}px` : "";
  scene.parentElement.style.height = nativeScale ? `${image.height * nativeScale}px` : "";
  scene.style.aspectRatio = nativeScale ? `${image.width} / ${image.height}` : "";
  scene.classList.toggle("pixel-art", Math.max(image.width, image.height) <= 128);
  scene.classList.toggle("pan", state.panMode);
  scene.classList.toggle("panning", state.pan !== null);
  if (scene.width !== image.width || scene.height !== image.height) {
    scene.width = image.width;
    scene.height = image.height;
  }
  sceneContext.clearRect(0, 0, scene.width, scene.height);
  sceneContext.imageSmoothingEnabled = false;
  if (reference) {
    sceneContext.drawImage(image, 0, 0);
    if (state.showGuides) drawMark(sceneContext, state.reference.grip, state.reference.tip, "#188060");
    return;
  }
  if (state.view !== "layer") sceneContext.drawImage(image, 0, 0);
  if (state.view === "target") {
    if (frame.targetImage) {
      sceneContext.drawImage(frame.targetImage, 0, 0);
    } else if (frame.target && !frame.targetLoading) {
      frame.targetLoading = true;
      loadImage(frame.target).then((target) => {
        frame.targetImage = target;
        if (currentFrame() === frame && state.view === "target") drawScene();
      }).catch(() => {
        frame.targetLoading = false;
        if (currentFrame() === frame) setStatus("Could not load the review target.", true);
      });
    }
    return;
  }
  if (state.view !== "base") sceneContext.drawImage(equipmentFor(state.frame, state.adjustment), 0, 0);
  if (state.view === "layer" || state.playback !== null || !state.showGuides) return;
  if (state.useArm && byId("draw-arm").checked) drawArm(sceneContext, state.frame);
  const grip = state.adjustment?.grip ?? gripAt(state.frame);
  const guide = state.adjustment?.guide ?? guideAt(state.frame);
  const source = sourceGuide();
  const tip = !headwear && grip && guide && source ? [
    grip[0] + Math.cos(guide.angle) * guide.length * source.length,
    grip[1] + Math.sin(guide.angle) * guide.length * source.length,
  ] : null;
  drawMark(sceneContext, grip, tip, state.marks.has(state.frame) ? "#197655" : "#c47b0b");
}
function drawReferencePreview() {
  const image = state.reference?.image;
  const context = referencePreview.getContext("2d");
  context.clearRect(0, 0, referencePreview.width, referencePreview.height);
  if (!image) return;
  if (!thumbnailBounds.has(image)) {
    const source = canvasFor(image.width, image.height).getContext("2d");
    source.drawImage(image, 0, 0);
    const pixels = source.getImageData(0, 0, image.width, image.height).data;
    let left = image.width, top = image.height, right = 0, bottom = 0;
    for (let y = 0; y < image.height; y++) {
      for (let x = 0; x < image.width; x++) {
        if (pixels[4 * (y * image.width + x) + 3] < 8) continue;
        left = Math.min(left, x); top = Math.min(top, y);
        right = Math.max(right, x + 1); bottom = Math.max(bottom, y + 1);
      }
    }
    thumbnailBounds.set(image, right > left ? [left, top, right - left, bottom - top] :
      [0, 0, image.width, image.height]);
  }
  const [x, y, cropWidth, cropHeight] = thumbnailBounds.get(image);
  context.imageSmoothingEnabled = false;
  const scale = Math.min(76 / cropWidth, 76 / cropHeight);
  const width = cropWidth * scale, height = cropHeight * scale;
  context.drawImage(image, x, y, cropWidth, cropHeight, (96 - width) / 2, (96 - height) / 2, width, height);
}
function makeTimeline() {
  const timeline = byId("frames");
  timeline.replaceChildren();
  state.frames.forEach((item, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "frame-tile";
    button.title = item.name;
    button.setAttribute("aria-label", `Frame ${index + 1}, ${item.name}`);
    const image = document.createElement("img");
    image.src = item.url;
    image.alt = "";
    const number = document.createElement("span");
    number.textContent = String(index + 1).padStart(2, "0");
    const flag = document.createElement("i");
    flag.className = "thumb-indicator";
    button.append(image, number, flag);
    button.addEventListener("click", () => selectFrame(index));
    timeline.append(button);
  });
}
function updateButtons() {
  updateArm();
  const frame = currentFrame();
  const grip = gripAt(state.frame);
  const adjusting = Boolean(state.adjustment);
  const demo = state.demos.find((item) => item.id === state.demoId);
  const canReview = Boolean(demo?.review && state.reference?.url === demo.reference.url);
  byId("open-review").hidden = !canReview;
  byId("open-review").disabled = adjusting;
  byId("demo").disabled = adjusting;
  byId("base-files").disabled = adjusting;
  byId("sheet-form").inert = adjusting;
  byId("reference-file").disabled = adjusting;
  byId("undo-edit").disabled = adjusting || !state.undo.length;
  byId("redo-edit").disabled = adjusting || !state.redo.length;
  byId("adjust-fit").hidden = adjusting;
  byId("adjust-fit").disabled = state.fitting || !grip || !sourceGuide() || Boolean(state.activeStroke);
  byId("fit-controls").hidden = !adjusting;
  byId("inspector").classList.toggle("adjusting", adjusting);
  byId("shift-other-grips").disabled = state.marks.size <= Number(state.marks.has(state.frame));
  byId("pan-tool").disabled = !frame && !state.reference;
  byId("pan-tool").setAttribute("aria-pressed", String(state.panMode));
  byId("show-guides").disabled = !frame && !state.reference;
  byId("show-guides").setAttribute("aria-pressed", String(state.showGuides));
  byId("run-tracker").disabled = adjusting || !state.trackerAvailable || !state.marks.size ||
    state.frames.length < 2 || state.tracking || (headwear && state.marks.size === state.frames.length);
  byId("run-tracker").textContent = state.tracking ? "Tracking…" :
    headwear ? "Suggest head positions" : "Track with CoTracker3";
  byId("preview-track").disabled = adjusting || !state.tracked;
  byId("preview-track").setAttribute("aria-pressed", String(state.trackPreview));
  byId("next-mark").disabled = adjusting || !frame || state.marks.size >= state.frames.length;
  byId("clear-mark").disabled = adjusting || (!state.marks.has(state.frame) && !state.bladeMarks.has(state.frame));
  byId("undo-stroke").disabled = adjusting || !state.strokes.get(state.frame)?.length;
  byId("export-frame").disabled = adjusting || !grip || !sourceGuide() || Boolean(state.activeStroke);
  byId("export-zip").disabled = adjusting || !frame || !sourceGuide() || (!state.useArm && state.marks.size === 0) ||
    Boolean(state.activeStroke) || state.exporting;
  byId("save-marks").disabled = adjusting || !frame || !state.reference;
  byId("marks-file").disabled = adjusting || !frame || !state.reference;
  byId("learned-head-option").hidden = !headwear || !state.learnedHeadAvailable;
  byId("learned-head").disabled = adjusting || state.tracking;
  byId("approve-head-track").hidden = !headwear;
  byId("approve-head-track").disabled = adjusting || !state.tracked?.some((candidate, index) =>
    !state.marks.has(index) && candidate.point && !candidate.needs_review);
  byId("save-head-track").disabled = adjusting || !state.marks.size;
  byId("head-track-file").disabled = adjusting || !frame;
  byId("reference-edit").disabled = adjusting || !state.reference;
  byId("previous-frame").disabled = adjusting || !frame || state.frame === 0;
  byId("next-frame").disabled = adjusting || !frame || state.frame === state.frames.length - 1;
  byId("play").disabled = adjusting || state.frames.length < 2;
  byId("frames").inert = adjusting;
  for (const button of document.querySelectorAll("[data-tool]")) {
    const tool = button.dataset.tool;
    if (headwear && ["reference-tip", "direction"].includes(tool)) button.hidden = true;
    button.setAttribute("aria-pressed", String(!adjusting && !state.panMode && state.tool === tool));
    button.disabled = adjusting || (tool.startsWith("reference-") ? !state.reference :
      !frame || (["direction", "hide", "reveal"].includes(tool) && (!grip || !sourceGuide())));
  }
  for (const button of document.querySelectorAll("[data-view]")) {
    if (button.dataset.view === "target") button.hidden = adjusting || !canReview || !frame?.target;
    button.setAttribute("aria-pressed", String(button.dataset.view === state.view));
  }
  for (const button of document.querySelectorAll("[data-zoom]")) {
    button.disabled = referenceTool() ? !state.reference : !frame;
    button.setAttribute("aria-pressed", String(button.dataset.zoom === state.zoom));
  }
}
function refresh() {
  const frame = currentFrame();
  const ref = state.reference;
  const inReference = referenceTool();
  byId("workspace-name").textContent = inReference ? "Equipment reference" : state.name;
  byId("frame-name").textContent = inReference ? "Reference marks" :
    frame ? `Frame ${String(state.frame + 1).padStart(2, "0")} · ${frame.name.replace(/[-_]/g, " ")}` : "Load a frame to start";
  byId("frame-count").textContent = `${state.frames.length} frames`;
  byId("reference-size").textContent = ref ? `${ref.image.width} × ${ref.image.height}` : "";
  const image = inReference ? ref?.image : frame?.image;
  byId("resolution").textContent = image ? `${image.width} × ${image.height}` : "";
  const tracked = state.tracked?.[state.frame];
  const manual = state.marks.has(state.frame);
  const review = state.useArm ? armReview(state.frame) : tracked?.needs_review && !manual;
  const anchorName = headwear ? "head anchor" : "grip";
  byId("frame-state").textContent = review ? (review.tool === "direction" ? "Review tip" : `Review ${anchorName}`) :
    manual || state.bladeMarks.has(state.frame) ? "Marked" : state.useArm ? "Fitted" :
    state.trackPreview && tracked?.point ? "Tracked preview" : gripAt(state.frame) ? "Interpolated" : `No ${anchorName}`;
  byId("frame-state").classList.toggle("review", Boolean(review));
  byId("tracker-state").textContent = state.trackerAvailable ? "Local" : "Unavailable";
  const reviewCount = state.tracked?.filter((item) => item.needs_review).length || 0;
  byId("track-info").textContent = state.useArm ? "Fitted motion is active. Previewing a CoTracker track switches it off." :
    state.tracking ? "Comparing tracks from nearby marks…" :
    state.tracked ? `${reviewCount} frames flagged for review.` :
      frame && state.marks.size === state.frames.length ? "Every frame has an anchor mark." :
        state.marks.size ? `${state.marks.size} marked frames. Interpolation is active.` : `Mark a ${anchorName} to start a track.`;
  byId("canvas-hint").textContent = state.panMode ? "Drag the canvas to pan." :
    state.adjustment ? "Arrow keys move 1 px. Shift moves 5 px." :
      state.view === "target" ? "Review target. Switch to Composite to edit." : toolHints[state.tool];
  for (const [index, button] of [...byId("frames").children].entries()) {
    button.setAttribute("aria-current", String(state.frame === index));
    const flag = button.lastElementChild;
    flag.className = "thumb-indicator";
    if (armReview(index)) flag.classList.add("review");
    else if (state.marks.has(index) || state.bladeMarks.has(index)) flag.classList.add("marked");
    else if (!state.useArm && state.tracked?.[index]?.needs_review) flag.classList.add("review");
  }
  drawScene();
  drawReferencePreview();
  updateButtons();
}
function scrollToFrame() {
  byId("frames").children[state.frame]?.scrollIntoView({block: "nearest", inline: "nearest"});
}
function selectFrame(index) {
  if (!state.frames.length || state.adjustment) return;
  state.frame = Math.max(0, Math.min(index, state.frames.length - 1));
  state.activeStroke = null;
  if (referenceTool()) state.tool = "grip";
  if (["direction", "hide", "reveal"].includes(state.tool) && !gripAt(state.frame)) state.tool = "grip";
  refresh();
  scrollToFrame();
}
function suggestedFrame() {
  const candidates = state.frames.map((_, index) => index).filter((index) => !state.marks.has(index));
  if (!candidates.length) return null;
  const marked = [...state.marks.keys()];
  const ranked = candidates.map((index) => {
    const track = state.tracked?.[index];
    const separation = marked.length ? Math.min(...marked.map((mark) => Math.abs(index - mark))) :
      state.frames.length - Math.abs(index - Math.floor(state.frames.length / 2));
    return {index, priority: (track?.needs_review ? 100 : 0) + (track?.agreement || 0) + separation};
  });
  return ranked.reduce((best, item) => item.priority > best.priority ? item : best).index;
}
function pointerPoint(event) {
  const rect = scene.getBoundingClientRect();
  const scale = Math.min(rect.width / scene.width, rect.height / scene.height);
  const x = (event.clientX - rect.left - (rect.width - scene.width * scale) / 2) / scale;
  const y = (event.clientY - rect.top - (rect.height - scene.height * scale) / 2) / scale;
  if (x < 0 || y < 0 || x >= scene.width || y >= scene.height) return null;
  return [Math.floor(x) + 0.5, Math.floor(y) + 0.5];
}
function activeCursor(event) {
  const point = pointerPoint(event);
  byId("cursor-position").textContent = point ? `x ${Math.floor(point[0])}, y ${Math.floor(point[1])}` : "";
  return point;
}
function download(blob, name) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function matchesPoint(point, width, height) {
  return Array.isArray(point) && point.length === 2 && point.every(Number.isFinite) &&
    point[0] >= 0 && point[0] < width && point[1] >= 0 && point[1] < height;
}
function validateMap(raw, valueValid) {
  if (!Array.isArray(raw)) throw new Error("The marks file has an invalid format.");
  const validated = new Map();
  for (const entry of raw) {
    if (!Array.isArray(entry) || entry.length !== 2 || !Number.isInteger(entry[0]) ||
      entry[0] < 0 || entry[0] >= state.frames.length || !valueValid(entry[1])) {
      throw new Error("The marks file contains an invalid frame or point.");
    }
    validated.set(...entry);
  }
  return validated;
}
function animationIdentity() {
  const image = state.frames[0].image;
  return {names: state.frames.map((frame) => frame.name), size: [image.width, image.height], baseKey: state.baseKey};
}
function validateAnimation(project) {
  const size = [state.frames[0].image.width, state.frames[0].image.height];
  // Older handheld PNG sequences stored only filenames and dimensions.
  const legacy = !headwear && !state.sheet && !project?.arm && project?.baseKey == null;
  if (project?.version !== 1 || project.names?.length !== state.frames.length ||
      !state.frames.every((frame, index) => frame.name === project.names[index]) ||
      project.size?.[0] !== size[0] || project.size?.[1] !== size[1] ||
      (!legacy && project.baseKey !== state.baseKey)) {
    throw new Error("Load the same base frames before reopening this marks file.");
  }
  return size;
}
function restoreMarks(project) {
  const size = validateAnimation(project);
  if ((project.workflow === "headwear") !== headwear) throw new Error("Open this marks file in its original workflow.");
  const ref = state.reference;
  const referenceSize = [ref.image.width, ref.image.height];
  if (project.reference?.size?.[0] !== referenceSize[0] || project.reference?.size?.[1] !== referenceSize[1] ||
      ![project.reference.grip, project.reference.tip].every(
        (point) => point === null || matchesPoint(point, ...referenceSize)
      )) throw new Error("Load the same equipment PNG before reopening these marks.");
  const marks = validateMap(project.marks, (point) => matchesPoint(point, ...size));
  const blades = validateMap(project.bladeMarks, (guide) => Number.isFinite(guide?.angle) &&
    Number.isFinite(guide?.length) && guide.length > 0);
  const arm = !headwear && project.arm ? validateArm(project.arm) : null;
  const strokes = validateMap(project.strokes, (items) => Array.isArray(items) && items.every((stroke) =>
    typeof stroke?.erase === "boolean" && Number.isFinite(stroke.width) && stroke.width > 0 &&
    stroke.width <= 18 && Array.isArray(stroke.points) && stroke.points.every((point) => matchesPoint(point, ...size))));
  rememberEdit();
  state.armRevision++;
  state.arm = arm;
  state.useArm = Boolean(arm && project.useArm === true);
  state.marks = marks;
  state.bladeMarks = blades;
  state.strokes = strokes;
  state.reference.grip = project.reference.grip;
  state.reference.tip = project.reference.tip;
  invalidateTrack();
  refresh();
}

scene.addEventListener("pointerdown", (event) => {
  if (state.pan || state.activeStroke) return;
  if (event.button === 1 || (event.button === 0 && state.panMode)) {
    event.preventDefault();
    const stage = byId("stage");
    state.pan = {pointerId: event.pointerId, x: event.clientX, y: event.clientY,
                 left: stage.scrollLeft, top: stage.scrollTop};
    scene.setPointerCapture(event.pointerId);
    drawScene();
    return;
  }
  if (event.button !== 0 || state.adjustment) return;
  if (state.view === "target" && !referenceTool()) return;
  const point = activeCursor(event);
  if (!point) return;
  if (referenceTool() && state.reference) {
    rememberEdit();
    if (state.tool === "reference-grip") {
      state.reference.grip = point;
      state.tool = headwear || state.reference.tip ? "grip" : "reference-tip";
    } else {
      state.reference.tip = point;
      state.tool = state.reference.grip ? "grip" : "reference-grip";
    }
    setStatus("Reference mark saved.");
  } else if (state.tool === "grip" && currentFrame()) {
    rememberEdit();
    state.marks.set(state.frame, point);
    invalidateTrack();
    setStatus(headwear ? "Head anchor marked." : state.useArm ? "Grip corrected. Nearby fits updated." :
      "Grip marked. Track again to update the surrounding frames.");
  } else if (state.tool === "direction" && gripAt(state.frame) && sourceGuide()) {
    const guide = direction(gripAt(state.frame), point);
    if (guide.length < 1) return;
    rememberEdit();
    state.bladeMarks.set(state.frame, {angle: guide.angle, length: guide.length / sourceGuide().length});
    setStatus("Blade direction and length marked.");
  } else if (["hide", "reveal"].includes(state.tool) && gripAt(state.frame) && sourceGuide()) {
    state.activeStroke = {frame: state.frame, pointerId: event.pointerId,
                          erase: state.tool === "reveal", width: state.brush, points: [point]};
    scene.setPointerCapture(event.pointerId);
  }
  refresh();
});
scene.addEventListener("pointermove", (event) => {
  if (state.pan?.pointerId === event.pointerId) {
    byId("stage").scrollTo(
      state.pan.left + state.pan.x - event.clientX,
      state.pan.top + state.pan.y - event.clientY,
    );
    return;
  }
  const point = activeCursor(event);
  const stroke = state.activeStroke;
  if (!stroke || event.pointerId !== stroke.pointerId || !point || distance(point, stroke.points.at(-1)) < 0.5) return;
  stroke.points.push(point);
  drawScene();
});
function finishPointer(event) {
  if (state.pan?.pointerId === event.pointerId) {
    state.pan = null;
    drawScene();
    return;
  }
  const active = state.activeStroke;
  if (!active || event.pointerId !== active.pointerId) return;
  const {frame, erase, width, points} = active;
  rememberEdit();
  const strokes = state.strokes.get(frame) || [];
  strokes.push({erase, width, points});
  state.strokes.set(frame, strokes);
  state.activeStroke = null;
  refresh();
}
scene.addEventListener("pointerup", finishPointer);
scene.addEventListener("pointercancel", finishPointer);
scene.addEventListener("pointerleave", () => { byId("cursor-position").textContent = ""; });

for (const button of document.querySelectorAll("[data-tool]")) {
  button.addEventListener("click", () => {
    stopPlayback();
    state.tool = button.dataset.tool;
    state.panMode = false;
    state.showGuides = true;
    if (state.view === "target") state.view = "composite";
    if (["hide", "reveal"].includes(state.tool)) state.view = "composite";
    refresh();
  });
}
for (const button of document.querySelectorAll("[data-view]")) {
  button.addEventListener("click", () => {
    state.view = button.dataset.view;
    if (referenceTool()) state.tool = "grip";
    refresh();
  });
}
function setZoom(zoom) {
  stopPlayback();
  state.zoom = zoom;
  refresh();
  const stage = byId("stage");
  if (zoom === "fit") {
    stage.scrollTo(0, 0);
    return;
  }
  const focus = (referenceTool() ? state.reference?.grip : state.adjustment?.grip ?? gripAt(state.frame)) ||
    [scene.width / 2, scene.height / 2];
  const sceneRect = scene.getBoundingClientRect();
  const stageRect = stage.getBoundingClientRect();
  const scale = Number(zoom);
  stage.scrollTo(
    stage.scrollLeft + sceneRect.left - stageRect.left + focus[0] * scale - stage.clientWidth / 2,
    stage.scrollTop + sceneRect.top - stageRect.top + focus[1] * scale - stage.clientHeight / 2,
  );
}
for (const button of document.querySelectorAll("[data-zoom]")) {
  button.addEventListener("click", () => setZoom(button.dataset.zoom));
}
byId("adjust-fit").addEventListener("click", beginAdjustment);
byId("cancel-fit").addEventListener("click", () => finishAdjustment(false));
byId("apply-fit").addEventListener("click", () => finishAdjustment(true));
for (const button of document.querySelectorAll("[data-fit]")) {
  button.addEventListener("click", () => adjustFit(button.dataset.fit));
}
byId("demo").addEventListener("change", (event) => loadDemo(event.target.value).catch((error) =>
  setStatus(error.message, true)));
byId("open-review").addEventListener("click", () => openReview().catch((error) =>
  setStatus(error.message, true)));
byId("pan-tool").addEventListener("click", () => {
  stopPlayback();
  state.panMode = !state.panMode;
  refresh();
});
byId("show-guides").addEventListener("click", () => {
  state.showGuides = !state.showGuides;
  refresh();
});
byId("undo-edit").addEventListener("click", () => stepHistory(false));
byId("redo-edit").addEventListener("click", () => stepHistory(true));
byId("sheet-file").addEventListener("change", (event) => {
  byId("sheet-filename").textContent = event.target.files[0]?.name || "";
});
byId("sheet-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = byId("sheet-file").files[0];
  const revision = ++state.loadRevision;
  try {
    const {frames, sheet, baseKey} = await importSheet(file, new FormData(event.currentTarget));
    if (revision !== state.loadRevision) return;
    replaceFrames(frames, file.name, null, {sheet, baseKey});
    byId("demo").value = "";
    setStatus(`Loaded ${frames.length} cells from the spritesheet.`);
    refresh();
  } catch (error) {
    if (revision === state.loadRevision) setStatus(error.message, true);
  }
});
byId("base-files").addEventListener("change", async (event) => {
  const files = [...event.target.files].sort((a, b) => a.name.localeCompare(b.name, undefined, {numeric: true}));
  if (!files.length) return;
  const revision = ++state.loadRevision;
  try {
    if (files.length > 120 || files.reduce((total, file) => total + file.size, 0) > 32 * 1024 * 1024) {
      throw new Error("Load at most 120 PNG frames and 32 MB of images.");
    }
    const frames = await Promise.all(files.map(fromFile));
    const baseKey = await fingerprint(new TextEncoder().encode(frames.map((frame) => frame.url).join("\n")));
    if (revision !== state.loadRevision) return;
    if (frames.some((frame) => frame.image.width !== frames[0].image.width ||
        frame.image.height !== frames[0].image.height)) throw new Error("All base frames must share a canvas size.");
    replaceFrames(frames, "Imported animation", null, {baseKey});
    byId("demo").value = "";
    setStatus("Base frames loaded in filename order.");
    refresh();
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    event.target.value = "";
  }
});
byId("reference-file").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  const revision = ++state.loadRevision;
  try {
    const reference = await fromFile(file);
    if (revision !== state.loadRevision) return;
    stopPlayback();
    state.armRevision++;
    state.reference = {...reference, grip: null, tip: null};
    if (headwear || state.arm) state.strokes.clear();
    if (!headwear && !state.arm) state.bladeMarks.clear();
    state.undo = [];
    state.redo = [];
    state.frames.forEach((frame) => { delete frame.guide; });
    state.tool = "reference-grip";
    state.view = "composite";
    state.showGuides = true;
    state.panMode = false;
    setStatus(headwear ? "Set the new item’s anchor. Existing head marks are ready to reuse." :
      state.arm ? "Fitted motion retained. Set the new grip and tip. Item-specific brush strokes were cleared." :
      "Mark the grip and tip on the equipment image.");
    refresh();
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    event.target.value = "";
  }
});
byId("reference-edit").addEventListener("click", () => {
  stopPlayback();
  state.tool = referenceTool() ? "grip" : "reference-grip";
  state.panMode = false;
  state.showGuides = true;
  refresh();
});
byId("clear-mark").addEventListener("click", () => {
  rememberEdit();
  state.marks.delete(state.frame);
  state.bladeMarks.delete(state.frame);
  invalidateTrack();
  refresh();
});
byId("undo-stroke").addEventListener("click", () => {
  rememberEdit();
  state.strokes.get(state.frame)?.pop();
  refresh();
});
byId("brush").addEventListener("input", (event) => {
  state.brush = Number(event.target.value);
  byId("brush-size").value = `${state.brush} px`;
});
byId("next-mark").addEventListener("click", () => {
  const index = suggestedFrame();
  if (index === null) return;
  stopPlayback();
  selectFrame(index);
  state.tool = "grip";
  state.panMode = false;
  state.view = "composite";
  state.showGuides = true;
  setStatus(state.tracked?.[index]?.needs_review ?
    "Review this anchor. The estimates disagree or the anchor was hard to see." :
    "This frame is far from an existing anchor mark.");
  refresh();
});
byId("run-tracker").addEventListener("click", async () => {
  stopPlayback();
  const revision = state.trackRevision;
  const payload = {marks: entries(state.marks).map(([frame, point]) => ({frame, point}))};
  if (state.demoId) payload.demo = state.demoId;
  else payload.frames = state.frames.map((frame) => frame.url);
  if (headwear) payload.learned = byId("learned-head").checked;
  state.tracking = true;
  setStatus(headwear ? "Estimating head positions locally." :
    "Running CoTracker3 locally. A short clip can take up to a minute on CPU.");
  refresh();
  try {
    const result = await (await request(headwear ? "/api/headwear" : "/api/track", payload)).json();
    if (revision === state.trackRevision && result.points.length === state.frames.length) {
      state.tracked = result.points;
      if (headwear) state.trackPreview = true;
      setStatus(headwear ? "Head positions are ready to review. Amber frames need a manual check." :
        "Tracking complete. Preview the track and review the amber frames.");
    } else {
      setStatus("The marks changed during tracking. Run tracking again for the current marks.");
    }
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    state.tracking = false;
    refresh();
  }
});
byId("approve-head-track").addEventListener("click", () => {
  const approved = state.tracked.flatMap(({point, needs_review}, index) =>
    point && !needs_review && !state.marks.has(index) ? [[index, point]] : []);
  if (!approved.length) return;
  rememberEdit();
  for (const [index, point] of approved) state.marks.set(index, point);
  invalidateTrack();
  setStatus(`Saved ${approved.length} head positions to the placement track.`);
  refresh();
});
byId("preview-track").addEventListener("click", () => {
  state.trackPreview = !state.trackPreview;
  if (state.trackPreview) state.useArm = false;
  setStatus(state.trackPreview ? "Showing visible tracked grips. Flagged frames use interpolation." :
    "Showing marked-keyframe interpolation.");
  refresh();
});
byId("previous-frame").addEventListener("click", () => { stopPlayback(); selectFrame(state.frame - 1); });
byId("next-frame").addEventListener("click", () => { stopPlayback(); selectFrame(state.frame + 1); });
byId("play").addEventListener("click", () => {
  if (state.playback !== null) { stopPlayback(); refresh(); return; }
  state.playback = setInterval(() => selectFrame((state.frame + 1) % state.frames.length), state.sheet?.duration ?? 125);
  byId("play").textContent = "Pause";
  refresh();
});
byId("export-frame").addEventListener("click", () => {
  equipmentFor(state.frame).toBlob((blob) => {
    if (blob) download(blob, `equipment-${String(state.frame + 1).padStart(3, "0")}.png`);
  });
  setStatus("Exported the transparent equipment layer.");
});
byId("export-zip").addEventListener("click", async () => {
  stopPlayback();
  state.exporting = true;
  refresh();
  try {
    const frames = state.frames.map((_, index) => equipmentFor(index).toDataURL("image/png"));
    const response = await request("/api/export", {frames, sheet: state.sheet});
    download(await response.blob(), "equipment-layers.zip");
    setStatus(`Exported ${frames.length} transparent equipment layers.`);
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    state.exporting = false;
    refresh();
  }
});
byId("save-marks").addEventListener("click", () => {
  const reference = state.reference;
  const project = {
    version: 1, ...animationIdentity(), workflow: headwear ? "headwear" : "handheld",
    ...(state.arm ? {arm: state.arm, useArm: state.useArm} : {}),
    reference: {size: [reference.image.width, reference.image.height], grip: reference.grip, tip: reference.tip},
    marks: entries(state.marks), bladeMarks: entries(state.bladeMarks), strokes: entries(state.strokes),
  };
  download(new Blob([JSON.stringify(project, null, 2)], {type: "application/json"}), "grip-marks.json");
});
byId("save-head-track").addEventListener("click", () => {
  const rotations = entries(state.bladeMarks).map(([index, {angle}]) => [index, angle]);
  const placement = {version: 1, kind: "headwear-placement", ...animationIdentity(), marks: entries(state.marks), rotations};
  download(new Blob([JSON.stringify(placement, null, 2)], {type: "application/json"}), "headwear-placement.json");
});
byId("head-track-file").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  const revision = state.loadRevision;
  try {
    const placement = JSON.parse(await file.text());
    if (revision !== state.loadRevision) return;
    if (placement?.kind !== "headwear-placement" || !placement.baseKey) throw new Error("Choose a headwear placement file.");
    const size = validateAnimation(placement);
    const marks = validateMap(placement.marks, (point) => matchesPoint(point, ...size));
    const rotations = validateMap(placement.rotations ?? [], (angle) => Number.isFinite(angle));
    if (!marks.size) throw new Error("The placement has no head marks.");
    rememberEdit();
    state.marks = marks;
    state.bladeMarks = new Map([...rotations].map(([index, angle]) => [index, {angle: angleDelta(0, angle), length: 1}]));
    invalidateTrack();
    setStatus(`Reopened ${marks.size} head positions.`);
    refresh();
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    event.target.value = "";
  }
});
byId("marks-file").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  try {
    restoreMarks(JSON.parse(await file.text()));
    setStatus(state.arm ? "Fitted motion and marks loaded." : "Marks loaded. Run tracking to recompute the grip track.");
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    event.target.value = "";
  }
});
document.addEventListener("keydown", (event) => {
  if (state.adjustment) {
    if (event.key === "Escape") {
      event.preventDefault();
      finishAdjustment(false);
    } else if (event.key.startsWith("Arrow") && !event.altKey && !event.ctrlKey && !event.metaKey &&
               !["INPUT", "SELECT", "TEXTAREA"].includes(event.target.tagName)) {
      event.preventDefault();
      adjustFit(event.key.slice(5).toLowerCase(), event.shiftKey ? 5 : 1);
    }
    return;
  }
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z" &&
      !["INPUT", "SELECT", "TEXTAREA"].includes(event.target.tagName)) {
    if (stepHistory(event.shiftKey)) event.preventDefault();
    return;
  }
  if (event.altKey || event.ctrlKey || event.metaKey ||
      ["INPUT", "SELECT", "BUTTON"].includes(event.target.tagName)) return;
  if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
    event.preventDefault();
    stopPlayback();
    selectFrame(state.frame + (event.key === "ArrowLeft" ? -1 : 1));
  }
  if (event.code === "Space" && !byId("play").disabled) {
    event.preventDefault();
    byId("play").click();
  }
});

byId(headwear ? "headwear-workflow" : "handheld-workflow").setAttribute("aria-current", "page");
if (headwear) {
  byId("examples").hidden = true;
  byId("tracking-title").textContent = "Head placement";
  byId("track-info").textContent = "Mark the head on a clear frame to start.";
  byId("headwear-track-files").hidden = false;
  for (const button of document.querySelectorAll('[data-fit="shorter"], [data-fit="longer"]')) button.hidden = true;
  byId("blade-fit-controls").classList.add("rotation-only");
  byId("shift-other-grips").parentElement.lastChild.textContent = " Apply shift to other head marks";
  byId("preview-track").textContent = "Preview head positions";
  document.querySelector('[data-tool="reference-grip"]').textContent = "Set item anchor";
  document.querySelector('[data-tool="grip"]').textContent = "Mark head anchor";
  scene.setAttribute("aria-label", "Sprite preview. Click to mark the selected headwear attachment point.");
}
refresh();
request("/api/demos").then((response) => response.json()).then(async ({demos, tracker_available, learned_head_available, skeleton_available}) => {
  state.demos = demos;
  state.trackerAvailable = headwear || tracker_available;
  state.learnedHeadAvailable = learned_head_available;
  state.armAvailable = skeleton_available;
  if (headwear) {
    refresh();
    return;
  }
  for (const demo of demos) byId("demo").add(new Option(demo.name, demo.id));
  if (demos.length && !state.frames.length && state.loadRevision === 0) {
    const review = new URLSearchParams(location.search).get("review");
    const selected = demos.find((demo) => demo.id === review && demo.review) || demos[0];
    byId("demo").value = selected.id;
    await loadDemo(selected.id, selected.id === review);
  } else {
    refresh();
  }
}).catch((error) => setStatus(error.message, true));

function bracketedGrip(index) {
  let left = 1, right = 1;
  while (left < 4 && !state.marks.has(index - left)) left++;
  while (right < 4 && !state.marks.has(index + right)) right++;
  return left + right <= 4;
}

// Keep the estimated motion immutable. Interpolate edits as local residuals
// so a correction doesn't flatten a swing or rotate the entire clip.
function armCorrection(index, marks, residual, angular = false) {
  const keys = entries(marks);
  const segment = enclosing(keys, index);
  if (!segment) return [0, 0];
  const [left, right, t] = segment;
  const offset = ([i, value]) => residual(state.arm[i], value);
  const a = offset(keys[left]);
  const b = offset(keys[right]);
  const distance = Math.min(Math.abs(index - keys[left][0]), Math.abs(index - keys[right][0]));
  const weight = 1 - Math.min(1, distance / 4);
  if (left === right || keys[right][0] - keys[left][0] > 7) {
    return (t > 0.5 ? b : a).map(x => x * weight);
  }
  return [a[0] + t * (angular ? angleDelta(a[0], b[0]) : b[0] - a[0]), a[1] + t * (b[1] - a[1])];
}

function validateArm(poses) {
  const pair = p => Array.isArray(p) && p.length === 2 && p.every(Number.isFinite);
  if (!Array.isArray(poses) || poses.length !== state.frames.length || !poses.every(p =>
    pair(p?.point) && Array.isArray(p.arm) && p.arm.length === 3 && p.arm.every(pair) &&
    [p.angle, p.length, p.width, p.gripGap, p.angleGap].every(Number.isFinite) &&
    p.length > 0 && p.width > 0 && p.gripGap >= 0 && p.angleGap >= 0 &&
    typeof p.weak === "boolean" && typeof p.outside === "boolean")) {
    throw new Error("The fitted motion does not match these frames.");
  }
  return poses;
}

function armReview(index) {
  if (!state.useArm) return null;
  const p = state.arm[index];
  const image = state.frames[index].image;
  if (!state.marks.has(index) && !bracketedGrip(index)) {
    if (p.outside) return {tool: "grip", message: "Fitted grip is outside the frame."};
    if (p.gripGap > Math.max(image.width, image.height) * 0.02) {
      return {tool: "grip", message: `Grip estimates differ by ${p.gripGap.toFixed(1)} px.`};
    }
  }
  if (!state.bladeMarks.has(index)) {
    if (p.angleGap > 15) return {tool: "direction", message: `Direction estimates differ by ${Math.round(p.angleGap)}°.`};
    if (p.weak) return {tool: "direction", message: "The silhouette gives little evidence of wrist rotation."};
  }
  return null;
}

function drawArm(context, index) {
  const pose = state.arm[index];
  const scale = Math.max(scene.width, scene.height) / 96;
  context.save();
  context.lineJoin = "round";
  context.lineCap = "round";
  context.beginPath();
  const points = [...pose.arm, pose.point];
  points.forEach(([x, y], i) => i ? context.lineTo(x, y) : context.moveTo(x, y));
  for (const [width, color] of [[1.15, "#102e35"], [0.55, "#72e0ff"]]) {
    context.lineWidth = scale * width;
    context.strokeStyle = color;
    context.stroke();
  }
  for (const [x, y] of pose.arm) {
    context.beginPath();
    context.arc(x, y, scale * 1.15, 0, Math.PI * 2);
    context.fillStyle = "#72e0ff";
    context.fill();
    context.strokeStyle = "#102e35";
    context.stroke();
  }
  context.restore();
}

function updateArm() {
  if (headwear) return;
  const demo = state.demos.find(d => d.id === state.demoId);
  const ready = state.neutral || demo?.hasNeutral;
  const locked = Boolean(state.adjustment || state.fitting);
  byId("arm-fit").hidden = false;
  byId("neutral-body").disabled = locked || !state.frames.length || !state.armAvailable;
  byId("neutral-info").textContent = !state.armAvailable ? "Local solver unavailable. See the Grip Studio setup guide." :
    !ready ? "Load a bare body in the neutral pose on the same canvas as the animation." :
    (state.neutral?.name || "Example neutral body") + (sourceGuide() ? "" : " · Set the equipment grip and tip.");
  byId("fit-arm").disabled = locked || !state.armAvailable || !ready || !sourceGuide() || state.frames.length < 2;
  byId("fit-arm").textContent = state.fitting ? "Fitting skeleton…" : "Fit grip & direction";
  byId("arm-options").hidden = !state.arm;
  byId("arm-warning").hidden = !state.useArm || state.marks.size === state.frames.length;
  byId("use-arm").checked = state.useArm;
  byId("use-arm").disabled = locked || !sourceGuide();
  byId("draw-arm").disabled = !state.useArm;
  const issues = state.frames.filter((_, i) => armReview(i)).length;
  const issue = armReview(state.frame);
  byId("review-arm").disabled = locked || !issues || !sourceGuide();
  byId("review-arm").textContent = !state.useArm ? "Review next" :
    issues ? `Review next · ${issues} flagged` : "No pending flags";
  byId("arm-info").dataset.review = String(Boolean(issue));
  const interpolated = state.useArm && !state.marks.has(state.frame) && bracketedGrip(state.frame);
  byId("arm-info").textContent = issue?.message || (interpolated ? "Grip interpolated between nearby marks. Direction follows the fit and tip edits." :
    state.useArm ? "Fitted motion is active. Hand edits take priority." : "Fitted motion is off.");
}

byId("neutral-body").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  const revision = ++state.armRevision;
  try {
    const neutral = await fromFile(file);
    if (revision !== state.armRevision) return;
    const image = state.frames[0].image;
    if (image.width !== neutral.image.width || image.height !== neutral.image.height) {
      throw new Error("The neutral body and animation must share a canvas size.");
    }
    rememberEdit();
    state.neutral = neutral;
    state.useArm = false;
    state.arm = null;
    setStatus("Neutral body loaded. Fit the right hand when the equipment is marked.");
    refresh();
  } catch (error) {
    setStatus(error.message, true);
  } finally { event.target.value = ""; }
});

byId("fit-arm").addEventListener("click", async () => {
  stopPlayback();
  const revision = ++state.armRevision;
  const payload = state.demoId ? {demo: state.demoId} : {frames: state.frames.map(f => f.url)};
  if (state.neutral) payload.neutral = state.neutral.url;
  state.fitting = true;
  setStatus("Fitting the right arm locally. This can take a minute. You can still add marks.");
  refresh();
  try {
    const result = await (await request("/api/skeleton", payload)).json();
    if (revision !== state.armRevision) return;
    const poses = validateArm(result.poses);
    rememberEdit();
    state.arm = poses;
    state.useArm = true;
    state.trackPreview = false;
    state.showGuides = true;
    state.view = "composite";
    state.tool = "grip";
    state.panMode = false;
    setStatus(`Fitted ${poses.length} frames. Kept ${state.marks.size} grip marks and ${state.bladeMarks.size} direction marks. Review amber frames before export.`);
  } catch (error) {
    if (revision === state.armRevision) setStatus(error.message, true);
  } finally {
    state.fitting = false;
    refresh();
  }
});

byId("use-arm").addEventListener("change", event => {
  state.useArm = event.target.checked;
  state.trackPreview = false;
  if (!gripAt(state.frame) && !referenceTool()) state.tool = "grip";
  setStatus(state.useArm ? "Preview and export use the fitted motion and your corrections." :
    "Fitted motion off. Preview and export use the original marks and guides.");
  refresh();
});
byId("draw-arm").addEventListener("change", () => {
  if (byId("draw-arm").checked) state.showGuides = true;
  refresh();
});
byId("review-arm").addEventListener("click", () => {
  stopPlayback();
  for (let step = 1; step <= state.frames.length; step++) {
    const index = (state.frame + step) % state.frames.length;
    const issue = armReview(index);
    if (!issue) continue;
    selectFrame(index);
    state.view = "composite";
    state.panMode = false;
    state.showGuides = true;
    state.tool = issue.tool;
    setStatus(issue.message + " " + toolHints[issue.tool]);
    refresh();
    break;
  }
});
