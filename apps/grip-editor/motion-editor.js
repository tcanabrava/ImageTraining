"use strict";

const byId = (id) => document.getElementById(id);
const scene = byId("scene");
const context = scene.getContext("2d");
const state = {
  motion: null, base: null, reference: null, frames: [], frame: 0, originalOffsets: [], originalAngles: [], originalLayering: [], undo: [],
  originalArtwork: [], originalStretch: [], poseImages: new Map(), sharedShift: [0, 0], layer: null, preview: null, view: "composite", exporting: false,
  guide: null, guideMarks: new Map(),
};
const loadRevisions = {motion: 0, base: 0, reference: 0};
const moves = {left: [-1, 0], right: [1, 0], up: [0, -1], down: [0, 1]};
const pngPrefix = "data:image/png;base64,";

function status(message, error = false) {
  byId("status").textContent = message;
  byId("status").classList.toggle("error", error);
}

function dataUrl(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error("Could not read the file."));
    reader.readAsDataURL(blob);
  });
}

async function loadPng(blob, name, maximum) {
  if (!blob.size || blob.size > 32 * 1024 * 1024) throw new Error("Choose a PNG up to 32 MB.");
  const url = await dataUrl(blob);
  if (!url.startsWith(pngPrefix)) throw new Error("Choose a PNG image.");
  const image = await createImageBitmap(blob).catch(() => { throw new Error("Could not read this PNG."); });
  if (Math.min(image.width, image.height) < 2 || Math.max(image.width, image.height) > maximum) {
    image.close();
    throw new Error(`PNG dimensions must be between 2 and ${maximum} pixels.`);
  }
  return {url, image, name};
}

function validateMotion(motion) {
  const size = motion?.frame_size;
  const point = (p) => Array.isArray(p) && p.length === 2 && p.every(Number.isFinite);
  const slots = motion?.pose_references === undefined ? {} : motion.pose_references;
  const grip = (p) => point(p) && p.every((value, axis) => value >= 0 && value < size[axis]);
  if (motion?.schema_version !== 1 || !point(size) ||
      !size.every((value) => Number.isInteger(value) && 2 <= value && value <= 512) ||
      !grip(motion.source_grip_px) ||
      ![motion.mirror_reference, motion.behind_body].every((value) => typeof value === "boolean") ||
      !slots || typeof slots !== "object" || Array.isArray(slots) || !Object.entries(slots).every(([name, meta]) =>
        name !== "default" && /^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$/.test(name) && grip(meta?.grip_px) && Number.isFinite(meta.angle_degrees)) ||
      !Array.isArray(motion.frames) || !motion.frames.length || motion.frames.length > 120 ||
      !motion.frames.every((record) => point(record?.xy) && record.xy.every((n) => Number.isInteger(n) && n >= 0) &&
        Number.isInteger(record.duration_ms) && record.duration_ms > 0 && point(record.offset_px) &&
        Number.isFinite(record.angle_degrees) && (record.behind_body === undefined || typeof record.behind_body === "boolean") &&
        (record.axis_scale === undefined || (Number.isFinite(record.axis_scale) && record.axis_scale > 0 && Number.isFinite(record.axis_degrees))) &&
        (record.pose_reference == null || (typeof record.pose_reference === "string" && Object.hasOwn(slots, record.pose_reference))))) {
    throw new Error("Choose a valid version 1 rigid motion profile.");
  }
  return motion;
}

function cropFrames(base, motion) {
  if (!base || !motion) return [];
  const [width, height] = motion.frame_size;
  const occupied = [];
  return motion.frames.map(({xy: [x, y]}, index) => {
    if (x + width > base.image.width || y + height > base.image.height ||
        occupied.some(([left, top]) => x < left + width && left < x + width && y < top + height && top < y + height)) {
      throw new Error(`Frame ${index + 1} overlaps another frame or falls outside the base spritesheet.`);
    }
    occupied.push([x, y]);
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    canvas.getContext("2d").drawImage(base.image, x, y, width, height, 0, 0, width, height);
    return canvas;
  });
}

function makeTimeline() {
  byId("frames").replaceChildren(...state.frames.map((canvas, index) => {
    const tile = document.createElement("button");
    tile.type = "button";
    tile.className = "frame-tile";
    tile.setAttribute("aria-label", `Frame ${index + 1}`);
    const image = document.createElement("img");
    image.src = canvas.toDataURL("image/png");
    image.alt = "";
    const number = document.createElement("span");
    number.textContent = String(index + 1).padStart(2, "0");
    tile.append(image, number);
    tile.addEventListener("click", () => selectFrame(index));
    return tile;
  }));
}

function referenceReady() {
  return state.frames.length > 0 && state.reference &&
    state.motion.frame_size.every((size, axis) => size === (axis ? state.reference.image.height : state.reference.image.width));
}

function ready(records = [state.motion?.frames[state.frame]]) {
  return referenceReady() && records.every((record) => !record.pose_reference || state.poseImages.has(record.pose_reference));
}

function artworkPayload(records) {
  const names = new Set(records.map(({pose_reference}) => pose_reference).filter(Boolean));
  return Object.fromEntries([...names].map((name) => [name, state.poseImages.get(name).url]));
}

function updateArtworkChoices(record) {
  const names = Object.keys(state.motion?.pose_references ?? {});
  for (const [selectId, labelId, selected] of [
    ["reference-target", "reference-target-label", byId("reference-target").value],
    ["frame-artwork", "frame-artwork-label", record?.pose_reference ?? ""],
  ]) {
    const select = byId(selectId);
    select.replaceChildren(new Option("Default artwork", ""), ...names.map((name) => new Option(name, name)));
    select.value = names.includes(selected) ? selected : "";
    select.hidden = byId(labelId).hidden = names.length === 0;
  }
  byId("frame-artwork").disabled = !record;
  const selected = byId("reference-target").value;
  byId("reference-filename").textContent = (selected ? state.poseImages.get(selected) : state.reference)?.name ?? "";
}

// Match the renderer's round-to-even behavior at half pixels.
function pixel(value) {
  const lower = Math.floor(value);
  return value - lower === 0.5 ? lower + Math.abs(lower % 2) : Math.round(value);
}

function shiftedOffset(offset, shift, continuous = false) {
  return offset.map((value, axis) => shift[axis] ? (continuous ? value : pixel(value)) + shift[axis] : value);
}

function sharedOffset(index) {
  return shiftedOffset(state.originalOffsets[index], state.sharedShift, state.originalStretch[index].axis_scale !== undefined);
}

function frameShift(index) {
  const expected = sharedOffset(index);
  return state.motion.frames[index].offset_px.map((value, axis) => pixel(value) - pixel(expected[axis]));
}

function frameBehindBody(record) {
  return record?.behind_body ?? state.motion?.behind_body;
}

function refresh() {
  const frame = state.frames[state.frame];
  const record = frame && state.motion.frames[state.frame];
  const layerEdited = record && frameBehindBody(record) !== (state.originalLayering[state.frame] ?? state.motion.behind_body);
  const artworkEdited = record && (record.pose_reference ?? null) !== (state.originalArtwork[state.frame] ?? null);
  const angleEdited = record && record.angle_degrees !== state.originalAngles[state.frame];
  const lengthEdited = record && (record.axis_scale !== state.originalStretch[state.frame].axis_scale ||
    record.axis_degrees !== state.originalStretch[state.frame].axis_degrees);
  const edited = record && (layerEdited || artworkEdited || angleEdited || lengthEdited ||
    record.offset_px.some((value, axis) => value !== state.originalOffsets[state.frame][axis]));
  const compatible = ready();
  byId("frame-name").textContent = frame ? `Frame ${String(state.frame + 1).padStart(2, "0")}` : "Load a base and motion profile";
  byId("frame-count").textContent = `${state.frames.length} frames`;
  const length = record?.axis_scale === undefined ? "" : ` · Length ${Math.round(100 * record.axis_scale)}%`;
  byId("frame-offset").textContent = record ? `X ${pixel(record.offset_px[0])} px · Y ${pixel(record.offset_px[1])} px${length}` : "";
  byId("frame-state").hidden = !edited;
  byId("resolution").textContent = frame ? `${frame.width} × ${frame.height} · ${record.duration_ms} ms` : "";
  byId("canvas-hint").textContent = compatible ? (frameBehindBody(record) ? "Behind-body layer" : "Front layer") :
    referenceReady() && record?.pose_reference ? `Load artwork into the ${record.pose_reference} slot.` :
      "Load a compatible motion profile, base sheet, and equipment PNG.";
  byId("export-frame").disabled = !state.layer;
  byId("export-motion").disabled = !ready(state.motion?.frames) || state.exporting;
  byId("save-motion").disabled = !state.motion;
  byId("undo-motion").disabled = !state.undo.length;
  byId("reset-motion").disabled = !record || (!layerEdited && !artworkEdited && !angleEdited && !lengthEdited &&
    !record.offset_px.some((value, axis) => value !== sharedOffset(state.frame)[axis]));
  const angleField = byId("frame-angle");
  angleField.disabled = !compatible;
  if (document.activeElement !== angleField) angleField.value = record ? String(record.angle_degrees) : "";
  byId("open-motion-guides").disabled = !compatible;
  byId("add-pose-file").disabled = !referenceReady();
  updateArtworkChoices(record);
  byId("frame-behind-body").disabled = !compatible;
  byId("frame-behind-body").checked = Boolean(frameBehindBody(record));
  byId("apply-motion-shift").disabled = !compatible || !frameShift(state.frame).some(Boolean);
  byId("previous-frame").disabled = !frame || state.frame === 0;
  byId("next-frame").disabled = !frame || state.frame === state.frames.length - 1;
  for (const button of document.querySelectorAll("[data-move], [data-turn]")) button.disabled = !compatible;
  for (const button of document.querySelectorAll("[data-view]")) {
    button.setAttribute("aria-pressed", String(button.dataset.view === state.view));
  }
  for (const [index, tile] of [...byId("frames").children].entries()) {
    tile.setAttribute("aria-current", String(state.frame === index));
  }
  if (frame) {
    scene.width = frame.width;
    scene.height = frame.height;
    if (state.view !== "layer") context.drawImage(frame, 0, 0);
    if (state.view !== "base" && state.layer) context.drawImage(state.layer.image, 0, 0);
  } else {
    context.clearRect(0, 0, scene.width, scene.height);
  }
}

async function renderRequest(route, payload, signal) {
  const response = await fetch(route, {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload), signal,
  });
  if (!response.ok) {
    const result = await response.json().catch(() => ({}));
    throw new Error(result.error || "The local renderer could not complete the request.");
  }
  return response.blob();
}

async function preview() {
  state.preview?.abort();
  state.layer?.image.close();
  state.layer = null;
  refresh();
  if (!ready()) return;
  const controller = new AbortController();
  state.preview = controller;
  const record = {...state.motion.frames[state.frame], xy: [0, 0]};
  const motion = {...state.motion, frames: [record]};
  try {
    const blob = await renderRequest("/api/motion-preview", {
      base: state.frames[state.frame].toDataURL("image/png"), reference: state.reference.url,
      pose_references: artworkPayload(motion.frames), motion,
    }, controller.signal);
    const image = await createImageBitmap(blob);
    if (controller.signal.aborted) { image.close(); return; }
    state.layer = {image, blob};
    refresh();
  } catch (error) {
    if (!controller.signal.aborted) status(error.message, true);
  }
}

function setInputs(updates, poseImages = new Map()) {
  if (updates.motion) {
    state.originalOffsets = updates.motion.frames.map(({offset_px}) => [...offset_px]);
    state.originalAngles = updates.motion.frames.map(({angle_degrees}) => angle_degrees);
    state.originalLayering = updates.motion.frames.map(({behind_body}) => behind_body);
    state.originalArtwork = updates.motion.frames.map(({pose_reference}) => pose_reference);
    state.originalStretch = updates.motion.frames.map(({axis_scale, axis_degrees}) => ({axis_scale, axis_degrees}));
    state.sharedShift = [0, 0];
    state.undo = [];
    state.guideMarks.clear();
    for (const art of state.poseImages.values()) art.image.close();
    state.poseImages = poseImages;
  }
  if (updates.reference) state.guideMarks.delete("");
  for (const [key, value] of Object.entries(updates)) {
    if (key !== "motion") state[key]?.image.close();
    state[key] = value;
  }
  if (updates.motion || updates.base) {
    state.frame = 0;
    state.frames = [];
    try { state.frames = cropFrames(state.base, state.motion); }
    catch (error) { status(error.message, true); }
    makeTimeline();
  }
  if (state.motion && state.reference && state.motion.frame_size.some((size, axis) =>
    size !== (axis ? state.reference.image.height : state.reference.image.width))) {
    status("The equipment PNG must match one frame of the motion profile.", true);
  }
  preview();
}

function selectFrame(index) {
  if (index < 0 || index >= state.frames.length || index === state.frame) return;
  state.frame = index;
  byId("frames").children[index]?.scrollIntoView({block: "nearest", inline: "nearest"});
  preview();
}

function rememberFrames(indices) {
  state.undo.push({frame: state.frame, sharedShift: state.sharedShift,
    records: indices.map((index) => [index, {...state.motion.frames[index]}])});
  if (state.undo.length > 40) state.undo.shift();
}

function setOffset(offset) {
  const record = state.motion.frames[state.frame];
  if (offset.every((value, axis) => value === record.offset_px[axis])) return;
  rememberFrames([state.frame]);
  record.offset_px = offset;
  preview();
}

function nudge(direction, step) {
  if (!ready()) return;
  const record = state.motion.frames[state.frame];
  setOffset(shiftedOffset(record.offset_px, moves[direction].map((delta) => delta * step), record.axis_scale !== undefined));
}

function setAngle(angle) {
  if (!ready() || !Number.isFinite(angle)) return;
  const record = state.motion.frames[state.frame];
  if (angle === record.angle_degrees) return;
  rememberFrames([state.frame]);
  record.angle_degrees = angle;
  preview();
}

function paintGuide(canvas, image, points, {mirrored = false, overlay = null} = {}) {
  canvas.width = image.width;
  canvas.height = image.height;
  const ctx = canvas.getContext("2d");
  if (mirrored) {
    ctx.translate(canvas.width, 0);
    ctx.scale(-1, 1);
  }
  ctx.drawImage(image, 0, 0);
  ctx.resetTransform();
  if (overlay) {
    ctx.globalAlpha = 0.45;
    ctx.drawImage(overlay, 0, 0);
    ctx.globalAlpha = 1;
  }
  const radius = Math.max(2, canvas.width / 60);
  ctx.strokeStyle = "#1a2724";
  ctx.lineWidth = Math.max(1, radius / 2);
  if (points.length === 2) {
    ctx.beginPath();
    ctx.moveTo(...points[0]);
    ctx.lineTo(...points[1]);
    ctx.stroke();
  }
  points.forEach(([x, y], index) => {
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, 2 * Math.PI);
    ctx.fillStyle = index ? "#ffd072" : "#b7ed9f";
    ctx.fill();
    ctx.stroke();
  });
}

function drawMotionGuides() {
  const guide = state.guide;
  if (!guide) return;
  const source = guide.slot ? state.poseImages.get(guide.slot).image : state.reference.image;
  paintGuide(byId("motion-guide-source"), source, guide.source, {mirrored: !guide.slot && state.motion.mirror_reference});
  paintGuide(byId("motion-guide-target"), state.frames[guide.index], guide.target, {overlay: state.layer?.image});
  const pointName = (points) => points.length ? "tip" : "grip";
  byId("motion-guides-hint").textContent = guide.source.length < 2 ?
    `Mark the ${pointName(guide.source)} on the equipment reference.` : guide.target.length < 2 ?
      `Mark where the ${pointName(guide.target)} should land on the target frame.` :
      "Apply the fit, or click either canvas to replace that side’s marks.";
  byId("apply-motion-guides").disabled = guide.source.length !== 2 || guide.target.length !== 2;
}

function clearLength(record) {
  delete record.axis_scale;
  delete record.axis_degrees;
}

byId("open-motion-guides").addEventListener("click", () => {
  if (!ready()) return;
  const record = state.motion.frames[state.frame];
  const slot = record.pose_reference ?? "";
  state.guide = {index: state.frame, slot, source: [...(state.guideMarks.get(slot) ?? [])], target: []};
  byId("motion-guide-length").checked = record.axis_scale !== undefined;
  byId("motion-guides").showModal();
  drawMotionGuides();
});

for (const name of ["source", "target"]) {
  byId(`motion-guide-${name}`).addEventListener("click", (event) => {
    const guide = state.guide;
    if (!guide || guide.applying) return;
    const canvas = event.currentTarget;
    const bounds = canvas.getBoundingClientRect();
    const point = [(event.clientX - bounds.left) * canvas.width / bounds.width,
      (event.clientY - bounds.top) * canvas.height / bounds.height];
    if (!point.every((value, axis) => value >= 0 && value < (axis ? canvas.height : canvas.width))) return;
    if (guide[name].length === 2) guide[name] = [];
    guide[name].push(point);
    drawMotionGuides();
  });
}

byId("cancel-motion-guides").addEventListener("click", () => byId("motion-guides").close());
byId("motion-guides").addEventListener("close", (event) => {
  if (!event.currentTarget.open) state.guide = null;
});
byId("apply-motion-guides").addEventListener("click", async () => {
  const guide = state.guide;
  if (!guide || guide.applying || guide.source.length !== 2 || guide.target.length !== 2) return;
  guide.applying = true;
  byId("apply-motion-guides").disabled = true;
  const frame = state.motion.frames[guide.index];
  try {
    const response = await renderRequest("/api/motion-align", {
      motion: state.motion, frame, source_marks: guide.source, target_marks: guide.target,
      match_length: byId("motion-guide-length").checked,
    });
    const fit = JSON.parse(await response.text());
    if (state.guide !== guide || !byId("motion-guides").open) return;
    rememberFrames([guide.index]);
    clearLength(frame);
    Object.assign(frame, fit);
    state.guideMarks.set(guide.slot, guide.source);
    byId("motion-guides").close();
    status("Grip and tip fit applied to this frame.");
    preview();
  } catch (error) {
    if (state.guide !== guide || !byId("motion-guides").open) return;
    guide.applying = false;
    byId("apply-motion-guides").disabled = false;
    byId("motion-guides-hint").textContent = error.message;
  }
});

function download(blob, name) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

for (const key of ["motion", "base", "reference"]) {
  byId(`${key}-file`).addEventListener("change", async (event) => {
    const file = event.target.files[0];
    if (!file) return;
    const revision = ++loadRevisions[key];
    const slot = key === "reference" ? byId("reference-target").value : "";
    const motion = state.motion;
    event.target.value = "";
    try {
      const value = key === "motion" ? validateMotion(JSON.parse(await file.text())) :
        await loadPng(file, file.name, key === "base" ? 4096 : 512);
      if (revision !== loadRevisions[key] || (slot && motion !== state.motion)) {
        if (key !== "motion") value.image.close();
        return;
      }
      status(`${file.name} loaded.`);
      if (slot) {
        if (value.image.width !== motion.frame_size[0] || value.image.height !== motion.frame_size[1]) {
          value.image.close();
          throw new Error("The pose PNG must match one frame of the motion profile.");
        }
        state.poseImages.get(slot)?.image.close();
        state.poseImages.set(slot, value);
        state.guideMarks.delete(slot);
        preview();
      } else {
        byId(`${key}-filename`).textContent = file.name;
        setInputs({[key]: value});
      }
    } catch (error) {
      if (revision === loadRevisions[key]) status(error.message, true);
    }
  });
}

byId("reference-target").addEventListener("change", () => updateArtworkChoices(state.motion?.frames[state.frame]));
byId("frame-artwork").addEventListener("change", (event) => {
  if (!state.motion || !state.frames.length) return;
  rememberFrames([state.frame]);
  const record = state.motion.frames[state.frame];
  if (event.target.value) record.pose_reference = event.target.value;
  else delete record.pose_reference;
  clearLength(record);
  byId("reference-target").value = event.target.value;
  preview();
});

byId("add-pose-file").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file || !referenceReady()) return;
  event.target.value = "";
  const motion = state.motion;
  const index = state.frame;
  try {
    const art = await loadPng(file, file.name, 512);
    if (motion !== state.motion) { art.image.close(); return; }
    const record = motion.frames[index];
    const [width, height] = motion.frame_size;
    const [sourceX, sourceY] = motion.source_grip_px;
    const grip = [(motion.mirror_reference ? width - sourceX : sourceX) + record.offset_px[0], sourceY + record.offset_px[1]];
    if (art.image.width !== width || art.image.height !== height || !grip.every((point, axis) => point >= 0 && point < motion.frame_size[axis])) {
      art.image.close();
      throw new Error("Use a frame-sized pose PNG with the current grip inside the frame.");
    }
    motion.pose_references ??= {};
    let number = 1;
    while (Object.hasOwn(motion.pose_references, `pose-${number}`)) number++;
    const slot = `pose-${number}`;
    rememberFrames([index]);
    motion.pose_references[slot] = {grip_px: grip, angle_degrees: record.angle_degrees};
    state.poseImages.set(slot, art);
    record.pose_reference = slot;
    clearLength(record);
    updateArtworkChoices(motion.frames[state.frame]);
    byId("reference-target").value = slot;
    status(`Added ${file.name} as ${slot} on frame ${index + 1}.`);
    preview();
  } catch (error) { status(error.message, true); }
});

async function loadExample(path, labels, slots = []) {
  const revisions = Object.fromEntries(Object.keys(loadRevisions).map((key) => [key, ++loadRevisions[key]]));
  try {
    const assets = await Promise.all(["base.png", "reference.png", "motion.json", ...slots.map((slot) => `${slot}.png`)].map(async (name) => {
      const response = await fetch(`${path}/${name}`);
      if (!response.ok) throw new Error("The motion example is unavailable.");
      return name.endsWith(".json") ? validateMotion(await response.json()) :
        loadPng(await response.blob(), name, name === "base.png" ? 4096 : 512);
    }));
    const [base, reference, motion, ...art] = assets;
    if (Object.keys(revisions).some((key) => revisions[key] !== loadRevisions[key])) {
      for (const value of [base, reference, ...art]) value.image.close();
      return;
    }
    byId("base-filename").textContent = labels.base;
    byId("reference-filename").textContent = labels.reference;
    byId("motion-filename").textContent = labels.motion;
    status(`${labels.reference} example loaded.`);
    setInputs({base, reference, motion}, new Map(slots.map((slot, index) => [slot, art[index]])));
  } catch (error) {
    if (Object.keys(revisions).every((key) => revisions[key] === loadRevisions[key])) status(error.message, true);
  }
}

byId("motion-example").addEventListener("click", () => loadExample("/motion-example", {
  base: "LPC walk · west", reference: "Hammer", motion: "Corrected west-facing motion",
}));
byId("swing-example").addEventListener("click", () => loadExample("/motion-example/swing", {
  base: "LPC swing · west", reference: "Axe", motion: "Three calibrated swing poses",
}));
byId("pose-bank-example").addEventListener("click", () => loadExample("/motion-example/pose-bank", {
  base: "LPC swing · west", reference: "Axe", motion: "Target-guided pose bank diagnostic",
}, ["cel-5", "cel-3", "cel-0"]));

for (const button of document.querySelectorAll("[data-view]")) {
  button.addEventListener("click", () => { state.view = button.dataset.view; refresh(); });
}
for (const button of document.querySelectorAll("[data-move]")) {
  button.addEventListener("click", (event) => nudge(button.dataset.move, event.shiftKey ? 5 : 1));
}
for (const button of document.querySelectorAll("[data-turn]")) {
  button.addEventListener("click", (event) => {
    const record = state.motion.frames[state.frame];
    setAngle(record.angle_degrees + Number(button.dataset.turn) * (event.shiftKey ? 10 : 1));
  });
}
byId("frame-angle").addEventListener("change", (event) => {
  if (!ready()) return;
  setAngle(event.target.valueAsNumber);
  event.target.value = state.motion.frames[state.frame].angle_degrees;
});
byId("frame-angle").addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    event.preventDefault();
    event.target.blur();
  }
});
scene.addEventListener("keydown", (event) => {
  const direction = event.key.startsWith("Arrow") && event.key.slice(5).toLowerCase();
  if (!moves[direction] || event.ctrlKey || event.altKey || event.metaKey) return;
  event.preventDefault();
  nudge(direction, event.shiftKey ? 5 : 1);
});
byId("previous-frame").addEventListener("click", () => selectFrame(state.frame - 1));
byId("next-frame").addEventListener("click", () => selectFrame(state.frame + 1));
byId("frame-behind-body").addEventListener("change", (event) => {
  if (!ready()) return;
  rememberFrames([state.frame]);
  state.motion.frames[state.frame].behind_body = event.target.checked;
  preview();
});
byId("reset-motion").addEventListener("click", () => {
  if (!state.motion || !state.frames.length) return;
  const record = state.motion.frames[state.frame];
  rememberFrames([state.frame]);
  record.offset_px = sharedOffset(state.frame);
  record.angle_degrees = state.originalAngles[state.frame];
  clearLength(record);
  const originalStretch = state.originalStretch[state.frame];
  if (originalStretch.axis_scale !== undefined) Object.assign(record, originalStretch);
  if (state.originalLayering[state.frame] === undefined) delete record.behind_body;
  else record.behind_body = state.originalLayering[state.frame];
  if (state.originalArtwork[state.frame] === undefined) delete record.pose_reference;
  else record.pose_reference = state.originalArtwork[state.frame];
  preview();
});
byId("apply-motion-shift").addEventListener("click", () => {
  if (!ready()) return;
  const shift = frameShift(state.frame);
  if (!shift.some(Boolean)) return;
  rememberFrames(state.motion.frames.map((_, index) => index));
  state.sharedShift = state.sharedShift.map((value, axis) => value + shift[axis]);
  state.motion.frames.forEach((record, index) => {
    if (index !== state.frame) record.offset_px = shiftedOffset(record.offset_px, shift, record.axis_scale !== undefined);
  });
  status(`Applied ${shift[0]} px X and ${shift[1]} px Y to the whole motion.`);
  preview();
});
byId("undo-motion").addEventListener("click", () => {
  const edit = state.undo.pop();
  if (!edit) return;
  for (const [index, record] of edit.records) state.motion.frames[index] = record;
  state.sharedShift = edit.sharedShift;
  state.frame = edit.frame;
  preview();
});
byId("save-motion").addEventListener("click", () => {
  download(new Blob([JSON.stringify(state.motion, null, 2) + "\n"], {type: "application/json"}), "rigid-motion.json");
});
byId("export-frame").addEventListener("click", () => {
  if (state.layer) download(state.layer.blob, `equipment-${String(state.frame + 1).padStart(3, "0")}.png`);
});
byId("export-motion").addEventListener("click", async () => {
  if (!ready(state.motion?.frames) || state.exporting) return;
  state.exporting = true;
  refresh();
  try {
    const blob = await renderRequest("/api/motion-export", {
      base: state.base.url, reference: state.reference.url,
      pose_references: artworkPayload(state.motion.frames), motion: state.motion,
    });
    download(blob, "equipment-motion.zip");
    status("Exported the transparent equipment atlas and frame layout.");
  } catch (error) {
    status(error.message, true);
  } finally {
    state.exporting = false;
    refresh();
  }
});

refresh();
fetch("/api/motion-example").then((response) => response.json()).then(({available, swing_available, pose_bank_available}) => {
  byId("motion-example").hidden = !available;
  byId("swing-example").hidden = !swing_available;
  byId("pose-bank-example").hidden = !pose_bank_available;
}).catch(() => {});
