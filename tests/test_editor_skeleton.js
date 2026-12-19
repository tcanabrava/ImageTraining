// Run with node --test tests/test_editor_skeleton.js. No server, models or browser needed.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const test = require("node:test");
const source = fs.readFileSync(require.resolve("../apps/grip-editor/editor.js"), "utf8");

function editor() {
  const page = vm.createContext({
    location: {search: ""}, fetch: () => new Promise(() => {}), URLSearchParams, structuredClone,
    document: {
      getElementById: () => ({
        children: [], dataset: {}, addEventListener() {}, setAttribute() {},
        classList: {toggle() {}}, getContext: () => ({clearRect() {}}),
      }),
      addEventListener() {}, querySelectorAll: () => [],
    },
  });
  vm.runInContext(source, page);
  const api = vm.runInContext("({state, gripAt, guideAt, armReview, validateArm, validateAnimation})", page);
  const {state} = api;
  state.frames = Array.from({length: 10}, (_, i) => ({
    name: String(i), image: {width: 100, height: 80}, guide: {angle: 1, length: 1, width: 1},
  }));
  state.reference = {grip: [0, 0], tip: [10, 0]};
  state.arm = state.frames.map((_, i) => ({
    point: [30 + i, 20], angle: 0, length: 1, width: 0.8, arm: [[4, 3], [8, 7], [9, 12]],
    gripGap: 3, angleGap: 0, weak: true, outside: false,
  }));
  state.useArm = true;
  return api;
}

test("single corrections fade locally and preserve the original pose", () => {
  const {state, gripAt, guideAt} = editor();
  state.marks.set(2, [36, 20]);
  state.bladeMarks.set(2, {angle: 1, length: 2});
  assert.equal(gripAt(2)[0], 36);
  assert.equal(gripAt(3)[0], 36);
  assert.equal(gripAt(6)[0], 36);
  assert.equal(guideAt(3).angle, 0.75);
  assert.equal(guideAt(6).length, 1);
  assert.equal(state.arm[2].point[0], 32);
  state.useArm = false;
  assert.equal(gripAt(9)[0], 36);
  assert.equal(guideAt(9).angle, 1);
});

test("short gaps use marked grips even with a bad elbow and preserve the short arc across pi", () => {
  const {state, gripAt, guideAt, armReview} = editor();
  state.arm[2].point = [99, 78];
  state.marks.set(0, [10, 30]);
  state.marks.set(4, [20, 40]);
  assert.deepEqual([...gripAt(2)], [15, 35]);
  assert.equal(armReview(2).tool, "direction");
  state.bladeMarks.set(0, {angle: Math.PI - 0.1, length: 1});
  state.bladeMarks.set(4, {angle: -Math.PI + 0.1, length: 4});
  assert.ok(Math.abs(guideAt(2).angle - Math.PI) < 1e-8);
  assert.equal(guideAt(2).length, 2);
});

test("grip and tip issues clear independently", () => {
  const {state, armReview} = editor();
  assert.equal(armReview(0).tool, "grip");
  state.marks.set(0, [40, 20]);
  assert.equal(armReview(0).tool, "direction");
  state.bladeMarks.set(0, {angle: 2, length: 1});
  assert.equal(armReview(0), null);
  state.useArm = false;
  assert.equal(armReview(1), null);
});

test("reject corrupt fits and different frame content while accepting legacy mark files", () => {
  const {state, validateArm, validateAnimation} = editor();
  state.baseKey = "clip-1";
  const file = {version: 1, size: [100, 80], names: state.frames.map(f => f.name), baseKey: null};
  validateAnimation(file);
  assert.throws(() => validateAnimation({...file, arm: state.arm, baseKey: "clip-2"}));
  validateArm(state.arm);
  assert.throws(() => validateArm(state.arm.slice(1)));
  state.arm[0].length = 0;
  assert.throws(() => validateArm(state.arm));
});
