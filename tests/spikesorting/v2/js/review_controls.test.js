// Protocol logic of the browser review controls, run under Node without FigPack.
const assert = require("node:assert/strict");
const path = require("node:path");
const {test} = require("node:test");

// The controls register themselves on load, so FigPack's registry must exist first.
const registered = [];
globalThis.window = {
  figpack_p1: {
    registerFPViewComponent: component => registered.push(component),
    registerFPExtension: () => {},
  },
};
const controls = require(path.join(
  __dirname, "../../../../src/spyglass/spikesorting/v2/_review/controls.js",
));

const completeContexts = () => ({
  figureAnnotations: {},
  unitSelection: {stateRef: {current: {selectedUnitIds: new Set(), orderedUnitIds: []}}},
  sortingCuration: {},
});

test("selected ids are listed in numeric, not lexical, order", () => {
  assert.deepEqual(controls.sortedUnitIds(new Set(["10", "2", "1"])), ["1", "2", "10"]);
  assert.deepEqual(controls.sortedUnitIds(new Set([10, 2, 1])), [1, 2, 10]);
});

test("a selected unit outside any merge group stands for itself", () => {
  assert.deepEqual(controls.contributorIds({}, [1, 2]), [1, 2]);
  assert.deepEqual(controls.contributorIds({mergeGroups: [[5, 6]]}, [1]), [1]);
});

test("a selected member of a pending merge stands for every contributor", () => {
  const cur = {mergeGroups: [[3, 4], [7, 8, 9]]};
  assert.deepEqual(controls.contributorIds(cur, [4]), [3, 4]);
  assert.deepEqual(controls.contributorIds(cur, [1, 8]), [1, 7, 8, 9]);
  // Two members of one group expand to that group once.
  assert.deepEqual(controls.contributorIds(cur, [3, 4]), [3, 4]);
});

test("merge-group membership matches string and numeric ids", () => {
  assert.deepEqual(controls.contributorIds({mergeGroups: [[3, 4]]}, ["3"]), [3, 4]);
  assert.deepEqual(controls.contributorIds({mergeGroups: [["3", "4"]]}, [4]), ["3", "4"]);
});

test("label checkbox is checked, indeterminate or clear by unit coverage", () => {
  const cur = {labelsByUnit: {"1": ["noise"], "2": ["noise", "mua"], "3": []}};
  assert.deepEqual(controls.labelState(cur, [1, 2], "noise"), {checked: true, indeterminate: false});
  assert.deepEqual(controls.labelState(cur, [1, 2, 3], "noise"), {checked: false, indeterminate: true});
  assert.deepEqual(controls.labelState(cur, [1, 3], "mua"), {checked: false, indeterminate: false});
  assert.deepEqual(controls.labelState(cur, ["2"], "mua"), {checked: true, indeterminate: false});
});

test("label checkbox is clear with no units or no labels", () => {
  assert.deepEqual(controls.labelState({labelsByUnit: {"1": ["noise"]}}, [], "noise"),
    {checked: false, indeterminate: false});
  assert.deepEqual(controls.labelState({}, [1], "noise"), {checked: false, indeterminate: false});
});

test("undo merge applies once the selection reaches a merge group", () => {
  const cur = {mergeGroups: [[3, 4]]};
  assert.equal(controls.selectionHasMerge(cur, controls.contributorIds(cur, ["4"])), true);
  assert.equal(controls.selectionHasMerge(cur, controls.contributorIds(cur, [1])), false);
  assert.equal(controls.selectionHasMerge({}, [1]), false);
});

test("the draft curation falls back to the Python seed", () => {
  const seed = {labelsByUnit: {"1": ["accept"]}, mergeGroups: [], isClosed: false};
  const saved = {labelsByUnit: {}, mergeGroups: [[1, 2]], isClosed: false};
  assert.deepEqual(controls.draftCuration({}, seed), seed);
  assert.deepEqual(controls.draftCuration({"/": {}}, seed), seed);
  assert.deepEqual(controls.draftCuration({"/": {sorting_curation: ""}}, seed), seed);
  assert.deepEqual(controls.draftCuration({"/": {sorting_curation: JSON.stringify(saved)}}, seed), saved);
});

test("a missing draft starts from the seed", () => {
  const seed = {labelsByUnit: {"2": ["noise"]}, mergeGroups: [], isClosed: false};
  assert.deepEqual(controls.draftCuration(controls.seedAnnotations(seed), {}), seed);
});

test("an edit replaces only the root curation and keeps other annotations", () => {
  const before = {"/": {sorting_curation: "{}", note: "kept"}, "/other": {value: 1}};
  const curation = {labelsByUnit: {"5": ["mua"]}, mergeGroups: [[5, 6]]};
  const after = controls.withCuration(before, curation);
  assert.deepEqual(after, {"/": {sorting_curation: JSON.stringify(curation), note: "kept"}, "/other": {value: 1}});
  assert.equal(before["/"].sorting_curation, "{}");
  assert.deepEqual(controls.draftCuration(after, {}), curation);
});

test("the draft payload wraps annotations the way annotations.json stores them", () => {
  const annotations = {"/": {sorting_curation: "{}"}};
  assert.deepEqual(JSON.parse(controls.draftPayload(annotations)), {annotations});
});

test("spyglass_units ids select matching units in table order", () => {
  assert.deepEqual(controls.requestedUnitIds([1, 2, 3, 10], "10,1"), [1, 10]);
  assert.deepEqual(controls.requestedUnitIds(["a", "b"], "b,missing"), ["b"]);
  assert.deepEqual(controls.requestedUnitIds([1, 2], ""), []);
});

test("every merge conflict needs confirmed final labels before commit", () => {
  const preview = {conflicts: [{merged_unit_id: 7}, {merged_unit_id: 9}]};
  assert.equal(controls.hasUnconfirmedConflict(preview, {}), true);
  assert.equal(controls.hasUnconfirmedConflict(preview, {7: {labels: [], confirmed: true}}), true);
  assert.equal(controls.hasUnconfirmedConflict(preview, {
    7: {labels: [], confirmed: true}, 9: {labels: ["mua"], confirmed: false},
  }), true);
  assert.equal(controls.hasUnconfirmedConflict(preview, {
    7: {labels: [], confirmed: true}, 9: {labels: ["mua"], confirmed: true},
  }), false);
  assert.equal(controls.hasUnconfirmedConflict({conflicts: []}, {}), false);
});

test("the commit request sends the preview hash and each merged unit's labels", () => {
  const resolutions = {7: {labels: ["accept", "mua"], confirmed: true}, 9: {labels: [], confirmed: true}};
  assert.deepEqual(controls.commitRequest({annotations_hash: "abc", has_changes: true}, resolutions), {
    action: "commit", annotations_hash: "abc", confirm_no_changes: false,
    conflict_resolutions: {7: ["accept", "mua"], 9: []},
  });
  assert.deepEqual(controls.commitRequest({annotations_hash: "def", has_changes: false}, {}), {
    action: "commit", annotations_hash: "def", confirm_no_changes: true, conflict_resolutions: {},
  });
});

test("the FigPack API check names each missing piece", () => {
  assert.deepEqual(controls.missingFigpackApi(completeContexts()), []);
  assert.deepEqual(controls.missingFigpackApi(undefined),
    ["contexts.figureAnnotations", "contexts.unitSelection", "contexts.sortingCuration"]);
  const contexts = completeContexts();
  delete contexts.sortingCuration;
  contexts.unitSelection.stateRef.current = {selectedUnitIds: new Set()};
  assert.deepEqual(controls.missingFigpackApi(contexts),
    ["contexts.sortingCuration", "unitSelection.stateRef.current.orderedUnitIds"]);
  assert.deepEqual(controls.missingFigpackApi({...completeContexts(), unitSelection: {}}),
    ["unitSelection.stateRef.current.selectedUnitIds", "unitSelection.stateRef.current.orderedUnitIds"]);
});

test("the mismatch message names every recorded FigPack version", () => {
  const message = controls.figpackMismatchMessage(["contexts.sortingCuration"]);
  assert.match(message, /contexts\.sortingCuration/);
  for (const [name, version] of Object.entries(controls.FIGPACK_VERSIONS)) {
    assert.ok(message.includes(`${name} ${version}`), message);
  }
});

test("render reports a FigPack mismatch in the console and the panel", async t => {
  assert.equal(registered.length, 1);
  assert.equal(registered[0].name, "spyglass.ReviewControls");
  const error = t.mock.method(console, "error", () => {});
  const container = {style: {}, textContent: ""};
  const contexts = completeContexts();
  delete contexts.unitSelection;
  // Returns before touching zarrGroup or window.location, which this stub lacks.
  await registered[0].render({container, zarrGroup: undefined, contexts});
  const expected = controls.figpackMismatchMessage(["contexts.unitSelection"]);
  assert.deepEqual(error.mock.calls.map(call => call.arguments), [[expected]]);
  assert.equal(container.textContent, expected);
});
