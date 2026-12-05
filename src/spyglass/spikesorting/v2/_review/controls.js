/* Spyglass review controls for the pinned FigPack context API.
 * Scientific commits use the connected Python review facade.
 * Hosted figures retain FigPack's authenticated annotation-saving toolbar.
 */
// Releases this file was written against; a pytest keeps them equal to the pins.
const FIGPACK_VERSIONS = {"figpack": "0.4.6", "figpack-spike-sorting": "0.1.18"};
const requiredContexts = ["figureAnnotations", "unitSelection", "sortingCuration"];
const requiredSelectionLists = ["selectedUnitIds", "orderedUnitIds"];
const reviewSessions = new WeakMap();
const maxAutomaticPollRetries = 3;

// The FigPack API pieces render() reads that are absent, as dotted paths.
function missingFigpackApi(contexts) {
  const missing = requiredContexts.filter(key => !contexts?.[key]).map(key => `contexts.${key}`);
  if (contexts?.unitSelection) {
    const current = contexts.unitSelection.stateRef?.current;
    for (const key of requiredSelectionLists) {
      if (typeof current?.[key]?.[Symbol.iterator] !== "function") missing.push(`unitSelection.stateRef.current.${key}`);
    }
  }
  return missing;
}

function figpackMismatchMessage(missing) {
  const versions = Object.entries(FIGPACK_VERSIONS).map(([name, version]) => `${name} ${version}`).join(" and ");
  return `Spyglass review controls cannot start: figpack did not provide ${missing.join(", ")}. ` +
    `The controls were written for ${versions}; check the installed versions.`;
}

// FigPack keeps the selection in a Set; list it in numeric unit order.
function sortedUnitIds(selectedUnitIds) {
  return [...selectedUnitIds].sort((a, b) => Number(a) - Number(b));
}

// Merged table rows represent all original contributors until commit.
function contributorIds(cur, selectedIds) {
  return [...new Set(selectedIds.flatMap(id =>
    cur.mergeGroups?.find(group => group.map(String).includes(String(id))) || [id]
  ))];
}

// Checked when every unit has the label; indeterminate when only some do.
function labelState(cur, ids, label) {
  const count = ids.filter(id => (cur.labelsByUnit?.[id] || []).includes(label)).length;
  return {checked: !!ids.length && count === ids.length, indeterminate: count > 0 && count < ids.length};
}

function selectionHasMerge(cur, ids) {
  return !!cur.mergeGroups?.some(group => group.some(id => ids.includes(id)));
}

// The draft's curation, or the seed Python wrote when the draft has none.
function draftCuration(annotations, seed) {
  return JSON.parse(annotations["/"]?.sorting_curation || JSON.stringify(seed));
}

function withCuration(annotations, curation) {
  return {...annotations, "/": {...annotations["/"], sorting_curation: JSON.stringify(curation)}};
}

// Draft PUT body; the last acknowledged one is the unsaved-changes baseline.
function draftPayload(annotations) {
  return JSON.stringify({annotations});
}

// Annotations for a review with no saved draft (annotations.json is 404).
function seedAnnotations(seed) {
  return {"/": {sorting_curation: JSON.stringify(seed)}};
}

// Ids named in the comma-separated spyglass_units parameter, in table order.
function requestedUnitIds(orderedUnitIds, param) {
  const wanted = new Set(param.split(","));
  return orderedUnitIds.filter(id => wanted.has(String(id)));
}

function hasUnconfirmedConflict(preview, resolutions) {
  return preview.conflicts.some(value => !resolutions[value.merged_unit_id]?.confirmed);
}

function commitRequest(preview, resolutions) {
  return {action: "commit", annotations_hash: preview.annotations_hash,
    confirm_no_changes: !preview.has_changes,
    conflict_resolutions: Object.fromEntries(Object.entries(resolutions).map(([id, value]) => [id, value.labels]))};
}

window.figpack_p1.registerFPViewComponent({
  name: "spyglass.ReviewControls",
  render: async ({container, zarrGroup, contexts}) => {
    const missing = missingFigpackApi(contexts);
    if (missing.length) {
      // Users rarely open devtools, so the panel shows the console line too.
      const message = figpackMismatchMessage(missing);
      console.error(message);
      container.style.cssText = "padding:10px;box-sizing:border-box;overflow:auto;height:100%;font:13px sans-serif;color:#b00020";
      container.textContent = message;
      return;
    }
    const annotations = contexts.figureAnnotations;
    const selection = contexts.unitSelection;
    const reducer = contexts.sortingCuration;
    const local = window.location.hostname === "localhost" &&
      !new URLSearchParams(window.location.search).has("figure");
    const seed = zarrGroup.attrs.curation;
    const palette = zarrGroup.attrs.label_options;
    let session = reviewSessions.get(annotations);
    const firstMount = !session;
    if (!session) {
      session = {saved: null, revision: null, conflict: false, saving: false, error: "", loaded: !local, render: () => {},
        connected: false, reviewId: null, operation: {}, preview: null,
        resolutions: {}, start: "", stop: "", activeOperation: null,
        pollFailures: 0, pollError: "", polling: false, pollAgain: false};
      reviewSessions.set(annotations, session);
      annotations.onChange(() => session.render());
      selection.onChange(() => session.render());
    }
    container.style.cssText = "padding:10px;box-sizing:border-box;overflow:auto;height:100%;font:13px sans-serif";
    const state = () => annotations.stateRef.current;
    const payload = () => draftPayload(state().annotations);
    if (local && firstMount) {
      // Extensions cannot mark FigPack saves, so this control's acknowledged
      // PUT is the unload baseline; otherwise saved drafts warn as unsaved.
      window.addEventListener("beforeunload", event => {
        if (!session.loaded) return;
        event.stopImmediatePropagation();
        if (payload() !== session.saved) {
          event.preventDefault();
          event.returnValue = "";
        }
      }, {capture: true});
    }
    const curation = () => draftCuration(state().annotations, seed);
    const selected = () => sortedUnitIds(selection.stateRef.current.selectedUnitIds);
    const contributors = cur => contributorIds(cur, selected());
    const edit = action => {
      session.preview = null;
      reducer.dispatch({type: "SET_CURATION", curation: curation()});
      reducer.dispatch(action);
      annotations.dispatch({type: "setAllAnnotations",
        annotations: withCuration(state().annotations, reducer.stateRef.current)});
    };
    const element = (tag, text, parent = container) => {
      const node = document.createElement(tag);
      if (text !== undefined) node.textContent = text;
      parent.appendChild(node);
      return node;
    };
    const button = (text, action, disabled, controlKey = text) => {
      const node = element("button", text);
      node.dataset.reviewControl = controlKey;
      node.style.margin = "4px 8px 4px 0";
      node.disabled = disabled;
      node.onclick = action;
      return node;
    };
    // The server answers failures with {"error": ...}; fall back when it did not.
    const serverError = async (response, fallback) => {
      try { return (await response.json()).error || fallback; } catch { return fallback; }
    };
    const saveDraft = async () => {
      const snapshot = payload();
      if (snapshot === session.saved) return;
      session.saving = true;
      session.error = "";
      session.render();
      try {
        const response = await fetch(new URL("annotations.json", window.location.href), {
          method: "PUT", headers: {"Content-Type": "application/json", "If-Match": session.revision}, body: snapshot
        });
        if (response.status === 409) {
          session.conflict = true;
          session.preview = null;
          throw new Error("Another tab changed this draft. Your unsaved edits are still here. Open the latest draft, review its changes, and reapply your edits there.");
        }
        if (!response.ok) throw new Error(await serverError(response, `Draft was not saved (HTTP ${response.status}). Retry before committing.`));
        session.saved = snapshot;
        session.revision = response.headers.get("ETag");
        // New edits are not in an earlier commit; stop showing it as ready.
        // {} is "no operation": render() and pollOperation() read its fields.
        if (session.operation.result) session.operation = {};
      } finally {
        session.saving = false;
        session.render();
      }
    };
    const reportError = error => {
      session.error = error.message;
      session.render();
    };
    // Current step plus elapsed time from the server's clock.
    const statusText = operation => {
      const elapsed = operation.status === "running" && Number.isFinite(operation.elapsed_s) ?
        ` (${Math.floor(operation.elapsed_s / 60)} min ${operation.elapsed_s % 60} s elapsed)` : "";
      return `${operation.message || ""}${elapsed}`;
    };
    // Elapsed time alone changes on every poll; refresh only the status line
    // so a long operation does not redraw (and refocus) the whole panel.
    const withoutElapsed = ({elapsed_s, ...rest}) => JSON.stringify(rest);
    const pollOperation = async () => {
      if (session.polling) {
        session.pollAgain = true;
        return;
      }
      session.polling = true;
      const activeOperation = session.activeOperation;
      try {
        const response = await fetch("api/operation", {cache: "no-store"});
        if (!response.ok) throw new Error(await serverError(response, "The Python review session is unavailable. Reopen review.open() to reconnect."));
        const operation = await response.json();
        session.polling = false;
        // A newly submitted action can overtake the initial status request.
        // Read again before allowing that older response to change its state.
        if (session.pollAgain || activeOperation !== session.activeOperation) {
          session.pollAgain = false;
          await pollOperation();
          return;
        }
        const operationChanged = withoutElapsed(operation) !== withoutElapsed(session.operation);
        const needsRender = session.pollError !== "" || operationChanged;
        session.pollFailures = 0;
        session.pollError = "";
        session.operation = operation;
        if (operation.status === "complete" && operation.action === "preview" && operationChanged) {
          session.preview = operation.preview;
          session.resolutions = {};
        }
        if (needsRender) session.render();
        else {
          const line = container.querySelector('[data-review-status="operation"]');
          if (line) line.textContent = statusText(operation);
        }
        if (operation.status === "running") {
          setTimeout(pollOperation, 600);
        } else if (operation.status === "complete" && operation.url &&
          session.activeOperation === operation.operation_id &&
          ["commit", "parent"].includes(operation.action)) {
          session.activeOperation = null;
          window.location.assign(operation.url);
        }
      } catch (error) {
        session.polling = false;
        session.pollAgain = false;
        session.pollFailures += 1;
        const retry = session.pollFailures <= maxAutomaticPollRetries;
        session.pollError = retry ? `Unable to check review progress. Retrying… ${error.message}` :
          `Progress checks stopped after repeated connection failures. Use Reconnect review; if the Python session ended, run review.open() and open its returned URL. ${error.message}`;
        if (retry) setTimeout(pollOperation, 600 * 2 ** (session.pollFailures - 1));
        session.render();
      }
    };
    const operate = async request => {
      try {
        session.error = "";
        if (["preview", "commit", "parent"].includes(request.action)) await saveDraft();
        const response = await fetch("api/operation", {
          method: "POST", headers: {"Content-Type": "application/json", "X-Spyglass-Review": session.reviewId},
          body: JSON.stringify(request)
        });
        const result = await response.json();
        if (!response.ok) throw new Error(result.error || "Review action failed.");
        session.preview = null;
        session.activeOperation = result.operation_id;
        session.operation = {...result, action: request.action, message: "Preparing review operation…"};
        session.render();
        await pollOperation();
      } catch (error) { reportError(error); }
    };
    const render = () => {
      const focused = container.contains(document.activeElement) ?
        document.activeElement.dataset.reviewControl : null;
      container.replaceChildren();
      const busy = session.operation.status === "running";
      const editable = session.loaded && !busy && (local || state().editingAnnotations);
      // Parse the curation once per render; edit() re-reads it at click time.
      const cur = curation();
      const ids = contributors(cur);
      element("div", `Units: ${selected().join(", ") || "none selected"}`);
      const choices = element("div");
      for (const label of palette) {
        const wrapper = element("label", undefined, choices);
        wrapper.style.cssText = "display:inline-block;margin:8px 16px 8px 0";
        const checkbox = element("input", undefined, wrapper);
        checkbox.type = "checkbox";
        checkbox.dataset.reviewControl = `label:${label}`;
        checkbox.disabled = !editable || !ids.length;
        const {checked, indeterminate} = labelState(cur, ids, label);
        checkbox.checked = checked;
        checkbox.indeterminate = indeterminate;
        checkbox.onchange = () => edit({type: "TOGGLE_UNIT_LABEL", unitId: ids, label});
        element("span", label, wrapper);
      }
      button("Merge Selected", () => edit({type: "MERGE_UNITS", unitIds: ids}), !editable || ids.length < 2);
      button("Undo selected merge", () => edit({type: "UNMERGE_UNITS", unitIds: ids}),
        !editable || !selectionHasMerge(cur, ids));
      if (local) {
        button(session.saving ? "Saving draft…" : "Save draft", () => saveDraft().catch(reportError),
          !session.loaded || session.saving || session.conflict || busy || payload() === session.saved, "save-draft");
        if (session.conflict) {
          const link = element("a", "Open latest draft in a new tab");
          link.dataset.reviewControl = "latest-draft";
          link.href = window.location.href;
          link.target = "_blank";
          link.rel = "noopener";
        }
      }
      if (session.connected) {
        button("Preview and commit", () => operate({action: "preview"}), !editable || session.saving || session.conflict);
        button("Review parent branch", () => operate({action: "parent"}), !editable || session.saving || session.conflict);
        const inspection = element("div");
        element("span", "Inspection window (recording-relative seconds; blank = full recording): ", inspection);
        for (const [key, name] of [["start", "Start seconds"], ["stop", "Stop seconds"]]) {
          const input = element("input", undefined, inspection);
          input.type = "number";
          input.step = "any";
          input.style.width = "90px";
          input.setAttribute("aria-label", name);
          input.dataset.reviewControl = `inspection:${key}`;
          input.value = session[key];
          input.oninput = () => { session[key] = input.value; };
        }
        button("Inspect selected units / pairs", () => {
          if ((session.start === "") !== (session.stop === "")) {
            reportError(new Error("Enter both start and stop seconds, or leave both blank."));
            return;
          }
          const timeRange = session.start === "" ? null : [Number(session.start), Number(session.stop)];
          if (timeRange && (!timeRange.every(Number.isFinite) || timeRange[0] < 0 || timeRange[1] <= timeRange[0])) {
            reportError(new Error("Choose finite seconds with 0 ≤ start < stop."));
            return;
          }
          operate({action: "inspect", unit_ids: ids,
            time_range: timeRange});
        }, busy || !ids.length);
        element("div", "Detailed inspection includes every selected CCG pair and every raster spike in the window. Trace windows: at most 10 seconds.");
        if (session.preview) {
          const preview = session.preview;
          element("pre", preview.summary).style.whiteSpace = "pre-wrap";
          for (const row of preview.changed_units) {
            element("div", `Unit ${row.unit_id}: labels [${row.labels_before || "none"}] → [${row.labels_after || "none"}]${row.merge_group ? `; merge ${row.merge_group}` : ""}`);
          }
          for (const conflict of preview.conflicts) {
            const resolution = session.resolutions[conflict.merged_unit_id] ||= {labels: [], confirmed: false};
            element("div", `Merged unit ${conflict.merged_unit_id} from ${Object.entries(conflict.contributors).map(([id, labels]) => `${id} [${labels.join(", ") || "none"}]`).join("; ")}`);
            const group = element("div");
            for (const label of conflict.choices) {
              const wrapper = element("label", undefined, group);
              wrapper.style.marginRight = "12px";
              const box = element("input", undefined, wrapper);
              box.type = "checkbox";
              box.dataset.reviewControl = `conflict:${conflict.merged_unit_id}:${label}`;
              box.checked = resolution.labels.includes(label);
              box.disabled = busy;
              box.onchange = () => {
                resolution.labels = box.checked ? [...resolution.labels, label] : resolution.labels.filter(value => value !== label);
                resolution.confirmed = false;
                session.render();
              };
              element("span", label, wrapper);
            }
            const wrapper = element("label");
            const confirmation = element("input", undefined, wrapper);
            confirmation.type = "checkbox";
            confirmation.dataset.reviewControl = `confirm-conflict:${conflict.merged_unit_id}`;
            confirmation.checked = resolution.confirmed;
            confirmation.disabled = busy;
            confirmation.onchange = () => { resolution.confirmed = confirmation.checked; session.render(); };
            element("span", "Use these final labels (empty is allowed)", wrapper);
          }
          if (preview.has_merges) {
            element("div", "Committing merges re-evaluates every unit of this sort and builds a new review " +
              "for the merged units, which can take several minutes on a long recording. Make all your " +
              "merges before committing: one commit re-evaluates once, however many merges it holds. " +
              "You can close this tab while it runs; reopen the review with review.open() or " +
              "FigPackReview.resume(review_id) to continue.").dataset.reviewGuidance = "merge";
          }
          button(preview.has_merges ? "Commit and inspect merged units" : preview.has_changes ? "Commit curation" : "Record reviewed — no changes",
            () => operate(commitRequest(preview, session.resolutions)),
            busy || session.saving || hasUnconfirmedConflict(preview, session.resolutions), "commit");
        }
        if (session.pollFailures > maxAutomaticPollRetries) {
          button("Reconnect review", () => {
            session.pollFailures = 0;
            session.pollError = "Reconnecting review…";
            session.render();
            pollOperation();
          }, session.polling);
        }
        if (session.operation.message) {
          const line = element("div", statusText(session.operation));
          line.setAttribute("role", "status");
          line.dataset.reviewStatus = "operation";
        }
        if (session.operation.status === "complete" && session.operation.url) {
          const link = element("a", session.operation.action === "inspect" ? "Open selected-unit inspection" : "Continue review");
          link.dataset.reviewControl = "operation-destination";
          link.href = session.operation.url;
          if (session.operation.action === "inspect") { link.target = "_blank"; link.rel = "noopener"; }
        }
        if (session.operation.result && !session.operation.result.needs_merge_verification) {
          element("div", "Ready for analysis. In Python: final_curation = review.result()");
        }
      }
      const status = element("div", session.error || session.pollError || (!session.loaded ? "Loading saved draft…" : local ?
        (payload() === session.saved ? (session.connected ? "Draft saved. Preview and commit when ready." : "Draft saved. Commit in the notebook to create a Spyglass curation.") :
          "Unsaved draft — Save draft or Preview and commit.") :
        "Use Curate Figure, then Save Annotations in the toolbar to save a draft. Commit in the notebook."));
      status.setAttribute("role", "status");
      if (cur.mergeGroups?.length) element("div",
        "Pending merges: displayed waveforms and metrics still describe the original units. Commit and inspect the reevaluated result.");
      if (!session.connected) element("div", "Next: review.commit_panel() previews saved edits and records your review.");
      if (focused) {
        [...container.querySelectorAll("[data-review-control]")].find(node =>
          node.dataset.reviewControl === focused)?.focus({preventScroll: true});
      }
    };
    if (firstMount) {
      const focus = new URLSearchParams(window.location.search).get("spyglass_units");
      let focused = false;
      const focusUnits = () => {
        if (!focused && focus && selection.stateRef.current.orderedUnitIds.length) {
          focused = true;
          selection.dispatch({type: "SET_SELECTION", incomingSelectedUnitIds:
            requestedUnitIds(selection.stateRef.current.orderedUnitIds, focus)});
        }
      };
      selection.onChange(focusUnits);
      focusUnits();
    }
    session.render = render;
    if (!local) annotations.dispatch({type: "reportViewWithAnnotations"});
    session.render();
    if (local && firstMount) {
      try {
        const response = await fetch(new URL("annotations.json", window.location.href), {cache: "no-store"});
        if (!response.ok && response.status !== 404) throw new Error(await serverError(response, `HTTP ${response.status}`));
        const data = response.status === 404 ? {annotations: seedAnnotations(seed)} : await response.json();
        annotations.dispatch({type: "setAllAnnotations", annotations: data.annotations || {}});
        session.saved = payload();
        session.revision = response.headers.get("ETag");
        session.loaded = true;
      } catch (exception) {
        session.error = `Unable to load saved annotations: ${exception.message}. Reload before editing.`;
      }
      session.render();
      try {
        const response = await fetch("api/capabilities", {cache: "no-store"});
        if (response.ok) {
          const capabilities = await response.json();
          session.connected = capabilities.connected;
          session.reviewId = capabilities.review_id;
          session.render();
          if (session.connected) await pollOperation();
        }
      } catch (error) { reportError(error); }
    }
  }
});
window.figpack_p1.registerFPExtension({name: "spyglass-review"});
// Browsers load this as a classic script without `module`; Node tests import it.
if (typeof module !== "undefined") {
  module.exports = {
    FIGPACK_VERSIONS, missingFigpackApi, figpackMismatchMessage, sortedUnitIds, contributorIds,
    labelState, selectionHasMerge, draftCuration, withCuration, draftPayload, seedAnnotations,
    requestedUnitIds, hasUnconfirmedConflict, commitRequest,
  };
}
