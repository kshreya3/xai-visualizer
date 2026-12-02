(async function () {
  const scatter = new ScatterView("#spv-svg", "#spv-tooltip");
  const tree = new TreeView("#dtv-svg", "#dtv-tooltip");

  let selectedInstanceId = null;
  let currentResult = null;
  let currentParams = null;
  let perplexityTouched = false;
  const history = []; // {label, result, params}

  // --- bidirectional linking ---
  scatter.onSelectIndices = (indices) => {
    if (!currentResult) return;
    if (!indices.length) { tree.clearHighlight(); scatter.clearHighlight(); return; }
    const nodeIds = new Set();
    indices.forEach((i) => {
      const pt = currentResult.points[i];
      if (pt) pt.path.forEach((n) => nodeIds.add(n));
    });
    scatter.highlightIndices(new Set(indices));
    tree.highlightPath(nodeIds);
  };

  tree.onNodeClick = (nodeData) => {
    const idxSet = new Set(nodeData.sample_indices);
    scatter.highlightIndices(idxSet);
    tree.highlightPath(computeAncestorSet(nodeData.id));
  };

  function computeAncestorSet(nodeId) {
    // Use any point whose leaf path includes this node to recover the root->node chain.
    if (!currentResult) return new Set([nodeId]);
    for (const pt of currentResult.points) {
      if (pt.path.includes(nodeId)) {
        const idx = pt.path.indexOf(nodeId);
        return new Set(pt.path.slice(0, idx + 1));
      }
    }
    return new Set([nodeId]);
  }

  // --- meta ---
  const meta = await Api.meta();
  d3.select("#bb-accuracy").text(`black-box RF accuracy: ${(meta.blackbox_accuracy * 100).toFixed(1)}%`);

  // --- instance list ---
  let allInstances = await Api.instances();
  renderInstanceList(allInstances);

  // keep the filter applied when the list is re-rendered after a selection
  function currentFilteredList() {
    const q = d3.select("#instance-search").property("value").toLowerCase();
    if (!q) return allInstances;
    return allInstances.filter((d) =>
      String(d.id).includes(q) || (d.summary.purpose || "").toLowerCase().includes(q)
    );
  }
  d3.select("#instance-search").on("input", () => renderInstanceList(currentFilteredList()));

  function renderInstanceList(list) {
    const container = d3.select("#instance-list");
    const rows = container.selectAll(".instance-row").data(list, (d) => d.id);
    rows.exit().remove();
    const entered = rows.enter().append("div").attr("class", "instance-row");
    entered.merge(rows)
      .attr("class", (d) => "instance-row" + (d.id === selectedInstanceId ? " selected" : ""))
      .html((d) => `#${d.id} <span class="pred-${d.predicted}">${d.predicted}</span>`)
      .on("click", (event, d) => selectInstance(d.id));
  }

  function renderProfile(id) {
    const summary = allInstances.find((d) => d.id === id);
    ProfileCard.render("#applicant-profile", id, summary).catch((e) => console.error(e));
  }

  async function selectInstance(id) {
    selectedInstanceId = id;
    seedInput.property("value", ""); // new instance: back to its default seed
    renderInstanceList(currentFilteredList());
    renderProfile(id);
    await runExplain();
  }

  // --- parameter controls ---
  const nSamplesInput = d3.select("#param-n-samples");
  const nSamplesVal = d3.select("#param-n-samples-val");
  nSamplesInput.on("input", function () { nSamplesVal.text(this.value); });

  const maxDepthInput = d3.select("#param-max-depth");
  const maxDepthVal = d3.select("#param-max-depth-val");
  maxDepthInput.attr("max", meta.max_tree_depth || 8);
  maxDepthInput.on("input", function () { maxDepthVal.text(this.value); });

  const projectionSelect = d3.select("#param-projection");
  const perplexityInput = d3.select("#param-perplexity");
  const perplexityVal = d3.select("#param-perplexity-val");
  projectionSelect.on("change", function () {
    d3.select("#perplexity-row").classed("hidden", this.value !== "tsne");
  });
  perplexityInput.on("input", function () {
    perplexityTouched = true;
    perplexityVal.text(this.value);
  });

  const seedInput = d3.select("#param-seed");

  d3.select("#btn-explain").on("click", () => runExplain());
  d3.select("#btn-regenerate").on("click", () => {
    // new neighborhood draw: same parameters, fresh random seed
    seedInput.property("value", Math.floor(Math.random() * 2 ** 31));
    runExplain();
  });

  // --- view controls ---
  d3.select("#tree-layout").on("change", function () { tree.setLayout(this.value); });
  d3.select("#tree-color").on("change", function () { tree.setColorMode(this.value); });
  d3.select("#tree-labels").on("change", function () { tree.setShowLabels(this.checked); });
  d3.select("#btn-expand-all").on("click", () => tree.expandAll());

  d3.select("#spv-color").on("change", function () {
    scatter.setColorMode(this.value);
    renderScatterLegend();
  });
  d3.select("#spv-labels").on("change", function () { scatter.setShowLabels(this.checked); });

  d3.select("#cb-palette").on("change", function () {
    document.body.classList.toggle("cb-palette", this.checked);
    scatter._restyle();
    renderScatterLegend();
    if (currentResult) tree.render(currentResult.tree, { keepCollapsed: true, keepHighlight: true, instant: true });
  });

  function exportBaseName(view) {
    const p = currentParams || {};
    return `${view}_instance${p.instance_id}_n${p.n_samples}_d${p.max_depth}_seed${p.seed}`;
  }

  function handleExport(selectEl, svgSelector, view) {
    const choice = selectEl.value;
    selectEl.value = "";
    if (!choice || !currentResult) return;
    if (choice === "rules") return exportRule();
    const [fmt, theme] = choice.split("-");
    const svgEl = document.querySelector(svgSelector);
    const name = exportBaseName(view);
    const title = `${view === "tree" ? "Surrogate decision tree" : "Neighborhood scatter projection"} for instance ${currentParams.instance_id}`;
    if (fmt === "svg") Exporter.exportSvg(svgEl, `${name}.svg`, theme, title);
    else Exporter.exportPng(svgEl, `${name}.png`, theme, 3, title);
  }
  d3.select("#tree-export").on("change", function () { handleExport(this, "#dtv-svg", "tree"); });
  d3.select("#spv-export").on("change", function () { handleExport(this, "#spv-svg", "scatter"); });

  function exportRule() {
    const text = "IF " + ruleConds(currentResult.rule).join(" AND ") +
      " THEN prediction = " + currentResult.rule.prediction;
    Exporter._download(new Blob([text], { type: "text/plain" }), `rule_instance_${selectedInstanceId}.txt`);
  }

  function renderScatterLegend() {
    const mode = d3.select("#spv-color").property("value");
    const target = `<span class="legend-item"><i class="dot target"></i> target instance</span>`;
    let html;
    if (mode === "confidence") {
      html = `<span class="legend-item"><span class="grad grad-conf"></span> black-box P(bad): 0 (confident good) to 1 (confident bad)</span>`;
    } else if (mode === "deviation") {
      html = `<span class="legend-item"><i class="dot agree"></i> surrogate agrees with black-box</span>
              <span class="legend-item"><i class="dot deviation"></i> surrogate deviates</span>`;
    } else {
      html = `<span class="legend-item"><i class="dot good"></i> black-box: good</span>
              <span class="legend-item"><i class="dot bad"></i> black-box: bad</span>`;
    }
    d3.select("#spv-legend").html(html + target);
  }
  renderScatterLegend();

  async function runExplain() {
    if (selectedInstanceId === null) return;
    const projection = projectionSelect.property("value");
    const seedRaw = seedInput.property("value").trim();
    const params = {
      instance_id: selectedInstanceId,
      n_samples: +nSamplesInput.property("value"),
      sampling: d3.select("#param-sampling").property("value"),
      max_depth: +maxDepthInput.property("value"),
      projection,
      seed: seedRaw === "" ? null : parseInt(seedRaw, 10),
      perplexity: projection === "tsne" && perplexityTouched ? +perplexityInput.property("value") : null,
    };
    d3.selectAll("#btn-explain, #btn-regenerate").attr("disabled", true);
    d3.select("#btn-explain").text("Generating...");
    try {
      const result = await Api.explain(params);
      showResult(result.params, result);
      pushHistory(result.params, result);
    } catch (e) {
      console.error(e);
      alert("Failed to generate explanation: " + e.message);
    } finally {
      d3.select("#btn-explain").text("Apply Parameters");
      d3.selectAll("#btn-explain, #btn-regenerate").attr("disabled", null);
    }
  }

  function showResult(params, result) {
    currentResult = result;
    currentParams = params;
    scatter.render(result.points);
    tree.render(result.tree);
    updateStatus(result);
    seedInput.property("value", params.seed);
    if (params.projection === "tsne" && params.perplexity != null) {
      perplexityVal.text(perplexityTouched ? params.perplexity : `auto (${params.perplexity})`);
    }
  }

  // readable rule conditions ("foreign_worker = yes"); falls back to raw ones
  function ruleConds(rule) {
    return rule.conditions_readable || rule.conditions;
  }

  function updateStatus(result) {
    d3.select("#status-fidelity").text(
      `instance #${currentParams.instance_id} · depth ${currentParams.max_depth} · surrogate fidelity: ${(result.fidelity * 100).toFixed(1)}% · nodes: ${result.n_nodes} · seed: ${result.seed} · target black-box pred: ${result.target_blackbox_pred}`
    );
    d3.select("#status-rule").text("rule: IF " + ruleConds(result.rule).join(" AND ") + " THEN " + result.rule.prediction);
  }

  function historyLabel(p) {
    const proj = p.projection === "tsne" ? `tsne(p=${p.perplexity})` : p.projection;
    return `#${p.instance_id} · n=${p.n_samples} · ${p.sampling} · depth=${p.max_depth} · ${proj} · seed=${p.seed}`;
  }

  function pushHistory(params, result) {
    history.unshift({ label: historyLabel(params), params, result });
    if (history.length > 20) history.pop();
    renderHistory();
  }

  function renderHistory() {
    const container = d3.select("#history-list");
    const rows = container.selectAll(".history-item").data(history, (d) => d.result.seed + "|" + d.label + "|" + history.indexOf(d));
    rows.exit().remove();
    const entered = rows.enter().append("div").attr("class", "history-item");
    entered.append("span").attr("class", "history-label");
    entered.append("button").attr("class", "history-compare").text("compare");
    const merged = entered.merge(rows);
    merged.order();
    merged.classed("active", (d) => d.result === currentResult)
      .on("click", (event, d) => {
        selectedInstanceId = d.params.instance_id;
        showResult(d.params, d.result);
        renderProfile(d.params.instance_id);
        renderHistory();
        renderInstanceList(currentFilteredList());
      });
    merged.select(".history-label").text((d) => d.label);
    merged.select(".history-compare")
      .style("visibility", (d) => (d.result === currentResult ? "hidden" : null))
      .on("click", (event, d) => {
        event.stopPropagation();
        openCompare(d);
      });
  }

  // --- side-by-side history comparison ---
  const cmpA = new TreeView("#cmp-svg-a", "#cmp-tooltip-a", { interactive: false });
  const cmpB = new TreeView("#cmp-svg-b", "#cmp-tooltip-b", { interactive: false });

  function featureSet(treeJson) {
    const s = new Set();
    const walk = (n) => { if (!n.is_leaf) s.add(n.base_feature || n.feature); (n.children || []).forEach(walk); };
    walk(treeJson);
    return s;
  }

  function metaHtml(tag, entry) {
    const r = entry.result;
    return `<b>${tag}</b> ${entry.label}<br/>
      fidelity ${(r.fidelity * 100).toFixed(1)}% · ${r.n_nodes} nodes · target rule: IF ${ruleConds(r.rule).join(" AND ")} THEN ${r.rule.prediction}`;
  }

  function openCompare(prevEntry) {
    const curEntry = { label: historyLabel(currentParams), result: currentResult };
    d3.select("#compare-panel").classed("hidden", false);
    d3.select("#compare-meta-a").html(metaHtml("Previous:", prevEntry));
    d3.select("#compare-meta-b").html(metaHtml("Current:", curEntry));
    const layout = d3.select("#tree-layout").property("value");
    const color = d3.select("#tree-color").property("value");
    [cmpA, cmpB].forEach((v) => { v.layout = layout; v.colorMode = color; });
    cmpA.render(prevEntry.result.tree, { instant: true });
    cmpB.render(currentResult.tree, { instant: true });

    const fa = featureSet(prevEntry.result.tree), fb = featureSet(currentResult.tree);
    const shared = [...fa].filter((f) => fb.has(f));
    const onlyA = [...fa].filter((f) => !fb.has(f));
    const onlyB = [...fb].filter((f) => !fa.has(f));
    // order-independent: same set of conditions on the target's path
    const condKey = (r) => [...ruleConds(r)].sort().join("|");
    const sameRule = condKey(prevEntry.result.rule) === condKey(currentResult.rule)
      && prevEntry.result.rule.prediction === currentResult.rule.prediction;
    d3.select("#compare-diff").html(
      `split features in both: <b>${shared.join(", ") || "none"}</b><br/>
       only previous: ${onlyA.join(", ") || "none"} · only current: ${onlyB.join(", ") || "none"}<br/>
       target rule conditions: <b>${sameRule ? "identical" : "different"}</b> · same prediction: <b>${prevEntry.result.rule.prediction === currentResult.rule.prediction ? "yes" : "no"}</b>`
    );
  }
  d3.select("#btn-compare-close").on("click", () => d3.select("#compare-panel").classed("hidden", true));

  window.addEventListener("resize", () => {
    if (currentResult) {
      scatter.render(currentResult.points, { instant: true });
      tree.render(currentResult.tree, { keepHighlight: true, keepCollapsed: true, instant: true });
    }
  });

  // auto-select first instance
  if (allInstances.length) {
    await selectInstance(allInstances[0].id);
  }
})();
