(async function () {
  const scatter = new ScatterView("#spv-svg", "#spv-tooltip");
  const tree = new TreeView("#dtv-svg", "#dtv-tooltip");

  let selectedInstanceId = null;
  let currentResult = null;
  const history = []; // {label, result, params}

  // --- bidirectional linking ---
  scatter.onSelectIndices = (indices) => {
    if (!currentResult) return;
    if (!indices.length) { tree.clearHighlight(); return; }
    const nodeIds = new Set();
    indices.forEach((i) => {
      const pt = currentResult.points[i];
      if (pt) pt.path.forEach((n) => nodeIds.add(n));
    });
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

  d3.select("#instance-search").on("input", function () {
    const q = this.value.toLowerCase();
    const filtered = allInstances.filter((d) =>
      String(d.id).includes(q) || (d.summary.purpose || "").toLowerCase().includes(q)
    );
    renderInstanceList(filtered);
  });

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

  async function selectInstance(id) {
    selectedInstanceId = id;
    renderInstanceList(allInstances);
    await runExplain();
  }

  // --- parameter controls ---
  const nSamplesInput = d3.select("#param-n-samples");
  const nSamplesVal = d3.select("#param-n-samples-val");
  nSamplesInput.on("input", function () { nSamplesVal.text(this.value); });

  const maxDepthInput = d3.select("#param-max-depth");
  const maxDepthVal = d3.select("#param-max-depth-val");
  maxDepthInput.on("input", function () { maxDepthVal.text(this.value); });

  d3.select("#btn-explain").on("click", runExplain);
  d3.select("#tree-layout").on("change", function () { tree.setLayout(this.value); });

  d3.select("#btn-export-rules").on("click", () => {
    if (!currentResult) return;
    const text = "IF " + currentResult.rule.conditions.join(" AND ") +
      " THEN prediction = " + currentResult.rule.prediction;
    const blob = new Blob([text], { type: "text/plain" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `rule_instance_${selectedInstanceId}.txt`;
    a.click();
    URL.revokeObjectURL(url);
  });

  async function runExplain() {
    if (selectedInstanceId === null) return;
    const params = {
      instance_id: selectedInstanceId,
      n_samples: +nSamplesInput.property("value"),
      sampling: d3.select("#param-sampling").property("value"),
      max_depth: +maxDepthInput.property("value"),
      projection: d3.select("#param-projection").property("value"),
    };
    d3.select("#btn-explain").text("Generating...").attr("disabled", true);
    try {
      const result = await Api.explain(params);
      currentResult = result;
      scatter.render(result.points);
      tree.render(result.tree);
      updateStatus(result);
      pushHistory(params, result);
    } catch (e) {
      console.error(e);
      alert("Failed to generate explanation: " + e.message);
    } finally {
      d3.select("#btn-explain").text("Regenerate Explanation").attr("disabled", null);
    }
  }

  function updateStatus(result) {
    d3.select("#status-fidelity").text(
      `surrogate fidelity: ${(result.fidelity * 100).toFixed(1)}% · nodes: ${result.n_nodes} · target black-box pred: ${result.target_blackbox_pred}`
    );
    d3.select("#status-rule").text("rule: IF " + result.rule.conditions.join(" AND ") + " THEN " + result.rule.prediction);
  }

  function pushHistory(params, result) {
    const label = `#${params.instance_id} · n=${params.n_samples} · ${params.sampling} · depth=${params.max_depth} · ${params.projection}`;
    history.unshift({ label, params, result });
    if (history.length > 20) history.pop();
    renderHistory();
  }

  function renderHistory() {
    const container = d3.select("#history-list");
    const rows = container.selectAll(".history-item").data(history, (d, i) => d.label + i);
    rows.exit().remove();
    const entered = rows.enter().append("div").attr("class", "history-item");
    entered.merge(rows)
      .classed("active", (d) => d.result === currentResult)
      .text((d) => d.label)
      .on("click", (event, d) => {
        currentResult = d.result;
        selectedInstanceId = d.params.instance_id;
        scatter.render(d.result.points);
        tree.render(d.result.tree);
        updateStatus(d.result);
        renderHistory();
        renderInstanceList(allInstances);
      });
  }

  window.addEventListener("resize", () => {
    if (currentResult) {
      scatter.render(currentResult.points);
      tree.render(currentResult.tree, { keepHighlight: true });
    }
  });

  // auto-select first instance
  if (allInstances.length) {
    await selectInstance(allInstances[0].id);
  }
})();
