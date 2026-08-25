class TreeView {
  constructor(svgId, tooltipId) {
    this.svg = d3.select(svgId);
    this.tooltip = d3.select(tooltipId);
    this.g = this.svg.append("g").attr("class", "tree-root");
    this.linksLayer = this.g.append("g").attr("class", "links-layer");
    this.nodesLayer = this.g.append("g").attr("class", "nodes-layer");
    this.layout = "vertical";
    this.onNodeClick = null; // callback(node.data)
    this.treeData = null;

    this.zoom = d3.zoom().scaleExtent([0.3, 6]).on("zoom", (event) => {
      this.g.attr("transform", event.transform);
    });
    this.svg.call(this.zoom);
  }

  setLayout(layout) {
    this.layout = layout;
    if (this.treeData) this.render(this.treeData, { keepHighlight: true });
  }

  _size() {
    const rect = this.svg.node().getBoundingClientRect();
    return { width: rect.width || 400, height: rect.height || 300 };
  }

  render(treeJson, opts = {}) {
    this.treeData = treeJson;
    const { width, height } = this._size();
    this.svg.attr("viewBox", `0 0 ${width} ${height}`);

    const root = d3.hierarchy(treeJson, (d) => (d.children && d.children.length ? d.children : null));
    let nodes, links;

    if (this.layout === "vertical") {
      const treeLayout = d3.tree().size([width - 80, height - 90]);
      treeLayout(root);
      root.each((d) => { d.px = d.x + 40; d.py = d.y + 40; });
      nodes = root.descendants();
      links = root.links();
      this.g.attr("transform", "translate(0,0)");
      this._drawLinks(links, this._orthoVertical);
    } else if (this.layout === "horizontal") {
      const treeLayout = d3.tree().size([height - 60, width - 120]);
      treeLayout(root);
      root.each((d) => { d.px = d.y + 60; d.py = d.x + 30; });
      nodes = root.descendants();
      links = root.links();
      this.g.attr("transform", "translate(0,0)");
      this._drawLinks(links, this._orthoHorizontal);
    } else {
      const radius = Math.min(width, height) / 2 - 60;
      const treeLayout = d3.tree().size([2 * Math.PI, radius]).separation((a, b) => (a.parent === b.parent ? 1 : 2) / a.depth || 1);
      treeLayout(root);
      root.each((d) => {
        const angle = d.x - Math.PI / 2;
        d.px = width / 2 + d.y * Math.cos(angle);
        d.py = height / 2 + d.y * Math.sin(angle);
      });
      nodes = root.descendants();
      links = root.links();
      this.g.attr("transform", "translate(0,0)");
      this._drawLinks(links, (l) => `M${l.source.px},${l.source.py} L${l.target.px},${l.target.py}`);
    }

    this._drawNodes(nodes);

    if (!opts.keepHighlight) this.clearHighlight();
  }

  _orthoVertical(l) {
    const midY = (l.source.py + l.target.py) / 2;
    return `M${l.source.px},${l.source.py} V${midY} H${l.target.px} V${l.target.py}`;
  }

  _orthoHorizontal(l) {
    const midX = (l.source.px + l.target.px) / 2;
    return `M${l.source.px},${l.source.py} H${midX} V${l.target.py} H${l.target.px}`;
  }

  _drawLinks(links, pathFn) {
    const sel = this.linksLayer.selectAll("path.tree-link").data(links, (d) => d.target.data.id);
    sel.exit().remove();
    sel.enter().append("path").attr("class", "tree-link")
      .merge(sel)
      .attr("d", pathFn);
  }

  _drawNodes(nodes) {
    const sel = this.nodesLayer.selectAll("g.tree-node").data(nodes, (d) => d.data.id);
    sel.exit().remove();

    const entered = sel.enter().append("g").attr("class", "tree-node");
    entered.append("circle");
    entered.append("text").attr("dy", -10).attr("text-anchor", "middle");

    const merged = entered.merge(sel);
    merged.attr("transform", (d) => `translate(${d.px},${d.py})`);
    merged.select("circle")
      .attr("r", (d) => (d.data.is_leaf ? 9 : 7))
      .attr("fill", (d) => this._nodeColor(d.data))
      .on("mousemove", (event, d) => this._showTooltip(event, d.data))
      .on("mouseleave", () => this.tooltip.classed("hidden", true))
      .on("click", (event, d) => {
        if (this.onNodeClick) this.onNodeClick(d.data);
      });
    merged.select("text")
      .text((d) => (d.data.is_leaf ? d.data.prediction : d.data.feature));
  }

  _nodeColor(d) {
    if (d.is_leaf) {
      return d.prediction === "bad" ? "var(--bad)" : "var(--good)";
    }
    return "#3a4668";
  }

  _showTooltip(event, d) {
    const lines = [];
    if (!d.is_leaf) {
      lines.push(`split: <b>${d.feature}</b> &le; ${d.threshold.toFixed(3)}`);
    } else {
      lines.push(`leaf prediction: <b>${d.prediction}</b>`);
    }
    lines.push(`samples: ${d.n_samples}`);
    const counts = Object.entries(d.class_counts).map(([k, v]) => `${k}: ${v}`).join(", ");
    lines.push(counts);
    this.tooltip
      .classed("hidden", false)
      .style("left", (event.offsetX + 16) + "px")
      .style("top", (event.offsetY + 8) + "px")
      .html(lines.join("<br/>"));
  }

  highlightPath(nodeIdSet) {
    this.nodesLayer.selectAll("g.tree-node circle")
      .classed("highlighted", (d) => nodeIdSet.has(d.data.id));
    this.linksLayer.selectAll("path.tree-link")
      .classed("highlighted", (d) => nodeIdSet.has(d.source.data.id) && nodeIdSet.has(d.target.data.id));
  }

  clearHighlight() {
    this.nodesLayer.selectAll("g.tree-node circle").classed("highlighted", false);
    this.linksLayer.selectAll("path.tree-link").classed("highlighted", false);
  }

  findNode(nodeId) {
    if (!this.treeData) return null;
    let found = null;
    const walk = (n) => {
      if (n.id === nodeId) { found = n; return; }
      (n.children || []).forEach(walk);
    };
    walk(this.treeData);
    return found;
  }
}
